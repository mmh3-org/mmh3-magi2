#[cfg(target_os = "macos")]
use std::os::fd::AsRawFd;
use std::{
    collections::BTreeMap, fs::File, io::Read, ops::Range, os::unix::fs::FileExt, path::Path,
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn set_nocache(file: &File) {
    const F_NOCACHE: i32 = 48;
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    // Best-effort advisory hint (matching Blood/mmh3) so 232 GB/step streaming does not thrash UBC.
    let _ = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1) };
}

const HEADER_LIMIT: usize = 2 * 1024 * 1024;

#[derive(Debug, Deserialize, Serialize, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    BF16,
    I8,
    U8,
    #[serde(rename = "F8_E4M3")]
    E4m3,
}

impl Dtype {
    fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::BF16 => 2,
            Self::I8 | Self::U8 | Self::E4m3 => 1,
        }
    }
}

#[derive(Debug, Deserialize, Serialize)]
struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

impl Entry {
    fn bytes(&self) -> Result<usize> {
        ensure!(
            !self.shape.is_empty() && !self.shape.contains(&0),
            "empty tensor"
        );
        self.shape
            .iter()
            .try_fold(self.dtype.size(), |n, &d| n.checked_mul(d))
            .context("shape overflows address space")
    }
}

struct Rows {
    offset: u64,
    bytes: usize,
    stride: usize,
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) struct PackedRows<T> {
    storage: Vec<T>,
    first: usize,
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
impl<T> PackedRows<T> {
    pub(crate) fn full(storage: Vec<T>) -> Self {
        Self { storage, first: 0 }
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        &self.storage[self.first..]
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.storage[self.first..]
    }
}

#[derive(Debug)]
pub struct Shard {
    file: File,
    entries: BTreeMap<String, Entry>,
    base: u64,
    pub payload: usize,
}

impl Shard {
    pub fn open(path: &Path) -> Result<Self> {
        Self::parse(File::open(path).with_context(|| format!("opening {}", path.display()))?)
            .with_context(|| format!("reading {}", path.display()))
    }

    pub fn open_nocache(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        #[cfg(target_os = "macos")]
        set_nocache(&file);
        Self::parse(file).with_context(|| format!("reading {}", path.display()))
    }

    fn parse(mut file: File) -> Result<Self> {
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let size = usize::try_from(u64::from_le_bytes(prefix))?;
        ensure!(
            (2..=HEADER_LIMIT).contains(&size),
            "invalid safetensors header length {size}"
        );
        let mut header = vec![0; size];
        file.read_exact(&mut header)?;
        let mut raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
        raw.remove("__metadata__");
        let entries = raw
            .into_iter()
            .map(|(name, raw)| {
                let item: Entry = serde_json::from_value(raw)
                    .with_context(|| format!("bad tensor descriptor {name}"))?;
                Ok((name, item))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        ensure!(!entries.is_empty(), "empty shard");
        let mut sorted: Vec<_> = entries.iter().collect();
        sorted.sort_unstable_by_key(|(_, e)| e.data_offsets[0]);
        let mut end = 0;
        for (name, e) in sorted {
            let [lo, hi] = e.data_offsets;
            ensure!(
                lo == end && hi.checked_sub(lo) == Some(e.bytes()?),
                "invalid or overlapping range for {name}"
            );
            end = hi;
        }
        let base = (8 + size) as u64;
        ensure!(
            file.metadata()?.len().checked_sub(base) == Some(end as u64),
            "shard length differs from header"
        );
        Ok(Self {
            file,
            entries,
            base,
            payload: end,
        })
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.entry(name)?.shape)
    }

    pub fn expect(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<()> {
        let e = self.entry(name)?;
        ensure!(
            (e.dtype, &e.shape[..]) == (dtype, shape),
            "{name}: expected {dtype:?} {shape:?}, found {:?} {:?}",
            e.dtype,
            e.shape
        );
        Ok(())
    }

    fn rows(&self, name: &str, range: &Range<usize>) -> Result<Rows> {
        let entry = self.entry(name)?;
        let count = entry.shape[0];
        ensure!(
            range.start < range.end && range.end <= count,
            "invalid slice {range:?} of {name} ({count})"
        );
        let stride = entry.bytes()? / count;
        Ok(Rows {
            offset: self.base + (entry.data_offsets[0] + stride * range.start) as u64,
            bytes: stride * range.len(),
            stride,
        })
    }

    fn read_rows_into<T: bytemuck::Pod>(
        &self,
        name: &str,
        range: Range<usize>,
        dst: &mut Vec<T>,
    ) -> Result<()> {
        let rows = self.rows(name, &range)?;
        let size = size_of::<T>();
        ensure!(
            rows.stride.is_multiple_of(size),
            "misaligned rows in {name}"
        );
        let needed = rows.bytes / size;
        if dst.len() < needed {
            dst.resize(needed, T::zeroed());
        } else {
            dst.truncate(needed);
        }
        self.file
            .read_exact_at(bytemuck::cast_slice_mut(&mut dst[..needed]), rows.offset)
            .with_context(|| format!("reading {name} rows {range:?}"))?;
        Ok(())
    }

    fn read_rows<T: bytemuck::Pod>(&self, name: &str, range: Range<usize>) -> Result<Vec<T>> {
        let mut data = Vec::new();
        self.read_rows_into(name, range, &mut data)?;
        Ok(data)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn bytes(&self, name: &str, range: Range<usize>) -> Result<Vec<u8>> {
        self.read_rows(name, range)
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub fn words(&self, name: &str, range: Range<usize>) -> Result<PackedRows<u32>> {
        self.packed_rows(name, Dtype::I8, range)
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub fn relative_scales(&self, name: &str, range: Range<usize>) -> Result<PackedRows<u8>> {
        self.packed_rows(name, Dtype::E4m3, range)
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fn packed_rows<T: bytemuck::Pod>(
        &self,
        name: &str,
        dtype: Dtype,
        range: Range<usize>,
    ) -> Result<PackedRows<T>> {
        use crate::engine::io_plan::{packed_capacity, page_shift, page_word_shift};
        let entry = self.entry(name)?;
        ensure!(entry.dtype == dtype, "expected {dtype:?} in {name}");
        // MAGI-2 streams rank-three expert banks. Dense projections can be
        // reused between steps and do not need a page of extra capacity.
        if entry.shape.len() != 3 {
            return self.read_rows(name, range).map(PackedRows::full);
        }
        const { assert!(matches!(size_of::<T>(), 1 | 4) && align_of::<T>() == size_of::<T>()) }
        let rows = self.rows(name, &range)?;
        let width = size_of::<T>();
        ensure!(
            rows.stride.is_multiple_of(width),
            "misaligned rows in {name}"
        );
        let count = rows.bytes / width;
        let capacity = packed_capacity(count, width).context("expert buffer overflow")?;
        let mut storage = vec![T::zeroed(); capacity];
        let address = storage.as_ptr() as usize;
        let first = if width == 1 {
            page_shift(rows.offset as usize, address)
        } else {
            page_word_shift(rows.offset as usize, address)
        };
        storage.truncate(first + count);
        let mut window = PackedRows { storage, first };
        self.read_into_slot(
            name,
            dtype,
            range,
            bytemuck::cast_slice_mut(window.as_mut_slice()),
        )?;
        Ok(window)
    }

    #[cfg(any(
        test,
        all(feature = "metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub fn floats(&self, name: &str, range: Range<usize>) -> Result<Vec<f32>> {
        let mut floats = Vec::new();
        self.read_floats_into(name, range, &mut floats)?;
        Ok(floats)
    }

    #[cfg(any(
        test,
        all(feature = "metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub fn read_floats_into(
        &self,
        name: &str,
        range: Range<usize>,
        dst: &mut Vec<f32>,
    ) -> Result<()> {
        ensure!(
            self.entry(name)?.dtype == Dtype::F32,
            "expected F32 in {name}"
        );
        self.read_rows_into::<f32>(name, range, dst)?;
        ensure!(
            dst.iter().all(|x| x.is_finite()),
            "non-finite value in {name}"
        );
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub fn page_offset(&self, name: &str) -> Result<usize> {
        Ok(self.rows(name, &(0..1))?.offset as usize % crate::engine::io_plan::PAGE_BYTES)
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub fn read_into_slot(
        &self,
        name: &str,
        dtype: Dtype,
        range: Range<usize>,
        dst: &mut [u8],
    ) -> Result<usize> {
        use crate::engine::io_plan::{PAGE_BYTES, page_parts, page_shift};
        ensure!(
            self.entry(name)?.dtype == dtype,
            "expected {dtype:?} in {name}"
        );
        let rows = self.rows(name, &range)?;
        let span = dst
            .get_mut(..rows.bytes)
            .with_context(|| format!("slot too small for {name}"))?;
        // Darwin can cache almost an entire large F_NOCACHE read if either end
        // misses a page boundary. Keep the two partial pages separate.
        let mut offset = rows.offset;
        let (prefix, body) = if matches!(dtype, Dtype::I8 | Dtype::E4m3)
            && span.len() >= PAGE_BYTES
            && page_shift(offset as usize, span.as_ptr() as usize) == 0
        {
            page_parts(offset as usize, span.len())
        } else {
            (0, span.len())
        };
        let (first, remaining) = span.split_at_mut(prefix);
        let (middle, last) = remaining.split_at_mut(body);
        for part in [first, middle, last] {
            if !part.is_empty() {
                self.file
                    .read_exact_at(part, offset)
                    .with_context(|| format!("reading {name} rows {range:?}"))?;
                offset += part.len() as u64;
            }
        }
        Ok(rows.bytes)
    }
}

#[cfg(any(
    test,
    all(feature = "metal", target_os = "macos", target_arch = "aarch64")
))]
pub fn write_tensors(
    file: &mut impl std::io::Write,
    tensors: &[(&str, &[usize], &[f32])],
) -> Result<()> {
    let mut entries = BTreeMap::new();
    let mut pos = 0;
    for &(name, shape, values) in tensors {
        let end = pos + std::mem::size_of_val(values);
        let e = Entry {
            dtype: Dtype::F32,
            shape: shape.to_vec(),
            data_offsets: [pos, end],
        };
        ensure!(
            e.bytes()? == end - pos && values.iter().all(|x| x.is_finite()),
            "invalid {name} output"
        );
        ensure!(entries.insert(name, e).is_none(), "duplicate tensor {name}");
        pos = end;
    }
    let mut header = serde_json::to_vec(&entries)?;
    header.resize(header.len().next_multiple_of(8), b' ');
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&header)?;
    for (_, _, values) in tensors {
        file.write_all(bytemuck::cast_slice(values))?;
    }
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn dense_weights_keep_the_payload_without_an_expert_prefix() -> Result<()> {
        let mut file = tempfile::NamedTempFile::new()?;
        let header = br#"{"w":{"dtype":"I8","shape":[3,8],"data_offsets":[0,24]}}"#;
        let data: Vec<u8> = (0..24).collect();
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(header)?;
        file.write_all(&data)?;
        let words = Shard::open_nocache(file.path())?.words("w", 1..3)?;
        assert_eq!(words.first, 0);
        assert_eq!(words.storage.len(), 4);
        assert_eq!(bytemuck::cast_slice::<_, u8>(words.as_slice()), &data[8..]);
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn owned_expert_reads_align_the_selected_slice_and_hide_padding() -> Result<()> {
        use crate::engine::io_plan::PAGE_BYTES;

        let stride = PAGE_BYTES + 64;
        let input = (0..3 * stride).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        for (dtype, position) in [
            (Dtype::I8, 14664),
            (Dtype::I8, 14665),
            (Dtype::I8, PAGE_BYTES - 64),
            (Dtype::E4m3, 1417),
        ] {
            let mut file = tempfile::NamedTempFile::new()?;
            let mut header = serde_json::to_vec(&serde_json::json!({
                "w":{"dtype":dtype,"shape":[3,2,stride/2],"data_offsets":[0,input.len()]}
            }))?;
            header.resize(position - 8, b' ');
            file.write_all(&(header.len() as u64).to_le_bytes())?;
            file.write_all(&header)?;
            file.write_all(&input)?;
            let shard = Shard::open_nocache(file.path())?;
            let offset = (position + stride) % PAGE_BYTES;
            if dtype == Dtype::I8 {
                let mut words = shard.words("w", 1..3)?;
                if offset.is_multiple_of(4) {
                    assert_eq!(words.as_slice().as_ptr() as usize % PAGE_BYTES, offset);
                } else {
                    assert_eq!(words.first, 0);
                }
                assert_eq!(
                    bytemuck::cast_slice::<_, u8>(words.as_slice()),
                    &input[stride..]
                );
                words.as_mut_slice().fill(u32::MAX);
                assert!(words.storage[..words.first].iter().all(|&v| v == 0));
                assert!(shard.relative_scales("w", 1..3).is_err());
                assert!(shard.words("w", 3..3).is_err());
                assert!(shard.words("w", 1..4).is_err());
                file.as_file()
                    .set_len((position + input.len() - 1) as u64)?;
                assert!(shard.words("w", 1..3).is_err());
            } else {
                let scales = shard.relative_scales("w", 1..3)?;
                assert_eq!(scales.as_slice().as_ptr() as usize % PAGE_BYTES, offset);
                assert_eq!(scales.as_slice(), &input[stride..]);
                assert!(shard.words("w", 1..3).is_err());
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn streaming_reads_only_the_requested_rows_and_keeps_the_edges() -> Result<()> {
        check_streamed_rows(Dtype::I8, 14664)?;
        check_streamed_rows(Dtype::E4m3, 1416)
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fn check_streamed_rows(dtype: Dtype, position: usize) -> Result<()> {
        use crate::engine::io_plan::{PAGE_BYTES, page_shift};
        let mut file = tempfile::NamedTempFile::new()?;
        let length = PAGE_BYTES * 3;
        let mut header = serde_json::to_vec(&serde_json::json!({
            "w":{"dtype":dtype,"shape":[3,PAGE_BYTES],"data_offsets":[0,length]}
        }))?;
        header.resize(position - 8, b' ');
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        let input: Vec<_> = (0..length).map(|i| (i % 251) as u8).collect();
        file.write_all(&input)?;
        let shard = Shard::open_nocache(file.path())?;
        let offset = shard.page_offset("w")?;
        assert_eq!(offset, position);
        for misalign in [0, 1] {
            let mut buf = vec![255; length + PAGE_BYTES + 1];
            let start = page_shift(offset, buf.as_ptr() as usize) + misalign;
            let written = shard.read_into_slot("w", dtype, 1..3, &mut buf[start..])?;
            assert_eq!(written, 2 * PAGE_BYTES);
            assert_eq!(&buf[start..start + written], &input[PAGE_BYTES..]);
            assert!(
                buf[..start]
                    .iter()
                    .chain(&buf[start + written..])
                    .all(|&x| x == 255)
            );
        }
        let mut buf = vec![0; length];
        assert!(
            shard
                .read_into_slot("w", dtype, 0..3, &mut buf[1..])
                .is_err()
        );
        assert!(
            shard
                .read_into_slot("w", Dtype::F32, 0..3, &mut buf)
                .is_err()
        );
        assert!(shard.read_into_slot("w", dtype, 1..4, &mut buf).is_err());
        file.as_file()
            .set_len(file.as_file().metadata()?.len() - 1)?;
        assert!(shard.read_into_slot("w", dtype, 0..3, &mut buf).is_err());
        Ok(())
    }

    #[test]
    fn selecting_an_expert_reads_exactly_the_requested_rows() -> Result<()> {
        let mut f = tempfile::NamedTempFile::new()?;
        write_tensors(
            &mut f,
            &[
                ("z", &[1], &[9.]),
                ("a", &[3, 2], &[1., 2., 3., 4., 5., 6.]),
            ],
        )?;
        let s = Shard::open(f.path())?;
        assert_eq!(s.floats("a", 1..2)?, [3., 4.]);
        assert_eq!(s.bytes("a", 0..1)?.len(), 8);
        assert!(s.bytes("a", 2..4).is_err());
        assert!(s.floats("a", 1..1).is_err());
        f.as_file().set_len(f.as_file().metadata()?.len() - 1)?;
        assert!(Shard::open(f.path()).is_err());
        assert!(s.floats("a", 2..3).is_err());
        Ok(())
    }
    #[test]
    fn rejects_overlaps_and_integer_overflow_before_any_tensor_reads() -> Result<()> {
        for header in [
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            r#"{"x":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,4]}}"#,
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
        ] {
            let mut f = tempfile::NamedTempFile::new()?;
            f.write_all(&(header.len() as u64).to_le_bytes())?;
            f.write_all(header.as_bytes())?;
            f.write_all(&[0; 4])?;
            assert!(Shard::open(f.path()).is_err());
        }
        Ok(())
    }
}
