use std::ops::Range;

use anyhow::{Context, Result, ensure};
use mlx_rs::{
    Array, ArrayElement, Dtype,
    error::Exception,
    ops::{self, GatherQmmOptions, QuantizedMatmulOptions, indexing::IndexOp},
};

use super::io_plan::{PAGE_BYTES, page_word_shift};
use super::kernels::{
    dequant_signed_int4, fast_convrot, fused_convrot_blk256_i8, mpp_w4a8_blk_dense,
};
use crate::{
    model::Architecture,
    shard::{self, PackedRows, Shard},
};

pub struct Weights<'a> {
    pub shard: &'a Shard,
    pub prefix: String,
}

impl<'a> Weights<'a> {
    pub fn float(&self, key: &str) -> Result<Array> {
        let key = format!("{}{key}", self.prefix);
        let shape = self.shard.shape(&key)?;
        let values = self.shard.floats(&key, 0..shape[0])?;
        Ok(Array::from_slice(&values, &dims(shape)))
    }

    /// Raw signed INT4 matrix for dense non-MoE layers (GPU dequant -> pure BF16 Metal matmul).
    pub fn dense_matrix(&self, key: &str, range: Range<usize>) -> Result<DenseInt4> {
        let name = format!("{}{key}.weight", self.prefix);
        let shape = self.shard.shape(&name)?;
        let mut d = dims(shape);
        d[0] = range.len() as i32;
        let last = d.len() - 1;
        ensure!(
            d[last] % 32 == 0,
            "ConvRot rows require a multiple of 64 input channels"
        );
        let words = self.shard.words(&name, range.clone())?;
        let scales = self.shard.floats(&format!("{name}_scale"), range)?;
        let scale_shape = d[..last].to_vec();
        d[last] /= 4;
        let codes = Array::from_slice(words.as_slice(), &d);
        let scales = Array::from_slice(&scales, &scale_shape);
        Ok(DenseInt4 { codes, scales })
    }

    pub fn matrix(&self, key: &str, range: Range<usize>) -> Result<Int4> {
        self.read_matrix(key, range)?.upload()
    }

    pub(super) fn has_codebook(&self, key: &str) -> bool {
        self.shard
            .contains(&format!("{}{key}.weight_codebook", self.prefix))
    }

    pub(super) fn read_matrix(&self, key: &str, range: Range<usize>) -> Result<Packed> {
        let name = format!("{}{key}.weight", self.prefix);
        let shape = self.shard.shape(&name)?;
        let mut d = dims(shape);
        d[0] = range.len() as i32;
        let words = self.shard.words(&name, range.clone())?;
        if self.has_codebook(key) {
            let book = format!("{name}_codebook");
            let levels = self.shard.floats(&book, 0..16)?;
            let channel = self
                .shard
                .floats(&format!("{name}_s_channel"), range.clone())?;
            let relative = self
                .shard
                .relative_scales(&format!("{name}_s_rel"), range)?;
            let table = codebook_table(&levels)?;
            return Ok(Packed::Codebook {
                words,
                channel,
                relative,
                table,
                shape: d,
            });
        }
        let scales = self.shard.floats(&format!("{name}_scale"), range)?;
        Packed::new(words, scales, d)
    }

    pub fn raw_matrix(&self, key: &str, range: Range<usize>) -> Result<RawInt4> {
        let name = format!("{}{key}.weight", self.prefix);
        let mut shape = dims(self.shard.shape(&name)?);
        let last = shape.len() - 1;
        shape[0] = range.len() as i32;
        ensure!(shape[last] % 4 == 0, "unaligned signed INT4 words");
        shape[last] /= 4;
        let words = self.shard.words(&name, range.clone())?;
        let scales = self.shard.floats(&format!("{name}_scale"), range)?;
        Ok(RawInt4 {
            codes: Array::from_slice(words.as_slice(), &shape),
            scales: Array::from_slice(&scales, &shape[..last]),
        })
    }

    pub(super) fn experts(&self) -> Weights<'a> {
        Weights {
            shard: self.shard,
            prefix: format!("{}mlp.moe_mlp.", self.prefix),
        }
    }

    pub(crate) fn expert_tables(&self) -> Result<[Array; 2]> {
        let table = |key: &str| -> Result<Array> {
            let name = format!("{}{key}.weight_codebook", self.prefix);
            let levels = self.shard.floats(&name, 0..16)?;
            Ok(Array::from_slice(&codebook_table(&levels)?, &[127, 16]))
        };
        Ok([table("W_gate_up")?, table("W_down")?])
    }

    /// # Safety
    /// The calling worker must own the slot exclusively until the read returns.
    /// No CPU or GPU operation may read or write its storage during that interval.
    #[allow(unsafe_code)]
    pub(super) unsafe fn read_raw_into_slot(
        &self,
        range: Range<usize>,
        ptrs: &SlotPtrs,
    ) -> Result<()> {
        let up_w_name = format!("{}W_gate_up.weight", self.prefix);
        let dn_w_name = format!("{}W_down.weight", self.prefix);
        let suffix = if ptrs.relative.is_some() {
            "s_channel"
        } else {
            "scale"
        };
        let up_s_name = format!("{up_w_name}_{suffix}");
        let dn_s_name = format!("{dn_w_name}_{suffix}");
        if let Some(buffers) = ptrs.relative {
            for ((base, capacity), name) in buffers.into_iter().zip([&up_w_name, &dn_w_name]) {
                // SAFETY: Relative scales are separate arrays owned by the same checked-out slot.
                let dst = unsafe { std::slice::from_raw_parts_mut(base, capacity) };
                let len = self.shard.read_into_slot(
                    &format!("{name}_s_rel"),
                    shard::Dtype::E4m3,
                    range.clone(),
                    dst,
                )?;
                check_relative(&dst[..len])?;
            }
        }
        // SAFETY: Caller's channel-based slot ownership protocol guarantees exclusive mutable
        // access to this slot's shared MTLBuffers while checked out by a reader worker.
        let (up_w, up_s, dn_w, dn_s) = unsafe {
            (
                std::slice::from_raw_parts_mut(ptrs.up_w_ptr, ptrs.up_w_len),
                std::slice::from_raw_parts_mut(ptrs.up_s_ptr, ptrs.up_s_len),
                std::slice::from_raw_parts_mut(ptrs.dn_w_ptr, ptrs.dn_w_len),
                std::slice::from_raw_parts_mut(ptrs.dn_s_ptr, ptrs.dn_s_len),
            )
        };
        self.shard
            .read_into_slot(&up_w_name, shard::Dtype::I8, range.clone(), up_w)?;
        let up_s_bytes =
            self.shard
                .read_into_slot(&up_s_name, shard::Dtype::F32, range.clone(), up_s)?;
        self.shard
            .read_into_slot(&dn_w_name, shard::Dtype::I8, range.clone(), dn_w)?;
        let dn_s_bytes = self
            .shard
            .read_into_slot(&dn_s_name, shard::Dtype::F32, range, dn_s)?;
        ensure!(
            bytemuck::cast_slice::<u8, f32>(&up_s[..up_s_bytes])
                .iter()
                .all(|x| x.is_finite()),
            "non-finite value in {up_s_name}"
        );
        ensure!(
            bytemuck::cast_slice::<u8, f32>(&dn_s[..dn_s_bytes])
                .iter()
                .all(|x| x.is_finite()),
            "non-finite value in {dn_s_name}"
        );
        Ok(())
    }
}

pub(crate) const fn has_magi2_experts(arch: Architecture) -> bool {
    arch.expert_dim == 512 && arch.expert_hidden == 2048
}

pub(super) struct SlotPtrs {
    up_w_ptr: *mut u8,
    up_w_len: usize,
    up_s_ptr: *mut u8,
    up_s_len: usize,
    dn_w_ptr: *mut u8,
    dn_w_len: usize,
    dn_s_ptr: *mut u8,
    dn_s_len: usize,
    relative: Option<[(*mut u8, usize); 2]>,
}

// Workers borrow these addresses from the pool for the duration of a scoped
// thread. All dereferences require exclusive slot ownership.
#[allow(unsafe_code)]
unsafe impl Sync for SlotPtrs {}

pub(crate) struct RawSlot {
    pub up: RawInt4,
    pub dn: RawInt4,
    ptrs: SlotPtrs,
    buffers: [Array; 2],
    relative: Option<RelativeScales>,
}

struct RelativeScales {
    buffers: [Array; 2],
    values: [Array; 2],
}

impl RelativeScales {
    fn new(zeros: &[u32], up: [i32; 2], down: [i32; 2]) -> Result<Self> {
        let (a, u) = allocate_codes(zeros, &up)?;
        let (b, d) = allocate_codes(zeros, &down)?;
        Ok(Self {
            buffers: [a, b],
            values: [u.view::<u8>()?, d.view::<u8>()?],
        })
    }

    fn align(&mut self, offsets: [usize; 2]) -> Result<[(*mut u8, usize); 2]> {
        for ((value, buffer), offset) in self.values.iter_mut().zip(&self.buffers).zip(offsets) {
            let shape = value.shape();
            let words = [shape[0], shape[1] / 4];
            *value = code_view(buffer, &words, offset)?.view::<u8>()?;
            value.eval()?;
        }
        let pointers = self
            .values
            .each_ref()
            .map(|a| (u8::array_data(a).cast_mut(), a.nbytes()));
        ensure!(
            pointers.iter().all(|(ptr, _)| !ptr.is_null()),
            "missing relative scale storage"
        );
        Ok(pointers)
    }
}

pub(crate) struct ExpertCodebook<'a> {
    pub(super) relative: &'a Array,
    pub(super) table: &'a Array,
    pub(super) experts: usize,
}

impl RawSlot {
    pub(crate) fn codebook<'a>(
        &'a self,
        tables: Option<&'a [Array; 2]>,
        experts: usize,
        gate: bool,
    ) -> Result<Option<ExpertCodebook<'a>>> {
        let idx = usize::from(!gate);
        match (&self.relative, tables) {
            (None, None) => Ok(None),
            (Some(scales), Some(lut)) => Ok(Some(ExpertCodebook {
                relative: &scales.values[idx],
                table: &lut[idx],
                experts,
            })),
            _ => anyhow::bail!("expert bank and lookup table disagree"),
        }
    }
}

/// A streaming layer reuses a small ring. A pinned layer keeps one slot per window.
pub(crate) struct RawSlotPool {
    slots: Vec<RawSlot>,
    batch: usize,
    offsets: Option<[usize; 4]>,
}

fn code_view(buffer: &Array, shape: &[i32], offset: usize) -> Result<Array> {
    buffer.eval()?;
    let address = u32::array_data(buffer);
    ensure!(!address.is_null(), "missing packed weight storage");
    let start = page_word_shift(offset, address as usize) as i32;
    let end = start + shape.iter().product::<i32>();
    let view = buffer.index(start..end).reshape(shape)?;
    view.eval()?;
    Ok(view)
}

fn allocate_codes(zeros: &[u32], shape: &[i32]) -> Result<(Array, Array)> {
    let words = shape.iter().product::<i32>() + (PAGE_BYTES / size_of::<u32>()) as i32;
    let buffer = Array::from_slice(&zeros[..words as usize], &[words]);
    let view = code_view(&buffer, shape, 0)?;
    Ok((buffer, view))
}

impl RawSlotPool {
    pub(super) fn align(&mut self, weights: &Weights<'_>) -> Result<()> {
        let mut offsets = [0; 4];
        for (i, name) in ["W_gate_up", "W_down"].iter().enumerate() {
            let base = format!("{}{name}.weight", weights.prefix);
            offsets[i] = weights.shard.page_offset(&base)?;
            if self.is_codebook() {
                offsets[i + 2] = weights.shard.page_offset(&format!("{base}_s_rel"))?;
            }
        }
        if self.offsets == Some(offsets) {
            return Ok(());
        }
        for slot in &mut self.slots {
            if let Some(relative) = slot.relative.as_mut() {
                slot.ptrs.relative = Some(relative.align([offsets[2], offsets[3]])?);
            }
            slot.up.codes = code_view(&slot.buffers[0], slot.up.codes.shape(), offsets[0])?;
            slot.dn.codes = code_view(&slot.buffers[1], slot.dn.codes.shape(), offsets[1])?;
            slot.ptrs.up_w_ptr = u32::array_data(&slot.up.codes).cast_mut().cast();
            slot.ptrs.dn_w_ptr = u32::array_data(&slot.dn.codes).cast_mut().cast();
            ensure!(
                !slot.ptrs.up_w_ptr.is_null() && !slot.ptrs.dn_w_ptr.is_null(),
                "missing packed weight view"
            );
        }
        self.offsets = Some(offsets);
        Ok(())
    }

    pub(crate) fn new(
        arch: Architecture,
        batch: usize,
        n_slots: usize,
        encoding: crate::model::Encoding,
    ) -> Result<Self> {
        Self::allocate(arch, batch, n_slots, false, encoding)
    }

    pub(crate) fn pinned(arch: Architecture, batch: usize) -> Result<Self> {
        ensure!(batch > 0);
        Self::allocate(
            arch,
            batch,
            arch.heads * arch.experts.div_ceil(batch),
            true,
            crate::model::Encoding::Signed,
        )
    }

    fn allocate(
        arch: Architecture,
        batch: usize,
        n_slots: usize,
        resident: bool,
        encoding: crate::model::Encoding,
    ) -> Result<Self> {
        ensure!(
            has_magi2_experts(arch) && batch > 0 && n_slots > 0,
            "invalid RawSlotPool parameters"
        );
        let mut slots = Vec::with_capacity(n_slots);
        let windows = arch.experts.div_ceil(batch);
        let codes =
            vec![0u32; batch * 2 * arch.expert_hidden * arch.expert_dim / 8 + PAGE_BYTES / 4];
        let scales = vec![0f32; batch * 2 * arch.expert_hidden];
        for slot in 0..n_slots {
            let b = if resident {
                batch.min(arch.experts - (slot % windows) * batch)
            } else {
                batch
            } as i32;
            let h2 = (2 * arch.expert_hidden) as i32;
            let d = arch.expert_dim as i32;
            let d8 = d / 8;
            let h8 = (arch.expert_hidden / 8) as i32;

            let up_w_shape = [b, h2, d8];
            let up_s_shape = [b, h2];
            let dn_w_shape = [b, d, h8];
            let dn_s_shape = [b, d];

            let (up_buffer, up_codes) = allocate_codes(&codes, &up_w_shape)?;
            let up_scales = Array::from_slice(&scales[..(b * h2) as usize], &up_s_shape);
            let (dn_buffer, dn_codes) = allocate_codes(&codes, &dn_w_shape)?;
            let dn_scales = Array::from_slice(&scales[..(b * d) as usize], &dn_s_shape);
            up_scales.eval()?;
            dn_scales.eval()?;

            // MLX owns these fresh contiguous buffers. Derive raw pointers from the
            // allocation directly, never by casting a shared Rust slice to writable.
            // Each packed word in the scale buffers holds four groups of 16 weights.
            let relative = if encoding == crate::model::Encoding::Codebook {
                Some(RelativeScales::new(
                    &codes,
                    [b * h2, d / 64],
                    [b * d, h8 / 8],
                )?)
            } else {
                None
            };
            let ptrs = SlotPtrs {
                relative: None,
                up_w_ptr: u32::array_data(&up_codes).cast_mut().cast(),
                up_w_len: up_codes.nbytes(),
                up_s_ptr: f32::array_data(&up_scales).cast_mut().cast(),
                up_s_len: up_scales.nbytes(),
                dn_w_ptr: u32::array_data(&dn_codes).cast_mut().cast(),
                dn_w_len: dn_codes.nbytes(),
                dn_s_ptr: f32::array_data(&dn_scales).cast_mut().cast(),
                dn_s_len: dn_scales.nbytes(),
            };
            ensure!(
                !ptrs.up_w_ptr.is_null()
                    && !ptrs.up_s_ptr.is_null()
                    && !ptrs.dn_w_ptr.is_null()
                    && !ptrs.dn_s_ptr.is_null(),
                "missing shared storage for expert weights"
            );
            slots.push(RawSlot {
                up: RawInt4 {
                    codes: up_codes,
                    scales: up_scales,
                },
                dn: RawInt4 {
                    codes: dn_codes,
                    scales: dn_scales,
                },
                ptrs,
                buffers: [up_buffer, dn_buffer],
                relative,
            });
        }
        Ok(Self {
            slots,
            batch,
            offsets: None,
        })
    }

    pub(crate) fn verification(
        weights: &Weights<'_>,
        encoding: crate::model::Encoding,
    ) -> Result<Self> {
        let arch = crate::model::MAGI2;
        for (key, n, k) in [
            ("W_gate_up", 2 * arch.expert_hidden, arch.expert_dim),
            ("W_down", arch.expert_dim, arch.expert_hidden),
        ] {
            encoding.validate_matrix(
                weights.shard,
                &format!("{}{key}", weights.prefix),
                &[1, n, k],
            )?;
        }
        // One active expert in a two-expert slot also exercises the partial final window.
        let mut pool = Self::new(arch, 2, 1, encoding)?;
        pool.align(weights)?;
        // SAFETY: This pool is fresh, exclusively owned and has no GPU consumers.
        #[allow(unsafe_code)]
        unsafe {
            weights.read_raw_into_slot(0..1, pool.ptrs(0))?;
        }
        Ok(pool)
    }

    pub(super) fn is_codebook(&self) -> bool {
        self.slots[0].relative.is_some()
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn batch(&self) -> usize {
        self.batch
    }

    pub(crate) fn get(&self, idx: usize) -> &RawSlot {
        &self.slots[idx]
    }

    pub(super) fn ptrs(&self, idx: usize) -> &SlotPtrs {
        &self.slots[idx].ptrs
    }
}

/// Packed checkpoint words and their channel scales. Codebook banks also
/// need the slot's relative scales before the expert product.
#[derive(Clone)]
pub struct RawInt4 {
    pub codes: Array,
    pub scales: Array,
}

impl RawInt4 {
    pub(super) fn affine_slice(&self, experts: Range<usize>) -> Result<Int4> {
        let shape = self.codes.shape();
        let n = shape[1] as usize;
        let stride = n * shape[2] as usize;
        let words =
            &self.codes.try_as_slice::<u32>()?[experts.start * stride..experts.end * stride];
        let scales = &self.scales.try_as_slice::<f32>()?[experts.start * n..experts.end * n];
        Packed::new(
            PackedRows::full(words.to_vec()),
            scales.to_vec(),
            vec![experts.len() as i32, shape[1], shape[2] * 4],
        )?
        .upload()
    }

    pub(super) fn vector_product(
        &self,
        input: &Array,
        indices: &Array,
        experts: Range<usize>,
    ) -> Result<Array> {
        self.affine_slice(experts)?
            .project(input, Some(indices), false)
    }
}

fn dims(shape: &[usize]) -> Vec<i32> {
    shape.iter().map(|&d| d as i32).collect()
}

pub(super) enum Precision {
    Reference(Rotation),
    W4A8,
}

impl Precision {
    pub fn is_w4a8(&self) -> bool {
        matches!(self, Self::W4A8)
    }
}

pub struct Rotation(Array);

impl Rotation {
    pub fn new() -> Result<Self> {
        let mut table = Vec::with_capacity(256 * 256);
        for i in 0..256 {
            for j in 0..256 {
                let mut sign = 1.;
                for shift in [0, 2, 4, 6] {
                    if (((i ^ j) >> shift) & 3) == 3 {
                        sign = -sign;
                    }
                }
                table.push(sign / 16f32);
            }
        }
        Ok(Self(
            Array::from_slice(&table, &[256, 256]).as_dtype(Dtype::Bfloat16)?,
        ))
    }
    pub fn apply(&self, x: &Array) -> Result<Array> {
        ensure!(
            x.shape().last().is_some_and(|n| n % 256 == 0),
            "ConvRot needs groups of 256"
        );
        Ok(x.reshape(&[-1, 256])?.matmul(&self.0)?.reshape(x.shape())?)
    }
}

thread_local! {
    static SWIGLU: super::Kernel = super::pointwise(activate);
}

fn activate(pair: &[Array]) -> Result<Array, Exception> {
    let (gate, linear) = (&pair[0], &pair[1]);
    let upper = Array::from_f32(7.);
    let gate = ops::minimum(gate.as_type::<f32>()?, &upper)?;
    let linear = ops::minimum(
        ops::maximum(linear.as_type::<f32>()?, Array::from_f32(-7.))?,
        &upper,
    )?;
    let sigmoid = ops::sigmoid(gate.multiply(Array::from_f32(1.702))?)?;
    gate.multiply(sigmoid)?
        .multiply(linear.add(Array::from_f32(1.))?)?
        .as_dtype(Dtype::Bfloat16)
}

pub fn swiglu(pair: &Array) -> Result<Array> {
    let mut shape = pair.shape().to_vec();
    let last = shape.last_mut().unwrap();
    let x = pair.reshape(&[-1, *last])?;
    *last /= 2;
    let gate = x.index((.., ..*last));
    let linear = x.index((.., *last..));
    let y = SWIGLU.with_borrow_mut(|f| f(&[gate, linear]))?;
    Ok(y.reshape(&shape)?)
}

/// Compact signed INT4 stored in RAM; executes via Metal 4 MPP W4A8 or BF16 matmul fallback.
#[derive(Clone)]
pub struct DenseInt4 {
    pub(super) codes: Array,
    pub(super) scales: Array,
}

impl DenseInt4 {
    pub fn can_w4a8(&self, rows: i32) -> bool {
        let s = self.codes.shape();
        rows >= 128 && s.len() == 2 && s[0] % 128 == 0 && (s[1] * 8) % 256 == 0
    }

    pub fn forward_i8(&self, a_i8: &Array, a_scale: &Array) -> Result<Array> {
        mpp_w4a8_blk_dense(a_i8, a_scale, &self.codes, &self.scales)
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let w = dequant_signed_int4(&self.codes, &self.scales)?;
        Ok(x.matmul(w.transpose()?)?)
    }

    pub fn forward_unrotated(&self, x: &Array) -> Result<Array> {
        if self.can_w4a8(x.shape()[0]) {
            let (a_i8, a_scale) = fused_convrot_blk256_i8(x)?;
            self.forward_i8(&a_i8, &a_scale)
        } else {
            self.forward(&fast_convrot(x)?)
        }
    }
}

/// MLX affine INT4 with the reference group size and BF16 scale rounding.
#[derive(Clone)]
pub enum Int4 {
    Signed {
        codes: Array,
        scale: Array,
        bias: Array,
    },
    Codebook(Array),
}

pub(super) enum Packed {
    Signed {
        words: PackedRows<u32>,
        scales: Vec<f32>,
        shape: Vec<i32>,
    },
    Codebook {
        words: PackedRows<u32>,
        channel: Vec<f32>,
        relative: PackedRows<u8>,
        table: Vec<i8>,
        shape: Vec<i32>,
    },
}

pub(crate) fn check_relative(bytes: &[u8]) -> Result<()> {
    ensure!(
        bytes.iter().all(|&v| v < 127),
        "invalid E4M3 codebook scale"
    );
    Ok(())
}

fn codebook_table(levels: &[f32]) -> Result<Vec<i8>> {
    ensure!(
        levels.len() == 16 && levels.iter().all(|x| x.is_finite()),
        "invalid MAGI-2 codebook"
    );
    // Positive E4M3FN and zero have 127 finite encodings. The checkpoint rounds
    // the product to signed INT8 before multiplying by the channel scale.
    let mut table = vec![0i8; 127 * 16];
    for (byte, row) in table.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let e = (byte >> 3) as i32;
        let fraction = (byte & 7) as f32;
        let scale = if e == 0 {
            fraction / 512.
        } else {
            (1. + fraction / 8.) * 2f32.powi(e - 7)
        };
        for (out, level) in row.iter_mut().zip(levels) {
            *out = (scale * level).round_ties_even().clamp(-127., 127.) as i8;
        }
    }
    Ok(table)
}

impl Packed {
    fn new(mut words: PackedRows<u32>, scales: Vec<f32>, shape: Vec<i32>) -> Result<Self> {
        let last = shape.len() - 1;
        ensure!(
            shape[last] % 32 == 0,
            "ConvRot rows require a multiple of 64 input channels"
        );
        // ConvRot stores two's-complement nibbles, low first. MLX uses unsigned affine codes.
        for word in words.as_mut_slice() {
            *word ^= 0x8888_8888;
        }
        Ok(Self::Signed {
            words,
            scales,
            shape,
        })
    }

    pub(super) fn upload(self) -> Result<Int4> {
        match self {
            Self::Signed {
                words,
                scales,
                mut shape,
            } => {
                let last = shape.len() - 1;
                shape[last] /= 4;
                let codes = Array::from_slice(words.as_slice(), &shape);
                let scales = Array::from_slice(&scales, &shape[..last]);
                Int4::from_affine_codes(codes, &scales)
            }
            Self::Codebook {
                words,
                channel,
                relative,
                table,
                mut shape,
            } => {
                let row = shape.last_mut().unwrap();
                *row = row.checked_mul(2).context("codebook width overflow")?;
                let values = super::kernels::expand_codebook(
                    words.as_slice(),
                    &channel,
                    relative.as_slice(),
                    &table,
                    &shape,
                )?;
                let matrix = match values.ndim() {
                    2 => values.transpose()?,
                    3 => values.transpose_axes(&[0, 2, 1])?,
                    _ => anyhow::bail!("invalid ConvRot matrix rank"),
                };
                Ok(Int4::Codebook(matrix))
            }
        }
    }
}

impl Int4 {
    fn from_affine_codes(codes: Array, scales: &Array) -> Result<Self> {
        let mut shape = codes.shape().to_vec();
        let last = shape.len() - 1;
        shape[last] /= 8;
        let scale = ops::broadcast_to(scales.expand_dims(-1)?, &shape)?
            .as_dtype(Dtype::Bfloat16)?
            .contiguous()?;
        let bias = scale
            .multiply(Array::from_f32(-8.))?
            .as_dtype(Dtype::Bfloat16)?;
        Ok(Self::Signed { codes, scale, bias })
    }

    pub fn forward(&self, x: &Array, indices: Option<&Array>) -> Result<Array> {
        self.project(x, indices, true)
    }

    fn project(&self, x: &Array, indices: Option<&Array>, sorted: bool) -> Result<Array> {
        let out = match self {
            Self::Codebook(matrix) => match indices {
                None => x.matmul(matrix)?,
                Some(ids) => ops::gather_mm(x, matrix, None, ids, true)?,
            },
            Self::Signed { codes, scale, bias } => match indices {
                None => ops::quantized_matmul(
                    x,
                    codes,
                    scale,
                    bias,
                    QuantizedMatmulOptions {
                        transpose: true,
                        group_size: Some(64),
                        bits: Some(4),
                        ..Default::default()
                    },
                )?,
                Some(ids) => ops::gather_qmm(
                    x,
                    codes,
                    scale,
                    bias,
                    GatherQmmOptions {
                        rhs_indices: Some(ids),
                        sorted_indices: sorted,
                        transpose: true,
                        group_size: Some(64),
                        bits: Some(4),
                        ..Default::default()
                    },
                )?,
            },
        };
        Ok(out.as_dtype(Dtype::Bfloat16)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::kernels::fused_swiglu_convrot;

    #[test]
    #[ignore = "uses the local Metal device"]
    fn relative_scale_views_keep_their_byte_shapes_across_shards() -> Result<()> {
        let zeros = vec![0u32; PAGE_BYTES / 4 + 4096];
        let mut scales = RelativeScales::new(&zeros, [512, 8], [32, 32])?;
        for offsets in [[1416, 14664], [0, 4092], [14664, 1416]] {
            let ptrs = scales.align(offsets)?;
            for i in 0..2 {
                let (ptr, bytes) = ptrs[i];
                assert_eq!((ptr as usize) % PAGE_BYTES, offsets[i]);
                let expected = if i == 0 { [512, 32] } else { [32, 128] };
                assert_eq!(scales.values[i].shape(), expected);
                assert_eq!(bytes, (expected[0] * expected[1]) as usize);
            }
        }
        Ok(())
    }

    #[test]
    fn codebook_decodes_subnormals_ties_and_saturation() -> Result<()> {
        let levels = [
            0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.25, -0.25, 1., -1., 512., -512., 127.5, -127.5, 0.,
            0.,
        ];
        let table = codebook_table(&levels)?;
        let row = |v: usize| &table[16 * v..16 * v + 16];
        assert_eq!(row(0), &[0; 16]);
        assert_eq!(&row(1)[10..12], &[1, -1]);
        assert_eq!(&row(7)[10..12], &[7, -7]);
        assert_eq!(&row(8)[10..12], &[8, -8]);
        assert_eq!(
            row(56),
            &[0, 2, 2, 0, -2, -2, 0, 0, 1, -1, 127, -127, 127, -127, 0, 0]
        );
        assert_eq!(&row(126)[6..10], &[112, -112, 127, -127]);
        assert!(codebook_table(&levels[..15]).is_err());
        assert!(codebook_table(&[f32::NAN; 16]).is_err());
        Ok(())
    }

    #[test]
    fn invalid_relative_scales_and_shapes_fail_before_gpu_submission() {
        for scale in [127u8, 128, 255] {
            assert!(
                crate::engine::kernels::expand_codebook(
                    &[0; 2],
                    &[1.],
                    &[scale],
                    &[0; 127 * 16],
                    &[1, 16]
                )
                .is_err()
            );
        }
        for shape in [&[0, 16][..], &[-1, -1, 16], &[1, 17], &[1, 1, 1, 16]] {
            assert!(
                crate::engine::kernels::expand_codebook(
                    &[0; 2],
                    &[1.],
                    &[0],
                    &[0; 127 * 16],
                    shape
                )
                .is_err()
            );
        }
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn signed_nibbles_and_kronecker_convrot_match_scalar_values() -> Result<()> {
        let rot = Rotation::new()?;
        let mut x = vec![0f32; 256];
        x[0] = 16.;
        let x = Array::from_slice(&x, &[1, 256]).as_dtype(Dtype::Bfloat16)?;
        let rotated = rot.apply(&x)?;
        assert_eq!(
            &rotated.as_type::<f32>()?.try_as_slice::<f32>()?[..5],
            &[1., 1., 1., -1., 1.]
        );
        assert_eq!(
            rot.apply(&rotated)?
                .as_type::<f32>()?
                .try_as_slice::<f32>()?,
            x.as_type::<f32>()?.try_as_slice::<f32>()?
        );
        let w = Packed::new(
            PackedRows::full(vec![0x7878_7878; 256 * 32]),
            vec![0.25; 256],
            vec![256, 128],
        )?
        .upload()?;
        let y = w.forward(&x, None)?.as_type::<f32>()?;
        assert!(y.try_as_slice::<f32>()?.iter().all(|v| *v == -32.));
        let mut other = vec![0f32; 256];
        other[1] = 16.;
        let other = Array::from_slice(&other, &[1, 256]).as_dtype(Dtype::Bfloat16)?;
        assert_eq!(
            w.forward(&other, None)?
                .as_type::<f32>()?
                .try_as_slice::<f32>()?[0],
            28.
        );
        // Verify fused_swiglu_convrot matches separate activation + ConvRot
        let pair_data: Vec<f32> = (0..4 * 512)
            .map(|i| ((i * 37 % 101) - 50) as f32 / 16.)
            .collect();
        let pair = Array::from_slice(&pair_data, &[4, 512]).as_dtype(Dtype::Bfloat16)?;
        let fused = fused_swiglu_convrot(&pair)?.as_type::<f32>()?;
        assert_eq!(fused.shape(), &[4, 256]);
        Ok(())
    }
}
