use super::{
    Array, Dtype, MPP_HEADER, MetalKernel, MetalKernelApplyOptions, MetalKernelOptions,
    MetalKernelOutput, Result, TemplateArg, WEIGHT_PAIR, ensure, expert::HEADER,
};
use crate::engine::{
    int4::DenseInt4,
    tiles::{attention_output_rows, attention_output_threads, mlp_matrix_rows, outer_matrix_rows},
};

thread_local! {
    static SPLIT: MetalKernel = MetalKernel::new(
        "magi2_mlp_split",
        &["x", "wp", "sp", "ws", "ss", "wt", "st"], &["heads", "common_out", "modality"],
        BRANCHES, projection_options(),
    ).expect("MAGI-2 split and gate projections");
    static ROTATE: MetalKernel = MetalKernel::new(
        "magi2_mlp_rotate",
        &["h0", "h1", "h2", "h3", "h4", "h5", "h6", "h7",
          "h8", "h9", "h10", "h11", "h12", "h13", "h14", "h15"],
        &["joined"], ROTATE_HEADS,
        MetalKernelOptions {
            header: [MPP_HEADER, HEADER].concat(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        }
    ).expect("MAGI-2 expert head rotation");
    static MERGE: MetalKernel = MetalKernel::new(
        "magi2_mlp_merge",
        &["route", "common_in", "modality", "wm", "sm", "ws", "ss", "wt", "st"],
        &["out"], COMBINE, projection_options(),
    ).expect("MAGI-2 merge and down projections");
}

fn projection_options() -> MetalKernelOptions {
    MetalKernelOptions {
        header: [MPP_HEADER, WEIGHT_PAIR, HEADER, PROJECT].concat(),
        ensure_row_contiguous: true,
        atomic_outputs: false,
    }
}

fn output(shape: Vec<i32>) -> MetalKernelOutput {
    MetalKernelOutput {
        shape,
        dtype: Dtype::Bfloat16,
    }
}

fn check(weights: &DenseInt4, channels: i32, width: i32) -> Result<()> {
    ensure!(
        weights.codes.shape() == [channels, width / 8]
            && weights.codes.dtype() == Dtype::Uint32
            && weights.scales.shape() == [channels]
            && weights.scales.dtype() == Dtype::Float32,
        "invalid MAGI-2 projection weight layout"
    );
    Ok(())
}

#[derive(Clone, Copy)]
pub(in crate::engine) struct Batch {
    video: i32,
    av: i32,
    rows: i32,
    tiles: i32,
}

impl Batch {
    pub(in crate::engine) fn new(sizes: [i32; 3]) -> Option<Self> {
        let [video, audio, text] = sizes;
        let av = video.checked_add(audio)?;
        let rows = av.checked_add(text)?;
        if ![video, audio, text, rows].into_iter().all(mlp_matrix_rows) {
            return None;
        }
        let tiles = sizes.into_iter().map(|n| (n + 31) / 32).sum();
        Some(Self {
            video,
            av,
            rows,
            tiles,
        })
    }

    fn options(self) -> MetalKernelApplyOptions {
        MetalKernelApplyOptions {
            template_args: vec![
                ("VIDEO".into(), TemplateArg::Int(self.video)),
                ("AV".into(), TemplateArg::Int(self.av)),
            ],
            ..Default::default()
        }
    }

    pub(in crate::engine) fn split(
        self,
        x: &Array,
        [split, shared, modality]: [&DenseInt4; 3],
    ) -> Result<[Array; 3]> {
        let n = self.rows;
        ensure!(x.shape() == [n, 6144] && x.dtype() == Dtype::Bfloat16);
        check(split, 8192, 6144)?;
        check(shared, 4096, 6144)?;
        check(modality, 12288, 6144)?;
        let result = SPLIT.with(|kernel| unsafe {
            kernel.apply(
                &[
                    x,
                    &split.codes,
                    &split.scales,
                    &shared.codes,
                    &shared.scales,
                    &modality.codes,
                    &modality.scales,
                ],
                &[
                    output(vec![16, n, 512]),
                    output(vec![n, 2048]),
                    output(vec![n, 2048]),
                ],
                (self.tiles * 128 * 128, 1, 1),
                (128, 1, 1),
                self.options(),
            )
        })?;
        result
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected three MLP branches"))
    }

    pub(in crate::engine) fn rotate(self, heads: &[Array]) -> Result<Array> {
        let n = self.rows;
        ensure!(
            heads.len() == 16
                && heads
                    .iter()
                    .all(|a| a.shape() == [n, 512] && a.dtype() == Dtype::Bfloat16)
        );
        let inputs = heads.iter().collect::<Vec<_>>();
        let mut values = ROTATE.with(|kernel| unsafe {
            kernel.apply(
                &inputs,
                &[output(vec![n, 8192])],
                (((n + 15) / 16) * 32 * 256, 1, 1),
                (256, 1, 1),
                Default::default(),
            )
        })?;
        Ok(values.remove(0))
    }

    pub(in crate::engine) fn merge(
        self,
        inputs: [&Array; 3],
        [merge, shared, modality]: [&DenseInt4; 3],
    ) -> Result<Array> {
        let [route, common, specific] = inputs;
        let n = self.rows;
        ensure!(
            route.shape() == [n, 8192]
                && common.shape() == [n, 2048]
                && specific.shape() == [n, 2048]
                && inputs.iter().all(|a| a.dtype() == Dtype::Bfloat16)
        );
        check(merge, 6144, 8192)?;
        check(shared, 6144, 2048)?;
        check(modality, 18432, 2048)?;
        let mut values = MERGE.with(|kernel| unsafe {
            kernel.apply(
                &[
                    route,
                    common,
                    specific,
                    &merge.codes,
                    &merge.scales,
                    &shared.codes,
                    &shared.scales,
                    &modality.codes,
                    &modality.scales,
                ],
                &[output(vec![n, 6144])],
                (self.tiles * 48 * 128, 1, 1),
                (128, 1, 1),
                self.options(),
            )
        })?;
        Ok(values.remove(0))
    }
}

const PROJECT: &str = r#"
struct ModalityTile {
    uint first;
    uint end;
    uint mode;
    uint column;
};

// A partial tile cannot take weights from the next modality.
inline ModalityTile modality_tile(uint gid, uint video, uint av, uint count, uint columns, uint band) {
    const uint v = (video + 31) / 32;
    const uint va = v + (av - video + 31) / 32;
    const uint total = va + (count - av + 31) / 32;
    const uint base = (gid / (columns * band)) * band;
    const uint height = min(band, total - base);
    const uint pos = gid % (columns * band);
    const uint tile = base + pos % height;
    const uint column = pos / height;
    if (tile < v) return {32 * tile, video, 0, column};
    if (tile < va) return {video + 32 * (tile - v), av, 1, column};
    return {av + 32 * (tile - va), count, 2, column};
}

template<uint K>
inline void project_pair(const device bfloat* input, const device uint* words,
                         const device float* scales, ModalityTile tile, uint channel,
                         uint stride, short2 at, thread vec<float, 8> (&acc)[2][2]) {
    const device bfloat* x[4];
    float scale[4];
    uint addr[4];
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < 4; ++i) {
        const uint r = min(tile.end - 1, tile.first + at.y + 8 * i);
        x[i] = input + size_t(r) * K + at.x;
        const uint row = channel + (i >> 1) * stride + (i & 1) * 8;
        scale[i] = float(bfloat(scales[row]));
        addr[i] = row * K + at.x;
    }
    _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
        acc[m][0] = vec<float, 8>(0);
        acc[m][1] = vec<float, 8>(0);
    }
    _Pragma("clang loop unroll_count(2)") for (uint k = 0; k < K; k += 16) {
        vec<bfloat, 8> right[2];
        _Pragma("clang loop unroll(full)") for (ushort i = 0; i < 4; ++i) {
            const bfloat4 val = convrot_values<false>(words, addr[i] + k, scale[i]);
            _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 4; ++j)
                right[i / 2][4 * (i % 2) + j] = val[j];
        }
        _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
            vec<bfloat, 8> left;
            _Pragma("clang loop unroll(full)") for (ushort r = 0; r < 2; ++r) {
                const bfloat4 val = *(const device bfloat4*)(x[2 * m + r] + k);
                _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 4; ++j)
                    left[4 * r + j] = val[j];
            }
            mul_frag<true, bfloat, bfloat, float>(acc[m][0], acc[m][1], left, right[0], right[1]);
        }
    }
}
"#;

const BRANCHES: &str = r#"
    const uint group = thread_position_in_threadgroup.x >> 5;
    const short2 at = frag_coord(ushort(thread_position_in_threadgroup.x & 31));
    const uint count = x_shape[0];
    const auto tile = modality_tile(threadgroup_position_in_grid.x, VIDEO, AV, count, 128, 8);
    // Two split products share the input tile with both gate products.
    const uint part = tile.column % 4;
    const bool split = part < 2;
    const bool specific = part == 3;
    const uint unit = (split ? tile.column / 2 + part : tile.column / 4) * 4 + group;
    const uint dst = unit * (split ? 32 : 16);
    const uint channel = dst + at.y + (specific ? tile.mode * 4096 : 0);
    const device uint* words = split ? wp : (specific ? wt : ws);
    const device float* scales = split ? sp : (specific ? st : ss);
    vec<float, 8> acc[2][2];
    project_pair<6144>(x, words, scales, tile, channel, split ? 16 : 2048, at, acc);
    _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
        const uint row = tile.first + m * 16 + at.y;
        if (split) {
            device bfloat* head = heads + size_t(dst / 512) * count * 512;
            _Pragma("clang loop unroll(full)") for (ushort n = 0; n < 2; ++n) {
                const auto values = vec<bfloat, 8>(acc[m][n]);
                emit_fragment(head, values, row, tile.end, dst % 512 + n * 16 + at.x, 512);
            }
        } else {
            const auto values = expert_activation(acc[m]);
            emit_fragment(specific ? modality : common_out, values, row, tile.end, dst + at.x, 2048);
        }
    }
"#;

const ROTATE_HEADS: &str = r#"
    const device bfloat* heads[16] = {h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15};
    const uint count = h0_shape[0];
    const uint gid = threadgroup_position_in_grid.x;
    const uint block = gid % 32;
    const uint first = (gid / 32) * 16;
    const device bfloat* src = heads[block / 2] + (block % 2) * 256;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid & 31;
    const short2 at = frag_coord(ushort(lane));
    threadgroup uint4 bank[512];
    _Pragma("clang loop unroll(full)") for (ushort pass = 0; pass < 2; ++pass) {
        const uint tile_col = sg + pass * 8;
        const uint col = tile_col * 16 + at.x;
        const uint r0 = min(count - 1, first + at.y);
        const uint r1 = min(count - 1, first + at.y + 8);
        const uint2 a = *(const device uint2*)(src + size_t(r0) * 512 + col);
        const uint2 b = *(const device uint2*)(src + size_t(r1) * 512 + col);
        bank[tile_col * 32 + lane] = uint4(a, b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint part = (sg / 4) * 8 + (sg % 4);
    vec<float, 8> pair[2];
    rotate_pair(bank, pair, 0, part * 16, lane, 1);
    _Pragma("clang loop unroll(full)") for (ushort r = 0; r < 2; ++r) {
        const auto value = rotated_fragment(pair[r]);
        const uint col = 256 * block + (part + 4 * r) * 16 + at.x;
        emit_fragment(joined, value, first + at.y, count, col, 8192);
    }
"#;

const COMBINE: &str = r#"
    const uint group = thread_position_in_threadgroup.x >> 5;
    const short2 at = frag_coord(ushort(thread_position_in_threadgroup.x & 31));
    const auto tile = modality_tile(threadgroup_position_in_grid.x, VIDEO, AV, common_in_shape[0], 48, 4);
    const uint col = (tile.column * 4 + group) * 32;
    vec<float, 8> merge[2][2], common[2][2], specific[2][2];
    project_pair<8192>(route, wm, sm, tile, col + at.y, 16, at, merge);
    project_pair<2048>(common_in, ws, ss, tile, col + at.y, 16, at, common);
    project_pair<2048>(modality, wt, st, tile, tile.mode * 6144 + col + at.y, 16, at, specific);
    _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
        _Pragma("clang loop unroll(full)") for (ushort n = 0; n < 2; ++n) {
            vec<bfloat, 8> total;
            _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j) {
                // Keep both BF16 addition boundaries in the original order.
                const float a = float(bfloat(merge[m][n][j]));
                const float b = float(bfloat(common[m][n][j]));
                const float c = float(bfloat(specific[m][n][j]));
                total[j] = bfloat(a + float(bfloat(b + c)));
            }
            emit_fragment(out, total, tile.first + m * 16 + at.y, tile.end, col + 16 * n + at.x, 6144);
        }
    }
"#;

const ATTENTION_OUTPUT: &str = r#"
    const uint count = x_shape[0];
    const uint gid = threadgroup_position_in_grid.x;
    const uint band = (gid / (4 * 48)) * 4;
    const uint height = min(4u, (count + 31) / 32 - band);
    const uint pos = gid % (4 * 48);
    const uint first = (band + pos % height) * 32;
    const uint head = pos / height;
    const uint tid = thread_position_in_threadgroup.x;
    const short2 at = frag_coord(ushort(tid & 31));
    const uint col = head * 128 + (tid >> 5) * 32;
    const ModalityTile tile = {first, count, 0, head};
    vec<float, 8> acc[2][2];
    project_pair<8192>(x, words, scales, tile, col + at.y, 16, at, acc);
    _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
        _Pragma("clang loop unroll(full)") for (ushort n = 0; n < 2; ++n) {
            vec<bfloat, 8> result;
            _Pragma("clang loop unroll(full)") for (ushort i = 0; i < 8; ++i) result[i] = bfloat(acc[m][n][i]);
            emit_fragment(out, result, first + 16 * m + at.y, count, col + n * 16 + at.x, 6144);
        }
    }
"#;

thread_local! {
    static PROJECT_OUTPUT: MetalKernel = MetalKernel::new(
        "magi2_attention_output",
        &["x", "words", "scales"],
        &["out"],
        ATTENTION_OUTPUT,
        projection_options(),
    ).expect("MAGI-2 attention output projection");
}

pub(in crate::engine) fn attention_output(x: &Array, w: &DenseInt4) -> Result<Array> {
    let &[rows, 8192] = x.shape() else {
        anyhow::bail!("expected attention output of width 8192")
    };
    ensure!(x.dtype() == Dtype::Bfloat16 && attention_output_rows(rows));
    check(w, 6144, 8192)?;
    let mut out = PROJECT_OUTPUT.with(|kernel| unsafe {
        kernel.apply(
            &[x, &w.codes, &w.scales],
            &[output(vec![rows, 6144])],
            (attention_output_threads(rows), 1, 1),
            (128, 1, 1),
            Default::default(),
        )
    })?;
    Ok(out.remove(0))
}

const OUTER_PRODUCT: &str = r#"
    constexpr uint K = GATE ? 6144u : 16384u;
    constexpr uint COLUMNS = GATE ? 256u : 48u;
    const uint count = x_shape[0];
    const uint gid = threadgroup_position_in_grid.x;
    const auto tile = modality_tile(gid, count, count, count, COLUMNS, 16);
    const uint tid = thread_position_in_threadgroup.x;
    const short2 at = frag_coord(ushort(tid & 31));
    const uint col = (tile.column * 4 + (tid >> 5)) * (GATE ? 16 : 32);
    vec<float, 8> acc[2][2];
    project_pair<K>(x, words, scales, tile, col + at.y, GATE ? 16384u : 16u, at, acc);
    _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
        const uint row = tile.first + 16 * m + at.y;
        if constexpr (GATE) {
            const auto values = expert_activation(acc[m]);
            emit_fragment(out, values, row, count, col + at.x, 16384);
        } else {
            _Pragma("clang loop unroll(full)") for (ushort n = 0; n < 2; ++n) {
                const auto values = vec<bfloat, 8>(acc[m][n]);
                emit_fragment(out, values, row, count, col + n * 16 + at.x, 6144);
            }
        }
    }
"#;

thread_local! {
    static OUTER: MetalKernel = MetalKernel::new(
        "magi2_outer_product", &["x", "words", "scales"], &["out"],
        OUTER_PRODUCT, projection_options(),
    ).expect("MAGI-2 dense layer projection");
}

pub(in crate::engine) fn outer_product(x: &Array, w: &DenseInt4, gate: bool) -> Result<Array> {
    let (width, channels, columns) = if gate {
        (6144, 16384, 256)
    } else {
        (16384, 6144, 48)
    };
    let &[rows, k] = x.shape() else {
        anyhow::bail!("expected a matrix for the dense layer projection");
    };
    ensure!(x.dtype() == Dtype::Bfloat16 && k == width);
    ensure!(outer_matrix_rows(rows) && rows <= 16 * crate::engine::BLOCK_ROWS);
    check(w, if gate { 2 * channels } else { channels }, width)?;
    let mut out = OUTER.with(|kernel| unsafe {
        kernel.apply(
            &[x, &w.codes, &w.scales],
            &[output(vec![rows, channels])],
            (((rows + 31) / 32) * columns * 128, 1, 1),
            (128, 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![("GATE".into(), TemplateArg::Bool(gate))],
                ..Default::default()
            },
        )
    })?;
    Ok(out.remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        int4::{Int4, Rotation, swiglu},
        kernels::tests::{exact, fixture, matrices},
        schedule_blocks,
    };
    use mlx_rs::ops::{self, indexing::IndexOp};

    #[test]
    fn match_mlx_for_each_tail_including_the_shared_branch() {
        for rows in 1..=8192 {
            let last = 1 + (rows - 1) % 2048;
            let groups = ((last + 31) / 32) * (4096 / 32);
            assert_eq!(mlp_matrix_rows(rows), last >= 13 && 512 / groups <= 1);
        }
        for sizes in [
            [1, 128, 129],
            [128, 64, 129],
            [128, 128, 64],
            [2049, 97, 127],
            [1024, 960, 65],
            [i32::MAX, 128, 128],
            [128, -32, 128],
            [0, 128, 224],
        ] {
            assert!(Batch::new(sizes).is_none(), "{sizes:?}");
        }
        for sizes in [
            [1024, 959, 65],
            [2113, 97, 129],
            [30464, 224, 267],
            [61200, 224, 267],
        ] {
            assert!(Batch::new(sizes).is_some(), "{sizes:?}");
        }
        assert!(mlp_matrix_rows(262_143));
        assert!(!mlp_matrix_rows(262_144));
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn mlp_keeps_branch_layout_and_bf16_rounding_between_modalities() -> Result<()> {
        let (split, p) = matrices(1, 8192, 6144, 19)?;
        let (shared, s) = matrices(1, 4096, 6144, 21)?;
        let (modality, t) = matrices(3, 4096, 6144, 23)?;
        let (merge, d) = matrices(1, 6144, 8192, 43)?;
        let (shared_down, u) = matrices(1, 6144, 2048, 47)?;
        let (modality_down, v) = matrices(3, 6144, 2048, 53)?;
        let rot = Rotation::new()?;
        for sizes in [[65, 67, 71], [2048, 97, 65], [2113, 224, 129]] {
            let batch = Batch::new(sizes).unwrap();
            let m = batch.rows;
            let x = fixture(&[m, 6144], 349).as_dtype(Dtype::Bfloat16)?;
            let project = |x: &Array, w: &Int4, gate: bool| -> Result<Array> {
                schedule_blocks(x.shape()[0], true, |range| {
                    let a = w.forward(&rot.apply(&x.index(range))?, None)?;
                    if gate { swiglu(&a) } else { Ok(a) }
                })
            };
            let grouped = |x: &Array, weights: &[Int4], gate: bool| -> Result<Array> {
                let mut start = 0;
                let mut parts = Vec::new();
                for (n, w) in sizes.into_iter().zip(weights) {
                    parts.push(project(&x.index(start..start + n), w, gate)?);
                    start += n;
                }
                Ok(ops::concatenate(&parts, 0)?)
            };
            let xr = rot.apply(&x)?;
            let [heads, a, b] = batch.split(&xr, [&split, &shared, &modality])?;
            let reference = p[0]
                .forward(&xr, None)?
                .reshape(&[m, 16, 512])?
                .transpose_axes(&[1, 0, 2])?
                .contiguous()?;
            exact(&heads, &reference)?;
            exact(&a, &project(&x, &s[0], true)?)?;
            exact(&b, &grouped(&x, &t, true)?)?;
            let chunks = (0..16).map(|i| heads.index(i)).collect::<Vec<_>>();
            let r = batch.rotate(&chunks)?;
            exact(&r, &rot.apply(&ops::concatenate(&chunks, 1)?)?)?;
            let actual = batch.merge(
                [&r, &rot.apply(&a)?, &rot.apply(&b)?],
                [&merge, &shared_down, &modality_down],
            )?;
            let expected = d[0]
                .forward(&r, None)?
                .add(project(&a, &u[0], false)?.add(grouped(&b, &v, false)?)?)?;
            exact(&actual, &expected)?;
            assert!(batch.rotate(&chunks[..15]).is_err());
            assert!(batch.split(&x, [&split, &modality, &shared]).is_err());
            assert!(
                batch
                    .merge([&r, &a, &b], [&merge, &modality_down, &shared_down])
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn attention_output_matches_affine_int4_and_rejects_split_reductions() -> Result<()> {
        let (weights, reference) = matrices(1, 6144, 8192, 83)?;
        let x = fixture(&[2113, 8192], 1711).as_dtype(Dtype::Bfloat16)?;
        for rows in [1, 12, 13, 31, 32] {
            assert!(attention_output(&x.index(..rows), &weights).is_err());
        }
        for rows in [
            33, 34, 47, 63, 64, 65, 127, 128, 129, 195, 2047, 2048, 2049, 2113,
        ] {
            let part = x.index(..rows);
            let expected = reference[0].forward(&part, None)?;
            exact(&attention_output(&part, &weights)?, &expected)?;
        }
        assert!(attention_output(&x.as_type::<f32>()?, &weights).is_err());
        assert!(attention_output(&x.reshape(&[2113 * 2, 4096])?, &weights).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn outer_gate_and_down_match_the_chunked_affine_projections() -> Result<()> {
        let (up, gates) = matrices(1, 32768, 6144, 367)?;
        let (down, outputs) = matrices(1, 6144, 16384, 379)?;
        let rot = Rotation::new()?;
        let x = fixture(&[2081, 6144], 739).as_dtype(Dtype::Bfloat16)?;
        for rows in [33, 63, 64, 224, 267, 513, 2048, 2081] {
            let part = x.index(..rows);
            let hidden = outer_product(&rot.apply(&part)?, &up, true)?;
            let expected = schedule_blocks(rows, true, |range| {
                swiglu(&gates[0].forward(&rot.apply(&part.index(range))?, None)?)
            })?;
            exact(&hidden, &expected)?;
            let y = outer_product(&rot.apply(&hidden)?, &down, false)?;
            let reference = schedule_blocks(rows, true, |range| {
                outputs[0].forward(&rot.apply(&expected.index(range))?, None)
            })?;
            exact(&y, &reference)?;
        }
        assert!(outer_product(&x.index(..32), &up, true).is_err());
        assert!(outer_product(&x.index(..2049), &up, true).is_err());
        assert!(outer_product(&x, &down, true).is_err());
        assert!(outer_product(&x, &down, false).is_err());
        Ok(())
    }
}
