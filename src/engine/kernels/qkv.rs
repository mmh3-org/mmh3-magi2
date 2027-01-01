use super::{
    Array, Dtype, MPP_HEADER, MetalKernel, MetalKernelApplyOptions, MetalKernelOptions,
    MetalKernelOutput, QKV_NORM, Result, TemplateArg, WEIGHT_PAIR, ensure,
    gqa::{PackedQkv, attention_bank},
};
use crate::engine::{
    int4::DenseInt4,
    tiles::{modal_qkv_rows, qkv_grid_threads, qkv_matrix_rows},
};

const PROJECT: &str = r#"
    const uint tid = thread_position_in_threadgroup.x;
    const uint group = tid >> 5, lane = tid & 31;
    const short2 at = frag_coord(ushort(lane));
    const uint count = x_shape[0];
    const uint gid = threadgroup_position_in_grid.x;
    const uint band = (gid / (4 * 80)) * 4;
    const uint height = min(4u, (count + 31) / 32 - band);
    const uint pos = gid % (4 * 80);
    const uint head = pos / height;
    const uint first = (band + pos % height) * 32;

    const uint modality = VIDEO == 0 || first < uint(VIDEO) ? 0 : (first < uint(AV) ? 1 : 2);
    const uint channel = modality * 10240 + head * 128 + group * 32 + at.y;
    float scale[4];
    channel_scales<false, 16>(scales, channel, scale);
    const device bfloat* rows[4];
    _Pragma("clang loop unroll(full)")
    for (ushort i = 0; i < 4; ++i) {
        const uint r = min(count - 1, first + at.y + i * 8);
        rows[i] = x + size_t(r) * 6144 + at.x;
    }
    vec<float, 8> acc[2][2];
    _Pragma("clang loop unroll(full)")
    for (ushort i = 0; i < 2; ++i) {
        acc[i][0] = vec<float, 8>(0);
        acc[i][1] = vec<float, 8>(0);
    }
    _Pragma("clang loop unroll_count(2)")
    for (uint k = 0; k < 6144; k += 16) {
        vec<bfloat, 8> right[2];
        weight_pair<false, 6144, 16>(codes, channel, k + at.x, scale, right);
        _Pragma("clang loop unroll(full)")
        for (ushort m = 0; m < 2; ++m) {
            vec<bfloat, 8> left;
            _Pragma("clang loop unroll(full)")
            for (ushort r = 0; r < 2; ++r) {
                const bfloat4 v = *(const device bfloat4*)(rows[2 * m + r] + k);
                _Pragma("clang loop unroll(full)")
                for (ushort j = 0; j < 4; ++j)
                    left[4 * r + j] = v[j];
            }
            mul_frag<true, bfloat, bfloat, float>(acc[m][0], acc[m][1], left, right[0], right[1]);
        }
    }

    // RMS needs a whole head. Round as the separate projection does before exchanging columns.
    threadgroup bfloat4 tile[1024];
    _Pragma("clang loop unroll(full)")
    for (ushort m = 0; m < 2; ++m) {
        _Pragma("clang loop unroll(full)")
        for (ushort r = 0; r < 2; ++r) {
            const uint y = at.y + 16 * m + 8 * r;
            _Pragma("clang loop unroll(full)")
            for (ushort n = 0; n < 2; ++n) {
                bfloat4 value;
                _Pragma("clang loop unroll(full)")
                for (ushort j = 0; j < 4; ++j)
                    value[j] = bfloat(acc[m][n][4 * r + j]);
                tile[y * 32 + group * 8 + 4 * n + at.x / 4] = value;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint padded = (count + 31) & ~31u;
    for (uint row = group; row < 32; row += 4) {
        const uint t = first + row;
        bfloat4 value = tile[row * 32 + lane];
        if (head < 72 && t < count)
            value = normalise_head(value, (head < 64 ? qw : kw) + modality * 128, sine, cosine, t, lane);
        if (head < 64) {
            if (t < count)
                ((device bfloat4*)query)[(head * count + t) * 32 + lane] = value;
        } else {
            // Invert frag_coord to store directly in the two half-tiles consumed by attention.
            const uint slot = (lane & 1) | ((row & 3) << 1) | ((lane & 2) << 2) | ((row & 4) << 2);
            const uint half_tile = (head % 8) * (padded / 16) + t / 16;
            const uint pair = (half_tile * 8 + lane / 4) * 32 + slot;
            device bfloat* bank = head < 72 ? pk : pv;
            ((device bfloat4*)bank)[2 * pair + ((row >> 3) & 1)] = t < count ? value : bfloat4(0);
        }
    }
"#;

thread_local! {
    static QKV: MetalKernel = MetalKernel::new(
        "magi2_qkv",
        &["x", "codes", "scales", "qw", "kw", "sine", "cosine"],
        &["query", "pk", "pv"],
        PROJECT,
        MetalKernelOptions {
            header: [MPP_HEADER, WEIGHT_PAIR, QKV_NORM].concat(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("MAGI-2 QKV kernel");
}

pub(in crate::engine) fn project_qkv(
    x: &Array,
    weights: &DenseInt4,
    qw: &Array,
    kw: &Array,
    sine: &Array,
    cosine: &Array,
    sizes: Option<[i32; 3]>,
) -> Result<PackedQkv> {
    let [rows, 6144] = *x.shape() else {
        anyhow::bail!("expected MAGI-2 QKV inputs of width 6144")
    };
    ensure!(qkv_matrix_rows(rows) && x.dtype() == Dtype::Bfloat16);
    let (groups, video, av) = match sizes {
        Some([v, a, t]) => {
            ensure!(modal_qkv_rows(v, a, t) && v + a + t == rows);
            (3, v, v + a)
        }
        None => (1, 0, 0),
    };
    ensure!(
        weights.codes.shape() == [groups * 10240, 768]
            && weights.codes.dtype() == Dtype::Uint32
            && weights.scales.shape() == [groups * 10240]
            && weights.scales.dtype() == Dtype::Float32,
        "invalid signed MAGI-2 QKV matrix"
    );
    let norm = groups as usize * 128;
    ensure!(qw.size() == norm && kw.size() == norm);
    ensure!(sine.shape() == [rows, 1, 48] && cosine.shape() == sine.shape());
    ensure!(
        [qw, kw, sine, cosine]
            .iter()
            .all(|a| a.dtype() == Dtype::Float32)
    );
    let q = MetalKernelOutput {
        shape: vec![1, 64, rows, 128],
        dtype: Dtype::Bfloat16,
    };
    let result = QKV.with(|kernel| unsafe {
        kernel.apply(
            &[x, &weights.codes, &weights.scales, qw, kw, sine, cosine],
            &[q, attention_bank(rows), attention_bank(rows)],
            (qkv_grid_threads(rows), 1, 1),
            (128, 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![
                    ("VIDEO".into(), TemplateArg::Int(video)),
                    ("AV".into(), TemplateArg::Int(av)),
                ],
                ..Default::default()
            },
        )
    })?;
    let [query, key, value] = result
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected three QKV outputs"))?;
    Ok(PackedQkv { query, key, value })
}
