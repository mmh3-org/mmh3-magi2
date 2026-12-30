use super::MPP_HEADER;
use anyhow::{Result, ensure};
use mlx_rs::{
    Array, Dtype,
    fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput},
};

// The Metal output index packs 64 heads of width 128 in a uint.
pub(in crate::engine) const MAX_ROWS: i32 = (u32::MAX / (64 * 128)) as i32;

const GQA_HELPER: &str = r#"
inline vec<bfloat, 8> rows_pair(const device bfloat* p, uint lo, uint hi) {
    vec<bfloat, 8> result;
    const bfloat4 a = *(const device bfloat4*)(p + lo);
    const bfloat4 b = *(const device bfloat4*)(p + hi);
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 4; ++i) {
        result[i] = a[i];
        result[i + 4] = b[i];
    }
    return result;
}
template <bool TAIL>
inline void attend_block(const device bfloat* query,
                         const device bfloat* key,
                         const device bfloat* value,
                         uint start,
                         uint count,
                         short2 at,
                         uint qlo,
                         uint qhi,
                         thread float2& hi,
                         thread float2& mass,
                         thread vec<float, 8> (&acc)[8]) {
    // MLX scales logits in base two and updates each softmax denominator 16 keys at a time.
    constexpr float scale = 0.088388346135616302f * 1.44269504089f;
    const int valid = TAIL ? int(count) - int(start) : 32;
    uint klo[2] = {(start + uint(at.y)) * 128 + at.x, (start + uint(at.y + 16)) * 128 + at.x};
    uint khi[2] = {(start + uint(at.y + 8)) * 128 + at.x, (start + uint(at.y + 24)) * 128 + at.x};
    if (valid < 32) {
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 2; ++j) {
            klo[j] = min(klo[j], (count - 1) * 128 + at.x);
            khi[j] = min(khi[j], (count - 1) * 128 + at.x);
        }
    }
    vec<float, 8> scores[2] = {vec<float, 8>(0), vec<float, 8>(0)};
    _Pragma("clang loop unroll(full)")
    for (short d = 0; d < 8; ++d) {
        auto query_slice = rows_pair(query + d * 16, qlo, qhi);
        auto a = rows_pair(key + d * 16, klo[0], khi[0]);
        auto b = rows_pair(key + d * 16, klo[1], khi[1]);
        mul_frag<true, bfloat, bfloat, float>(scores[0], scores[1], query_slice, a, b);
    }
    float2 next = hi;
    _Pragma("clang loop unroll(full)")
    for (short r = 0; r < 2; ++r) {
        float top = hi[r];
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; ++j) {
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 4; ++i)
                scores[j][4 * r + i] *= scale;
            if (valid < 32) {
                _Pragma("clang loop unroll(full)")
                for (short i = 0; i < 4; ++i)
                    if (valid <= 16 * j + at.x + i)
                        scores[j][4 * r + i] = -3.402823466e+38f;
            }
            top = max(top, max(max(scores[j][4 * r], scores[j][4 * r + 1]),
                               max(scores[j][4 * r + 2], scores[j][4 * r + 3])));
        }
        top = max(top, simd_shuffle_xor(top, ushort(1)));
        next[r] = max(top, simd_shuffle_xor(top, ushort(8)));
    }
    const bool changed = simd_any(any(next > hi));
    float2 factor = fast::exp2(hi - next);
    hi = next;
    mass *= factor;
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 2; ++j) {
        _Pragma("clang loop unroll(full)")
        for (short r = 0; r < 2; ++r) {
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 4; ++i)
                scores[j][4 * r + i] = fast::exp2(scores[j][4 * r + i] - hi[r]);
            float s = (scores[j][4 * r] + scores[j][4 * r + 1]) +
                      (scores[j][4 * r + 2] + scores[j][4 * r + 3]);
            s += simd_shuffle_xor(s, ushort(1));
            s += simd_shuffle_xor(s, ushort(8));
            mass[r] += s;
        }
    }
    if (changed) {
        _Pragma("clang loop unroll(full)")
        for (short d = 0; d < 8; ++d) {
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; ++i)
                acc[d][i] *= factor[i >> 2];
        }
    }
    simdgroup_barrier(mem_flags::mem_none);
    _Pragma("clang loop unroll(full)")
    for (short d = 0; d < 8; d += 2) {
        if (d == 4)
            threadgroup_barrier(mem_flags::mem_none);
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; ++j) {
            auto va = rows_pair(value + d * 16, klo[j], khi[j]);
            auto vb = rows_pair(value + d * 16 + 16, klo[j], khi[j]);
            mul_frag<false, float, bfloat, float>(acc[d], acc[d + 1], scores[j], va, vb);
        }
    }
}
"#;
const GQA_CORE: &str = r#"
    const uint group = thread_position_in_threadgroup.x >> 5;
    const uint head = threadgroup_position_in_grid.z;
    const uint base = (threadgroup_position_in_grid.y * 4 + group) * 16;
    const short2 at = frag_coord(thread_position_in_threadgroup.x & 31);
    const uint count = q_shape[2];
    const uint stride = count * 128;
    const device bfloat* key = k + (head / 8) * stride;
    const device bfloat* value = v + (head / 8) * stride;
    const device bfloat* query = q + head * stride;
    const uint qlo = min(base + uint(at.y), count - 1) * 128 + at.x;
    const uint qhi = min(base + uint(at.y + 8), count - 1) * 128 + at.x;
    vec<float, 8> acc[8];
    _Pragma("clang loop unroll(full)")
    for (short d = 0; d < 8; ++d)
        acc[d] = vec<float, 8>(0);
    float2 hi = float2(float(sinks[head]) * 1.44269504089f);
    float2 mass = float2(1.0f);
    const uint end = count & ~31u;
    for (uint start = 0; start < end; start += 32)
        attend_block<false>(query, key, value, start, count, at, qlo, qhi, hi, mass, acc);
    if (end < count)
        attend_block<true>(query, key, value, end, count, at, qlo, qhi, hi, mass, acc);
    const float2 inverse = 1.0f / mass;
    _Pragma("clang loop unroll(full)")
    for (short r = 0; r < 2; ++r) {
        uint row = base + at.y + r * 8;
        if (row >= count)
            continue;
        // The reference attention rounds to BF16 before applying the FP32 gate.
        const float g = gate[row * 64 + head];
        _Pragma("clang loop unroll(full)")
        for (short d = 0; d < 8; ++d) {
            bfloat4 y;
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 4; ++i)
                y[i] = bfloat(float(bfloat(acc[d][r * 4 + i] * inverse[r])) * g);
            *(device bfloat4*)(out + (row * 64 + head) * 128 + d * 16 + at.x) = y;
        }
    }
"#;
thread_local! {
    static GATED_FULL: MetalKernel = MetalKernel::new("magi2_gqa_64_heads",
        &["q","k","v","sinks","gate"],&["out"],GQA_CORE,
        MetalKernelOptions{header:format!("{MPP_HEADER}\n{GQA_HELPER}"),ensure_row_contiguous:true,atomic_outputs:false}).expect("MAGI-2 BF16 attention");
}

pub(in crate::engine) fn full_gqa(
    q: &Array,
    k: &Array,
    v: &Array,
    sinks: &Array,
    gate: &Array,
) -> Result<Array> {
    let [1, 64, t, 128] = *q.shape() else {
        anyhow::bail!("expected 64 query heads of width 128")
    };
    ensure!((9..=MAX_ROWS).contains(&t) && k.shape() == [1, 8, t, 128] && v.shape() == k.shape());
    ensure!(sinks.size() == 64 && gate.shape() == [t, 64] && gate.dtype() == Dtype::Float32);
    ensure!(
        [q, k, v, sinks]
            .iter()
            .all(|x| x.dtype() == Dtype::Bfloat16)
    );
    let mut output = GATED_FULL.with(|kernel| unsafe {
        kernel.apply(
            &[q, k, v, sinks, gate],
            &[MetalKernelOutput {
                shape: vec![t, 8192],
                dtype: Dtype::Bfloat16,
            }],
            (128, (t + 63) / 64, 64),
            (128, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(output.remove(0))
}
