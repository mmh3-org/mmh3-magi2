use super::MPP_HEADER;
use anyhow::{Result, ensure};
use mlx_rs::{
    Array, Dtype,
    fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput},
};

use crate::engine::tiles::{MAX_ATTENTION_ROWS, attention_bank_elements};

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
inline vec<bfloat, 8> packed_fragment(const threadgroup bfloat* row) {
    return as_type<vec<bfloat, 8>>(*(const threadgroup uint4*)row);
}
template <bool TAIL>
inline void attend_block(const thread vec<bfloat, 8> (&query)[8],
                         const threadgroup bfloat* key,
                         const threadgroup bfloat* value,
                         uint start,
                         uint count,
                         short2 at,
                         thread float2& hi,
                         thread float2& mass,
                         thread vec<float, 8> (&acc)[8]) {
    // MLX scales logits in base two and updates each softmax denominator 16 keys at a time.
    constexpr float scale = 0.088388346135616302f * 1.44269504089f;
    const int valid = TAIL ? int(count) - int(start) : 32;
    vec<float, 8> scores[2] = {vec<float, 8>(0), vec<float, 8>(0)};
    _Pragma("clang loop unroll(full)")
    for (short d = 0; d < 8; ++d) {
        auto a = packed_fragment(key + d * 256);
        auto b = packed_fragment(key + d * 256 + 2048);
        mul_frag<true, bfloat, bfloat, float>(scores[0], scores[1], query[d], a, b);
    }
    float2 next = hi;
    if constexpr (TAIL) {
        _Pragma("clang loop unroll(full)")
        for (short r = 0; r < 2; ++r) {
            float top = -3.402823466e+38f;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 2; ++j) {
                _Pragma("clang loop unroll(full)")
                for (short i = 0; i < 4; ++i)
                    scores[j][4 * r + i] *= scale;
                if (valid < 32) {
                    _Pragma("clang loop unroll(full)")
                    for (short i = 0; i < 4; ++i)
                        if (valid <= 16 * j + at.x + i)
                            scores[j][4 * r + i] = -INFINITY;
                }
                top = max(top, max(max(scores[j][4 * r], scores[j][4 * r + 1]),
                                   max(scores[j][4 * r + 2], scores[j][4 * r + 3])));
            }
            top = max(top, simd_shuffle_xor(top, ushort(1)));
            next[r] = max(hi[r], max(top, simd_shuffle_xor(top, ushort(8))));
        }
    } else {
        // Apply the finite floor after scaling. If every dot product overflows to
        // negative infinity, scaling the floor itself can erase the sink.
        float2 peak;
        _Pragma("clang loop unroll(full)")
        for (short r = 0; r < 2; ++r) {
            float2 parts;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 2; ++j) {
                parts[j] = max(max(scores[j][4 * r], scores[j][4 * r + 1]),
                               max(scores[j][4 * r + 2], scores[j][4 * r + 3]));
            }
            peak[r] = max(parts.x, parts.y);
        }
        peak = max(peak, simd_shuffle_xor(peak, ushort(1)));
        peak = max(peak, simd_shuffle_xor(peak, ushort(8)));
        next = max(hi, max(float2(-3.402823466e+38f), peak * scale));
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; ++j) {
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; ++i)
                scores[j][i] *= scale;
        }
    }
    // Most key blocks leave both maxima unchanged. In that case the
    // scale is exactly one, including for the running denominator.
    if (simd_any(any(next > hi))) {
        const float2 factor = fast::exp2(hi - next);
        hi = next;
        mass *= factor;
        _Pragma("clang loop unroll(full)")
        for (short d = 0; d < 8; ++d) {
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; ++i)
                acc[d][i] *= factor[i >> 2];
        }
    }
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
    _Pragma("clang loop unroll(full)")
    for (short d = 0; d < 8; d += 2) {
        if (d == 4)
            threadgroup_barrier(mem_flags::mem_none);
        // Both 16-key halves use the updated maximum. Only the value
        // product spans 32 keys at once, preserving the denominator order.
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, false, true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto left = op.template get_left_input_cooperative_tensor<float, bfloat, float>();
        auto right = op.template get_right_input_cooperative_tensor<float, bfloat, float>();
        auto dst = op.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, float>();
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; ++j) {
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; ++i) {
                left[j * 8 + i] = scores[j][i];
                dst[j * 8 + i] = acc[d + j][i];
            }
            _Pragma("clang loop unroll(full)")
            for (short n = 0; n < 2; ++n) {
                auto v = packed_fragment(value + (d + n) * 256 + j * 2048);
                _Pragma("clang loop unroll(full)")
                for (short i = 0; i < 8; ++i)
                    right[j * 16 + n * 8 + i] = v[i];
            }
        }
        op.run(left, right, dst);
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; ++j) {
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; ++i)
                acc[d + j][i] = dst[j * 8 + i];
        }
    }
}
"#;
const GQA_CORE: &str = r#"
    const uint group = thread_position_in_threadgroup.x >> 5;
    const uint head = threadgroup_position_in_grid.z;
    // All four groups participate in every barrier, including groups beyond the last query.
    const uint base = threadgroup_position_in_grid.y * 64 + group * 16;
    const short2 at = frag_coord(thread_position_in_threadgroup.x & 31);
    const uint count = q_shape[2];
    const uint stride = count * 128;
    const uint padded = (count + 31u) & ~31u;
    const uint offset = (head / 8) * padded * 128;
    const uint lane = thread_position_in_threadgroup.x & 31;
    const device bfloat* rows = q + head * stride;
    const uint qlo = min(base + uint(at.y), count - 1) * 128 + at.x;
    const uint qhi = min(base + uint(at.y + 8), count - 1) * 128 + at.x;
    vec<bfloat, 8> query[8];
    vec<float, 8> acc[8];
    _Pragma("clang loop unroll(full)")
    for (short d = 0; d < 8; ++d) {
        query[d] = rows_pair(rows + d * 16, qlo, qhi);
        acc[d] = vec<float, 8>(0);
    }
    // Conversion to base two can overflow even for a finite BF16 sink.
    // Keep its unit mass when the first block contains only negative infinities.
    float2 hi = float2(max(float(sinks[head]) * 1.44269504089f, -3.402823466e+38f));
    float2 mass = float2(1.0f);
    threadgroup uint4 tile[1024];
    for (uint start = 0; start < count; start += 32) {
        const uint block = offset + start * 128;
        // Device reads can overlap the last value product. The shared tile cannot
        // change until all four groups finish reading it.
        uint4 next_k[4], next_v[4];
        _Pragma("clang loop unroll(full)")
        for (uint pass = 0; pass < 4; ++pass) {
            const uint i = pass * 128 + thread_position_in_threadgroup.x;
            next_k[pass] = ((const device uint4*)(k + block))[i];
            next_v[pass] = ((const device uint4*)(v + block))[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint pass = 0; pass < 4; ++pass) {
            const uint i = pass * 128 + thread_position_in_threadgroup.x;
            tile[i] = next_k[pass];
            tile[512 + i] = next_v[pass];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup bfloat* key = (const threadgroup bfloat*)(tile + lane);
        const threadgroup bfloat* value = (const threadgroup bfloat*)(tile + 512 + lane);
        if (start + 32 <= count)
            attend_block<false>(query, key, value, start, count, at, hi, mass, acc);
        else
            attend_block<true>(query, key, value, start, count, at, hi, mass, acc);
    }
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
const PACK_KV_CORE: &str = r#"
    // Each lane consumes one pair of four BF16 values eight rows apart.
    // All eight query heads reuse this layout. One 32 x 128 block holds
    // two 16-row halves, each with eight tiles of 32 such lane pairs.
    const uint idx = thread_position_in_grid.x;
    const uint count = k_shape[2];
    const uint padded = (count + 31u) & ~31u;
    const uint head = idx / (16 * padded);
    const uint within = idx % (16 * padded);
    const uint block = (within >> 9) * 32;
    const uint tile = within >> 5;
    const short2 at = frag_coord(idx & 31);
    const uint row = block + 16 * ((tile >> 3) & 1) + at.y;
    const uint col = (tile & 7) * 16 + at.x;
    // A masked score still participates in the product with V.
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 2; ++i) {
        const uint r = row + 8 * i;
        const uint dst = idx * 8 + 4 * i;
        const uint src = (head * count + r) * 128 + col;
        *(device bfloat4*)(pk + dst) = r < count ? *(const device bfloat4*)(k + src) : bfloat4(0);
        *(device bfloat4*)(pv + dst) = r < count ? *(const device bfloat4*)(v + src) : bfloat4(0);
    }
"#;

thread_local! {
    static PACK_KV: MetalKernel = MetalKernel::new(
        "magi2_pack_kv",
        &["k", "v"],
        &["pk", "pv"],
        PACK_KV_CORE,
        MetalKernelOptions {
            header: MPP_HEADER.to_owned(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("MAGI-2 attention layout");

    static GATED_FULL: MetalKernel = MetalKernel::new(
        "magi2_gqa_64_heads",
        &["q", "k", "v", "sinks", "gate"],
        &["out"],
        GQA_CORE,
        MetalKernelOptions {
            header: format!("{MPP_HEADER}\n{GQA_HELPER}"),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("MAGI-2 BF16 attention");
}

pub(super) fn attention_bank(rows: i32) -> MetalKernelOutput {
    MetalKernelOutput {
        shape: vec![attention_bank_elements(rows)],
        dtype: Dtype::Bfloat16,
    }
}

pub(in crate::engine) struct PackedQkv {
    pub(super) query: Array,
    pub(super) key: Array,
    pub(super) value: Array,
}

impl PackedQkv {
    pub(super) fn from_heads(q: &Array, k: &Array, v: &Array) -> Result<Self> {
        let [1, 64, t, 128] = *q.shape() else {
            anyhow::bail!("expected 64 query heads of width 128")
        };
        ensure!(
            (9..=MAX_ATTENTION_ROWS).contains(&t)
                && k.shape() == [1, 8, t, 128]
                && v.shape() == k.shape()
                && [k, v].iter().all(|x| x.dtype() == Dtype::Bfloat16)
        );
        let packed = PACK_KV.with(|kernel| unsafe {
            kernel.apply(
                &[k, v],
                &[attention_bank(t), attention_bank(t)],
                (attention_bank_elements(t) / 8, 1, 1),
                (256, 1, 1),
                MetalKernelApplyOptions::default(),
            )
        })?;
        let [key, value] = packed
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected two attention banks"))?;
        Ok(Self {
            query: q.clone(),
            key,
            value,
        })
    }

    pub(in crate::engine) fn attend(&self, sinks: &Array, gate: &Array) -> Result<Array> {
        let Self { query, key, value } = self;
        let [1, 64, t, 128] = *query.shape() else {
            anyhow::bail!("expected 64 query heads of width 128")
        };
        ensure!((9..=MAX_ATTENTION_ROWS).contains(&t));
        ensure!(key.shape() == [attention_bank_elements(t)] && value.shape() == key.shape());
        ensure!(sinks.size() == 64 && gate.shape() == [t, 64] && gate.dtype() == Dtype::Float32);
        ensure!(
            [query, key, value, sinks]
                .iter()
                .all(|x| x.dtype() == Dtype::Bfloat16)
        );
        let mut output = GATED_FULL.with(|kernel| unsafe {
            kernel.apply(
                &[query, key, value, sinks, gate],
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
}

pub(in crate::engine) fn full_gqa(
    q: &Array,
    k: &Array,
    v: &Array,
    sinks: &Array,
    gate: &Array,
) -> Result<Array> {
    PackedQkv::from_heads(q, k, v)?.attend(sinks, gate)
}
