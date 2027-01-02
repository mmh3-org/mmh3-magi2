#![allow(unsafe_code)]

mod expert;
mod gqa;
pub(super) mod mlp;
pub(super) mod projections;
mod qkv;
pub(super) mod residual;
pub(super) use crate::engine::tiles::MAX_ATTENTION_ROWS;
pub(crate) use expert::{ExpertProjection, ExpertWindow};
pub(super) use gqa::{PackedQkv, full_gqa};
pub(super) use qkv::project_qkv;

use anyhow::{Context, Result, ensure};
use mlx_rs::{
    Array, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
};

const CODEBOOK_EXPAND: &str = r#"
    const uint i = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint groups = uint(rel_shape[1]);
    const uint offset = row * groups + i;
    const uint2 words = uint2(w[2 * offset], w[2 * offset + 1]);
    const uint base = uint(rel[offset]) << 4;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
        const ushort q=ushort(words[j>>1]>>((j & 1)*16));
        char4 values;
        _Pragma("clang loop unroll(full)") for (short t=0;t<4;++t)
            values[t] = lut[base+((q>>(4*t))&15)];
        if constexpr (LEVELS_ONLY)
            ((device char4*)out)[offset*4+j] = values;
        else
            ((device bfloat4*)out)[offset*4+j] = bfloat4(float4(values) * channel[row]);
    }
"#;

thread_local! {
    static K_CODEBOOK_EXPAND: MetalKernel = MetalKernel::new(
        "magi2_codebook_expand", &["w","channel","rel","lut"], &["out"],
        CODEBOOK_EXPAND, MetalKernelOptions {ensure_row_contiguous:true,..Default::default()}
    ).expect("magi2_codebook_expand kernel");
}

pub(super) fn expand_codebook(
    words: &[u32],
    channel: &[f32],
    relative: &[u8],
    lut: &[i8],
    shape: &[i32],
) -> Result<Array> {
    let (&width, head) = shape.split_last().context("missing codebook dimensions")?;
    let rows = i32::try_from(channel.len())?;
    let groups = width / 16;
    ensure!(
        matches!(shape.len(), 2 | 3)
            && head.iter().all(|&n| n > 0)
            && rows > 0
            && groups > 0
            && width % 16 == 0
            && head.iter().try_fold(1i32, |a, &b| a.checked_mul(b)) == Some(rows)
            && relative.len() == rows as usize * groups as usize
            && words.len() == relative.len() * 2
            && lut.len() == 127 * 16
            && relative.len() <= i32::MAX as usize / 16,
        "invalid codebook shape"
    );
    super::int4::check_relative(relative)?;
    let packed = Array::from_slice(words, &[rows, groups * 2]);
    let scales = Array::from_slice(channel, &[rows]);
    let rel = Array::from_slice(relative, &[rows, groups]);
    let table = Array::from_slice(lut, &[127, 16]);
    expand_levels(&packed, &scales, &rel, &table, shape, false)
}

fn expand_levels(
    words: &Array,
    scales: &Array,
    relative: &Array,
    table: &Array,
    shape: &[i32],
    levels_only: bool,
) -> Result<Array> {
    let (&width, head) = shape.split_last().context("missing codebook dimensions")?;
    let rows = head
        .iter()
        .try_fold(1i32, |a, &b| a.checked_mul(b))
        .context("too many codebook rows")?;
    let groups = width / 16;
    ensure!(
        head.iter().all(|&n| n > 0)
            && rows > 0
            && groups > 0
            && width % 16 == 0
            && rows.checked_mul(width).is_some()
            && words.dtype() == Dtype::Uint32
            && words.size() >= (rows * groups * 2) as usize
            && scales.dtype() == Dtype::Float32
            && scales.size() >= rows as usize
            && relative.ndim() == 2
            && relative.shape()[1] == groups
            && relative.shape()[0] >= rows
            && relative.dtype() == Dtype::Uint8
            && table.shape() == [127, 16]
            && table.dtype() == Dtype::Int8,
        "invalid device codebook layout"
    );
    let out = K_CODEBOOK_EXPAND.with(|kernel| unsafe {
        kernel.apply(
            &[words, scales, relative, table],
            &[MetalKernelOutput {
                shape: shape.to_vec(),
                dtype: if levels_only {
                    Dtype::Int8
                } else {
                    Dtype::Bfloat16
                },
            }],
            (groups, rows, 1),
            (groups.min(128), 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![("LEVELS_ONLY".into(), TemplateArg::Bool(levels_only))],
                ..Default::default()
            },
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

const CONVROT_HELPER: &str = r#"
inline void convrot256_simd(thread float v[8]) {
    // Exact 4-stage Kronecker factorisation M^{\otimes 4}/16 of MAGI-2's 256x256 ConvRot matrix,
    // where M = J_4 - 2*anti_diag(4). Each stage computes y_k = 0.5*sum(x) - x_{3-k}.
    // Stage 0: bits 0..1 (local registers)
    {
        float s0 = 0.5f * (v[0] + v[1] + v[2] + v[3]);
        float t0 = s0 - v[3], t1 = s0 - v[2], t2 = s0 - v[1], t3 = s0 - v[0];
        v[0] = t0; v[1] = t1; v[2] = t2; v[3] = t3;
        float s1 = 0.5f * (v[4] + v[5] + v[6] + v[7]);
        float t4 = s1 - v[7], t5 = s1 - v[6], t6 = s1 - v[5], t7 = s1 - v[4];
        v[4] = t4; v[5] = t5; v[6] = t6; v[7] = t7;
    }
    // Stage 1: bits 2..3 (lane ^ 1, 2, 3; lane ^ 3 == 3 - lane)
    for (int k = 0; k < 8; ++k) {
        float a = v[k];
        float b = simd_shuffle_xor(a, 1);
        float c = simd_shuffle_xor(a, 2);
        float d = simd_shuffle_xor(a, 3);
        v[k] = 0.5f * (a + b + c + d) - d;
    }
    // Stage 2: bits 4..5 (lane ^ 4, 8, 12)
    for (int k = 0; k < 8; ++k) {
        float a = v[k];
        float b = simd_shuffle_xor(a, 4);
        float c = simd_shuffle_xor(a, 8);
        float d = simd_shuffle_xor(a, 12);
        v[k] = 0.5f * (a + b + c + d) - d;
    }
    // Stage 3: bits 6..7 (lane ^ 16 and register half 0..3 vs 4..7)
    for (int k = 0; k < 4; ++k) {
        float a = v[k];
        float b = simd_shuffle_xor(a, 16);
        float c = v[k + 4];
        float d = simd_shuffle_xor(c, 16);
        float s = 0.5f * (a + b + c + d);
        v[k]     = s - d;
        v[k + 4] = s - b;
    }
}
"#;

const FAST_CONVROT_SRC: &str = r#"
    uint gid_x = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint block = gid_x >> 5;
    uint lane = gid_x & 31;
    uint K = uint(x_shape[1]);
    size_t base = size_t(row) * size_t(K) + size_t(block) * 256;
    uint off0 = lane * 4;
    uint off1 = 128 + off0;
    bfloat4 r0 = *(const device bfloat4*)(x + base + off0);
    bfloat4 r1 = *(const device bfloat4*)(x + base + off1);
    float v[8] = {
        float(r0.x), float(r0.y), float(r0.z), float(r0.w),
        float(r1.x), float(r1.y), float(r1.z), float(r1.w)
    };
    convrot256_simd(v);
    *(device bfloat4*)(out + base + off0) = bfloat4(bfloat(v[0]), bfloat(v[1]), bfloat(v[2]), bfloat(v[3]));
    *(device bfloat4*)(out + base + off1) = bfloat4(bfloat(v[4]), bfloat(v[5]), bfloat(v[6]), bfloat(v[7]));
"#;

const FUSED_SWIGLU_CONVROT_SRC: &str = r#"
    uint gid_x = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint block = gid_x >> 5;
    uint lane = gid_x & 31;
    uint K2 = uint(pair_shape[1]);
    uint K = K2 >> 1;
    size_t in_base = size_t(row) * size_t(K2) + size_t(block) * 256;
    size_t out_base = size_t(row) * size_t(K) + size_t(block) * 256;
    uint off0 = lane * 4;
    uint off1 = 128 + off0;
    bfloat4 g0 = *(const device bfloat4*)(pair + in_base + off0);
    bfloat4 l0 = *(const device bfloat4*)(pair + in_base + K + off0);
    bfloat4 g1 = *(const device bfloat4*)(pair + in_base + off1);
    bfloat4 l1 = *(const device bfloat4*)(pair + in_base + K + off1);

    float4 gf0 = min(float4(g0), float4(7.0f));
    float4 lf0 = clamp(float4(l0), float4(-7.0f), float4(7.0f));
    float4 a0 = float4(bfloat4(gf0 * (1.0f / (1.0f + metal::exp(-1.702f * gf0))) * (lf0 + 1.0f)));

    float4 gf1 = min(float4(g1), float4(7.0f));
    float4 lf1 = clamp(float4(l1), float4(-7.0f), float4(7.0f));
    float4 a1 = float4(bfloat4(gf1 * (1.0f / (1.0f + metal::exp(-1.702f * gf1))) * (lf1 + 1.0f)));

    float v[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
    convrot256_simd(v);
    *(device bfloat4*)(out + out_base + off0) = bfloat4(bfloat(v[0]), bfloat(v[1]), bfloat(v[2]), bfloat(v[3]));
    *(device bfloat4*)(out + out_base + off1) = bfloat4(bfloat(v[4]), bfloat(v[5]), bfloat(v[6]), bfloat(v[7]));
"#;

const FUSED_INTERLEAVED_SWIGLU_SRC: &str = r#"
    uint col4 = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint K = uint(pair_shape[1]) >> 1;
    uint col = col4 * 4;
    if (col >= K) return;
    size_t in_off = size_t(row) * size_t(K * 2) + size_t(col * 2);
    bfloat4 p0 = *(const device bfloat4*)(pair + in_off);
    bfloat4 p1 = *(const device bfloat4*)(pair + in_off + 4);
    float4 g = min(float4(p0.x, p0.z, p1.x, p1.z), float4(7.0f));
    float4 l = clamp(float4(p0.y, p0.w, p1.y, p1.w), float4(-7.0f), float4(7.0f));
    float4 a = g * (1.0f / (1.0f + metal::exp(-1.702f * g))) * (l + 1.0f);
    *(device bfloat4*)(out + size_t(row) * size_t(K) + col) = bfloat4(bfloat(a.x), bfloat(a.y), bfloat(a.z), bfloat(a.w));
"#;

const ROUTE_TOP_EIGHT: &str = r#"
    const uint lane = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint head = thread_position_in_grid.z;
    const size_t base = size_t(head) * logits_shape[1] + row;
    uint keys[8];
    float weights[8];
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < 8; ++i) {
        const uint expert = lane + 32 * i;
        const float x = logits[base * 256 + expert];
        const float y = 1.0f / (1.0f + metal::exp(metal::abs(x)));
        const float raw = x < 0 ? y : 1.0f - y;
        weights[i] = raw;
        // Order finite IEEE values monotonically, put NaNs last and leave zero for consumed entries.
        const uint word = as_type<uint>(raw + bias[head * 256 + expert]);
        const uint mag = word & 0x7fffffffu;
        keys[i] = mag > 0x7f800000u ? 1u
                : mag == 0 ? 0x80000000u
                : (word >> 31) ? ~word : word ^ 0x80000000u;
    }
    _Pragma("clang loop unroll_count(2)") for (uint rank = 0; rank < 8; ++rank) {
        uint best = keys[0];
        uint id = lane;
        float weight = weights[0];
        _Pragma("clang loop unroll(full)") for (uint i = 1; i < 8; ++i) {
            if (keys[i] > best) {
                best = keys[i];
                id = lane + 32 * i;
                weight = weights[i];
            }
        }
        const uint high = simd_max(best);
        const uint winner = simd_min(best == high ? id : 256u);
        if (id == winner) {
            ids[base * 8 + rank] = winner;
            scores[base * 8 + rank] = weight;
        }
        _Pragma("clang loop unroll(full)") for (uint i = 0; i < 8; ++i)
            if (lane + 32 * i == winner) keys[i] = 0;
    }
"#;

const MAGI2_RMS_SRC: &str = r#"
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31;
    const uint width = x_shape[1];
    const size_t base = size_t(row) * width + tid * 4;
    // The pinned MLX looped RMS kernel reads four consecutive values per
    // thread, then advances 1024 threads before reading the next four.
    threadgroup float partials[32];
    float sum = 0;
    _Pragma("clang loop unroll(full)") for (uint b = 0; b < MAGI_BLOCKS; ++b) {
        if (tid * 4 + b * 4096 < width) {
            const float4 values = float4(*(const device bfloat4*)(x + base + b * 4096));
            for (ushort j = 0; j < 4; ++j) sum += values[j] * values[j];
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) partials[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float norm = metal::precise::rsqrt(simd_sum(partials[lane]) / float(width) + 1e-6f);
#if MAGI_WEIGHTED
    _Pragma("clang loop unroll(full)") for (uint b = 0; b < MAGI_BLOCKS; ++b) {
        if (tid * 4 + b * 4096 >= width) continue;
        const size_t offset = base + b * 4096;
        const float4 values = float4(*(const device bfloat4*)(x + offset)) * norm;
        const float4 scale = *(const device float4*)(weight + tid * 4 + b * 4096);
        *(device bfloat4*)(out + offset) = bfloat4(values * scale);
    }
#else
    if (tid == 0) out[row] = norm;
#endif
"#;

fn rms_kernel(name: &str, inputs: &[&str], weighted: bool) -> MetalKernel {
    MetalKernel::new(
        name,
        inputs,
        &["out"],
        MAGI2_RMS_SRC,
        MetalKernelOptions {
            header: if weighted {
                "#define MAGI_WEIGHTED 1\n#define MAGI_BLOCKS 2\n"
            } else {
                "#define MAGI_WEIGHTED 0\n#define MAGI_BLOCKS 6\n"
            }
            .into(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )
    .expect("MAGI-2 RMS kernel")
}

thread_local! {
    static BRANCH_RMS: MetalKernel = rms_kernel("magi2_branch_rms", &["x", "weight"], true);
    static STREAM_RMS: MetalKernel = rms_kernel("magi2_stream_rms", &["x"], false);
}

pub(super) fn branch_rms(x: &Array, weight: &Array) -> Result<Array> {
    normalise(x, Some(weight))
}
pub(super) fn stream_gain(x: &Array) -> Result<Array> {
    normalise(x, None)
}
fn normalise(x: &Array, weight: Option<&Array>) -> Result<Array> {
    let [rows, width] = *x.shape() else {
        anyhow::bail!("expected a matrix for MAGI-2 RMS normalisation");
    };
    ensure!(rows > 0 && x.dtype() == Dtype::Bfloat16);
    let apply = |kernel: &MetalKernel, inputs: &[&Array], dtype| unsafe {
        kernel.apply(
            inputs,
            &[MetalKernelOutput {
                shape: vec![rows, if weight.is_some() { width } else { 1 }],
                dtype,
            }],
            (1024, rows, 1),
            (1024, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    };
    let mut result = if let Some(w) = weight {
        ensure!(width == 6144 && w.shape() == [width] && w.dtype() == Dtype::Float32);
        BRANCH_RMS.with(|k| apply(k, &[x, w], Dtype::Bfloat16))?
    } else {
        ensure!(width == 24576);
        STREAM_RMS.with(|k| apply(k, &[x], Dtype::Float32))?
    };
    Ok(result.remove(0))
}

const FUSED_MOE_RESTORE_MIX_SRC: &str = r#"
    uint col4 = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint D = uint(chunks_shape[1]);
    uint K = uint(restore_shape[1]);
    uint col = col4 * 4;
    const size_t first = size_t(t) * K;
    float4 acc = float4(0.0f);
    for (uint k = 0; k < K; ++k) {
        uint row = restore[first + k];
        bfloat4 v = *(const device bfloat4*)(chunks + size_t(row) * size_t(D) + col);
        // The MLX reference rounds the FP32 product before adding it.
        if constexpr (ROUND_PRODUCT) {
            volatile float4 term = float4(v) * probs[first + k];
            acc += term;
        } else {
            acc += float4(v) * probs[first + k];
        }
    }
    *(device bfloat4*)(out + size_t(t) * size_t(D) + col) = bfloat4(acc);
"#;

const QKV_NORM: &str = r#"
inline bfloat4 normalise_head(bfloat4 raw, const device float* weight, const device float* sine,
                              const device float* cosine, uint t, uint lane) {
    float4 v = float4(raw);
    // Preserve the FP32 roundings between MLX RMS normalisation, scaling and RoPE.
    float sum = 0;
    for (int i = 0; i < 4; i++) sum += v[i] * v[i];
    float ss = simd_sum(sum);
    float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
    float4 w = *(const device float4*)(weight + lane * 4);
    volatile float4 n = v * inv;
    v = n * w;

    uint partner = (lane < 12) ? (lane + 12) : ((lane < 24) ? (lane - 12) : lane);
    float4 pv = float4(
        simd_shuffle(v.x, partner),
        simd_shuffle(v.y, partner),
        simd_shuffle(v.z, partner),
        simd_shuffle(v.w, partner)
    );
    float4 res = v;
    if (lane < 12) {
        float4 s = *(const device float4*)(sine + size_t(t) * 48 + lane * 4);
        float4 c = *(const device float4*)(cosine + size_t(t) * 48 + lane * 4);
        volatile float4 a = v * c;
        volatile float4 b = pv * s;
        res = a - b;
    } else if (lane < 24) {
        uint rlane = lane - 12;
        float4 s = *(const device float4*)(sine + size_t(t) * 48 + rlane * 4);
        float4 c = *(const device float4*)(cosine + size_t(t) * 48 + rlane * 4);
        volatile float4 a = v * c;
        volatile float4 b = pv * s;
        res = a + b;
    }
    return bfloat4(res);
}
"#;

const FUSED_QKV_NORM_ROPE_SRC: &str = r#"
    uint gid_x = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint h = gid_x >> 5;
    uint lane = gid_x & 31;
    uint T = uint(values_shape[0]);
    uint stride = uint(values_shape[1]);
    bfloat4 raw = *(const device bfloat4*)(values + size_t(t) * size_t(stride) + size_t(COL_OFFSET) + size_t(h) * 128 + lane * 4);
    uint g = (int(t) < S0) ? 0u : ((int(t) < S1) ? 1u : 2u);
    *(device bfloat4*)(out + (size_t(h) * size_t(T) + size_t(t)) * 128 + lane * 4) =
        normalise_head(raw, weight + size_t(g) * 128, sine, cosine, t, lane);
"#;

const FUSED_ATTN_GATE_TRANSPOSE_SRC: &str = r#"
    uint col4 = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint H = uint(mixed_shape[1]);
    uint T = uint(mixed_shape[2]);
    uint D = uint(mixed_shape[3]);
    uint col = col4 * 4;
    uint h = col / D;
    uint d = col - h * D;
    bfloat4 m = *(const device bfloat4*)(mixed + (size_t(h) * size_t(T) + size_t(t)) * size_t(D) + d);
    float g = gate[size_t(t) * size_t(H) + h];
    *(device bfloat4*)(out + size_t(t) * size_t(H * D) + col) = bfloat4(float4(m) * g);
"#;

const FUSED_SINKHORN_SRC: &str = r#"
    uint t = thread_position_in_grid.x;
    uint T = uint(h_shape[0]);
    if (t >= T) return;
    const device float* row = h + size_t(t) * 24;
    device bfloat* pre_out = pre + size_t(t) * 4;
    device bfloat* post_out = post + size_t(t) * 4;
    device bfloat* mat_out = mat + size_t(t) * 16;
    for (int i = 0; i < 4; ++i) {
        if constexpr (REFERENCE) {
            const float p = 1.0f / (1.0f + metal::exp(metal::abs(row[i])));
            const float q = 1.0f / (1.0f + metal::exp(metal::abs(row[4 + i])));
            pre_out[i] = bfloat(row[i] < 0 ? p : 1.0f - p);
            post_out[i] = bfloat(2.0f * (row[4 + i] < 0 ? q : 1.0f - q));
        } else {
            pre_out[i] = bfloat(1.0f / (1.0f + metal::exp(-row[i])));
            post_out[i] = bfloat(2.0f / (1.0f + metal::exp(-row[4 + i])));
        }
    }
    float m[4][4];
    for (int r = 0; r < 4; ++r) {
        float mx = row[8 + r * 4];
        for (int c = 1; c < 4; ++c) mx = max(mx, row[8 + r * 4 + c]);
        float s = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const float x = row[8 + r * 4 + c] - mx;
            m[r][c] = REFERENCE ? metal::fast::exp(x) : metal::exp(x);
            s += m[r][c];
        }
        float inv = 1.0f / s;
        for (int c = 0; c < 4; ++c) {
            if constexpr (REFERENCE) {
                volatile float p = m[r][c] * inv;
                m[r][c] = p + 1e-12f;
            } else {
                m[r][c] = m[r][c] * inv + 1e-12f;
            }
        }
    }
    // Multiplying by a rounded reciprocal changes the final BF16 matrix.
    for (int it = 0; it < 20; ++it) {
        for (int c = 0; c < 4; ++c) {
            float sum = m[0][c] + m[1][c] + m[2][c] + m[3][c] + 1e-12f;
            for (int r = 0; r < 4; ++r) {
                if constexpr (REFERENCE) m[r][c] /= sum;
                else m[r][c] *= 1.0f / sum;
            }
        }
        for (int r = 0; r < 4; ++r) {
            float sum = m[r][0] + m[r][1] + m[r][2] + m[r][3] + 1e-12f;
            for (int c = 0; c < 4; ++c) {
                if constexpr (REFERENCE) m[r][c] /= sum;
                else m[r][c] *= 1.0f / sum;
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            mat_out[r * 4 + c] = bfloat(m[r][c]);
        }
    }
"#;

const FUSED_MERGE_STREAMS_SRC: &str = r#"
    uint col4 = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint D = uint(x_shape[2]);
    uint col = col4 * 4;
    size_t base = size_t(t) * 4 * size_t(D) + col;
    bfloat4 x0 = *(const device bfloat4*)(x + base);
    bfloat4 x1 = *(const device bfloat4*)(x + base + D);
    bfloat4 x2 = *(const device bfloat4*)(x + base + 2 * size_t(D));
    bfloat4 x3 = *(const device bfloat4*)(x + base + 3 * size_t(D));
    const size_t first = size_t(t) * 4;
    float4 acc = float4(x0) * float(pre[first + 0])
               + float4(x1) * float(pre[first + 1])
               + float4(x2) * float(pre[first + 2])
               + float4(x3) * float(pre[first + 3]);
    *(device bfloat4*)(out + size_t(t) * size_t(D) + col) = bfloat4(acc);
"#;

const FUSED_UPDATE_STREAMS_SRC: &str = r#"
    uint col4 = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint D = uint(x_shape[2]);
    uint col = col4 * 4;
    size_t base = size_t(t) * 4 * size_t(D) + col;
    float4 x0 = float4(*(const device bfloat4*)(x + base));
    float4 x1 = float4(*(const device bfloat4*)(x + base + D));
    float4 x2 = float4(*(const device bfloat4*)(x + base + 2 * size_t(D)));
    float4 x3 = float4(*(const device bfloat4*)(x + base + 3 * size_t(D)));
    float4 br = float4(*(const device bfloat4*)(branch + size_t(t) * size_t(D) + col));
    const device bfloat* m = mat + size_t(t) * 16;
    for (int o = 0; o < 4; ++o) {
        float4 acc = x0 * float(m[o * 4 + 0])
                   + x1 * float(m[o * 4 + 1])
                   + x2 * float(m[o * 4 + 2])
                   + x3 * float(m[o * 4 + 3])
                   + br * float(post[size_t(t) * 4 + o]);
        *(device bfloat4*)(out + base + size_t(o) * size_t(D)) = bfloat4(acc);
    }
"#;

const DEQUANT_SIGNED_INT4_SRC: &str = r#"
    uint w_col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint W_cols = uint(words_shape[1]);
    int w = int(words[size_t(row) * size_t(W_cols) + w_col]);
    float sc = float(bfloat(scales[row]));
    float4 lo = float4(
        float((w << 28) >> 28),
        float((w << 24) >> 28),
        float((w << 20) >> 28),
        float((w << 16) >> 28)
    ) * sc;
    float4 hi = float4(
        float((w << 12) >> 28),
        float((w <<  8) >> 28),
        float((w <<  4) >> 28),
        float( w        >> 28)
    ) * sc;
    size_t out_off = (size_t(row) * size_t(W_cols) + size_t(w_col)) * 8;
    *(device bfloat4*)(out + out_off)     = bfloat4(lo);
    *(device bfloat4*)(out + out_off + 4) = bfloat4(hi);
"#;

const FUSED_CONVROT_BLK256_I8_SRC: &str = r#"
    uint gid_x = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint block = gid_x >> 5;
    uint lane = gid_x & 31;
    uint K = uint(x_shape[1]);
    uint NB = K >> 8;
    size_t base = size_t(row) * size_t(K) + size_t(block) * 256;
    uint off0 = lane * 4;
    uint off1 = 128 + off0;

    bfloat4 r0 = *(const device bfloat4*)(x + base + off0);
    bfloat4 r1 = *(const device bfloat4*)(x + base + off1);
    float v[8] = {
        float(r0.x), float(r0.y), float(r0.z), float(r0.w),
        float(r1.x), float(r1.y), float(r1.z), float(r1.w)
    };
    convrot256_simd(v);

    float lmax = max(max(max(metal::abs(v[0]), metal::abs(v[1])), max(metal::abs(v[2]), metal::abs(v[3]))),
                     max(max(metal::abs(v[4]), metal::abs(v[5])), max(metal::abs(v[6]), metal::abs(v[7]))));
    float bmax = simd_max(lmax);
    float sc = max(bmax / 127.0f, 1e-12f);
    float inv_sc = 1.0f / sc;
    if (lane == 0) out_scale[size_t(row) * size_t(NB) + block] = sc;

    *(device char4*)(out_q + base + off0) = char4(
        int8_t(metal::rint(metal::clamp(v[0] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[1] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[2] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[3] * inv_sc, -127.0f, 127.0f)))
    );
    *(device char4*)(out_q + base + off1) = char4(
        int8_t(metal::rint(metal::clamp(v[4] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[5] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[6] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[7] * inv_sc, -127.0f, 127.0f)))
    );
"#;

const FUSED_SWIGLU_CONVROT_BLK256_I8_SRC: &str = r#"
    uint gid_x = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint block = gid_x >> 5;
    uint lane = gid_x & 31;
    uint K2 = uint(pair_shape[1]);
    uint K = K2 >> 1;
    uint NB = K >> 8;
    size_t in_base = size_t(row) * size_t(K2) + size_t(block) * 256;
    size_t out_base = size_t(row) * size_t(K) + size_t(block) * 256;
    uint off0 = lane * 4;
    uint off1 = 128 + off0;

    bfloat4 g0 = *(const device bfloat4*)(pair + in_base + off0);
    bfloat4 l0 = *(const device bfloat4*)(pair + in_base + K + off0);
    bfloat4 g1 = *(const device bfloat4*)(pair + in_base + off1);
    bfloat4 l1 = *(const device bfloat4*)(pair + in_base + K + off1);

    float4 gf0 = min(float4(g0), float4(7.0f));
    float4 lf0 = clamp(float4(l0), float4(-7.0f), float4(7.0f));
    float4 a0 = float4(bfloat4(gf0 * (1.0f / (1.0f + metal::exp(-1.702f * gf0))) * (lf0 + 1.0f)));

    float4 gf1 = min(float4(g1), float4(7.0f));
    float4 lf1 = clamp(float4(l1), float4(-7.0f), float4(7.0f));
    float4 a1 = float4(bfloat4(gf1 * (1.0f / (1.0f + metal::exp(-1.702f * gf1))) * (lf1 + 1.0f)));

    float v[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
    convrot256_simd(v);

    float lmax = max(max(max(metal::abs(v[0]), metal::abs(v[1])), max(metal::abs(v[2]), metal::abs(v[3]))),
                     max(max(metal::abs(v[4]), metal::abs(v[5])), max(metal::abs(v[6]), metal::abs(v[7]))));
    float bmax = simd_max(lmax);
    float sc = max(bmax / 127.0f, 1e-12f);
    float inv_sc = 1.0f / sc;
    if (lane == 0) out_scale[size_t(row) * size_t(NB) + block] = sc;

    *(device char4*)(out_q + out_base + off0) = char4(
        int8_t(metal::rint(metal::clamp(v[0] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[1] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[2] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[3] * inv_sc, -127.0f, 127.0f)))
    );
    *(device char4*)(out_q + out_base + off1) = char4(
        int8_t(metal::rint(metal::clamp(v[4] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[5] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[6] * inv_sc, -127.0f, 127.0f))),
        int8_t(metal::rint(metal::clamp(v[7] * inv_sc, -127.0f, 127.0f)))
    );
"#;

const FUSED_QKV_NORM_ROPE_I8_SRC: &str = r#"
    uint gid_x = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint h = gid_x >> 5;
    uint lane = gid_x & 31;
    uint T = uint(values_shape[0]);
    uint stride = uint(values_shape[1]);
    bfloat4 raw = *(const device bfloat4*)(values + size_t(t) * size_t(stride) + size_t(COL_OFFSET) + size_t(h) * 128 + lane * 4);
    float4 v = float4(raw);
    float ss = simd_sum(dot(v, v));
    float inv = metal::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
    uint g = (int(t) < S0) ? 0u : ((int(t) < S1) ? 1u : 2u);
    float4 w = *(const device float4*)(weight + size_t(g) * 128 + lane * 4);
    v = v * (inv * w);

    uint partner = (lane < 12) ? (lane + 12) : ((lane < 24) ? (lane - 12) : lane);
    float4 pv = float4(
        simd_shuffle(v.x, partner),
        simd_shuffle(v.y, partner),
        simd_shuffle(v.z, partner),
        simd_shuffle(v.w, partner)
    );
    float4 res = v;
    if (lane < 12) {
        float4 s = *(const device float4*)(sine + size_t(t) * 48 + lane * 4);
        float4 c = *(const device float4*)(cosine + size_t(t) * 48 + lane * 4);
        res = v * c - pv * s;
    } else if (lane < 24) {
        uint rlane = lane - 12;
        float4 s = *(const device float4*)(sine + size_t(t) * 48 + rlane * 4);
        float4 c = *(const device float4*)(cosine + size_t(t) * 48 + rlane * 4);
        res = v * c + pv * s;
    }
    float lmax = max(max(metal::abs(res.x), metal::abs(res.y)), max(metal::abs(res.z), metal::abs(res.w)));
    float rmax = simd_max(lmax);
    float sc = max(rmax / 127.0f, 1e-12f);
    float inv_sc = 1.0f / sc;
    if (lane == 0) out_scale[size_t(h) * size_t(T) + size_t(t)] = sc;
    float4 q = metal::rint(metal::clamp(res * inv_sc, float4(-127.0f), float4(127.0f)));
    *(device char4*)(out_q + (size_t(h) * size_t(T) + size_t(t)) * 128 + lane * 4) = char4(
        int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w)
    );
"#;

const FUSED_V_HEAD_F16_SRC: &str = r#"
    uint gid_x = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint h = gid_x >> 5;
    uint lane = gid_x & 31;
    uint T = uint(values_shape[0]);
    uint stride = uint(values_shape[1]);
    bfloat4 raw = *(const device bfloat4*)(values + size_t(t) * size_t(stride) + size_t(COL_OFFSET) + size_t(h) * 128 + lane * 4);
    *(device half4*)(out + (size_t(h) * size_t(T) + size_t(t)) * 128 + lane * 4) = half4(float4(raw));
"#;

const WEIGHT_PAIR: &str = r#"
inline bfloat4 signed_values(ushort raw, float scale) {
    const uchar4 bytes = as_type<uchar2>(raw).xxyy;
    const char4 top = as_type<char4>((bytes << uchar4(4, 0, 4, 0)) & uchar4(0xf0));
    return bfloat4(float4(half4(top) * 0.0625h) * scale);
}

template <bool Book, typename Weight>
inline bfloat4 convrot_values(const device Weight* w, uint offset, float scale) {
    if constexpr (Book)
        return bfloat4(float4(((const device char4*)w)[offset / 4]) * scale);
    else
        return signed_values(((const device ushort*)w)[offset / 4], scale);
}

template <bool Book, uint Width, uint Stride, typename Weight>
inline void weight_pair(const device Weight* w, uint row, uint col,
                        const thread float (&scales)[4], thread vec<bfloat, 8> (&right)[2]) {
    _Pragma("clang loop unroll(full)") for (ushort n = 0; n < 2; ++n) {
        _Pragma("clang loop unroll(full)") for (ushort r = 0; r < 2; ++r) {
            const uint pos = (row + n * Stride + r * 8) * Width + col;
            const bfloat4 value = convrot_values<Book>(w, pos, scales[2 * n + r]);
            _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 4; ++j)
                right[n][4 * r + j] = value[j];
        }
    }
}

template <bool Book, uint Stride>
inline void channel_scales(const device float* s, uint row, thread float (&scales)[4]) {
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < 4; ++i) {
        const float scale = s[row + (i >> 1) * Stride + (i & 1) * 8];
        // Codebook levels keep the FP32 channel scale until after multiplication.
        scales[i] = Book ? scale : float(bfloat(scale));
    }
}

template <uint Width, uint Stride, typename Weight>
inline ushort4 expert_words(const device Weight* w, uint row, uint col) {
    const device ushort* p = (const device ushort*)w + (row * Width + col) / 4;
    return ushort4(p[0], p[8 * Width / 4], p[Stride * Width / 4], p[(Stride + 8) * Width / 4]);
}

inline void expand_words(ushort4 words, const thread float (&scales)[4],
                         thread vec<bfloat, 8> (&right)[2]) {
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < 4; ++i) {
        const bfloat4 value = signed_values(words[i], scales[i]);
        _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 4; ++j)
            right[i / 2][4 * (i % 2) + j] = value[j];
    }
}

"#;

const MPP_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>
using namespace mpp::tensor_ops;

constant constexpr int FRAG = 16;

constexpr short2 frag_coord(ushort lane) {
    short row = (lane & 16) >> 2 | ((lane >> 1) & 3);
    short col = (lane & 1) * 4 + ((lane >> 3) & 1) * 8;
    return short2{col, row};
}

template <bool TRANSPOSE, typename A, typename B, typename C>
inline void mul_frag(thread vec<C, 8> &c0, thread vec<C, 8> &c1,
                     thread const vec<A, 8> &a,
                     thread const vec<B, 8> &b0, thread const vec<B, 8> &b1) {
    constexpr auto desc = matmul2d_descriptor(
        FRAG, 2 * FRAG, FRAG, false, TRANSPOSE, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<A, B, C>();
    auto right = op.template get_right_input_cooperative_tensor<A, B, C>();
    auto out = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(left)>,
        remove_addrspace_t<decltype(right)>, C>();
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 8; ++i) left[i] = a[i];
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 16; ++i) {
        short e = i & 7;
        right[i] = (i >> 3) ? b1[e] : b0[e];
        out[i] = (i >> 3) ? c1[e] : c0[e];
    }
    op.run(left, right, out);
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 16; ++i) {
        if (i >> 3) c1[i & 7] = out[i];
        else        c0[i & 7] = out[i];
    }
}

// Direct signed 4-bit nibble unpack (proved bit-identical to XOR 0x8888_8888 - 8 in engine/nibble.rs).
inline vec<int8_t, 8> unpack_w4_i8(uint16_t p0, uint16_t p1) {
    uint8_t lo0 = uint8_t(p0), hi0 = uint8_t(p0 >> 8);
    uint8_t lo1 = uint8_t(p1), hi1 = uint8_t(p1 >> 8);
    return vec<int8_t, 8>(
        int8_t(lo0 << 4) >> 4, int8_t(lo0) >> 4,
        int8_t(hi0 << 4) >> 4, int8_t(hi0) >> 4,
        int8_t(lo1 << 4) >> 4, int8_t(lo1) >> 4,
        int8_t(hi1 << 4) >> 4, int8_t(hi1) >> 4
    );
}

template <bool CHECK, typename T>
inline vec<T, 8> load_frag_128(const device T* src, int rows, short2 at) {
    vec<T, 8> out;
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
        int r = at.y + i * 8;
        if (!CHECK || r < rows) {
            vec<T, 4> v = *(const device vec<T, 4>*)(src + size_t(r) * 128 + at.x);
            out[i * 4 + 0] = v.x; out[i * 4 + 1] = v.y;
            out[i * 4 + 2] = v.z; out[i * 4 + 3] = v.w;
        } else {
            out[i * 4 + 0] = T(0); out[i * 4 + 1] = T(0);
            out[i * 4 + 2] = T(0); out[i * 4 + 3] = T(0);
        }
    }
    return out;
}
"#;

// Dense per-256-block W4A8 Metal 4 MPP GEMM with Verus-proved BAND=8 swizzle (engine/tiles.rs).
const MPP_W4A8_BLK_DENSE_SRC: &str = r#"
    const int M = a_shape[0];
    const int K = a_shape[1];
    const int NB = K >> 8;
    const int N = w_shape[0];
    const int K4 = K >> 2;
    const uint tid = thread_position_in_threadgroup.x;
    const ushort simd = ushort(tid >> 5);
    const ushort lane = ushort(tid & 31);
    const short2 at = frag_coord(lane);

    const uint g = threadgroup_position_in_grid.x;
    const uint col_tiles = uint((N + 127) >> 7);
    const uint row_tiles = uint((M + 127) >> 7);
    constexpr uint BAND = 8;
    const uint band_size = BAND * col_tiles;
    const uint band = g / band_size;
    const uint in_band = g % band_size;
    const uint band_rows = min(BAND, row_tiles - band * BAND);
    const int tg_col = int((in_band / band_rows) * 128);
    const int tg_row = int((band * BAND + (in_band % band_rows)) * 128);

    const int sg_row = tg_row + int(simd >> 2) * 64;
    const int sg_col = tg_col + int(simd & 3) * 32;

    const device uint16_t* w16 = (const device uint16_t*)w;
    const device int8_t* a_ptr[4][2];
    int r_safe[4][2];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        r_safe[m][0] = min(sg_row + m * 16 + at.y, M - 1);
        r_safe[m][1] = min(sg_row + m * 16 + at.y + 8, M - 1);
        a_ptr[m][0] = a + size_t(r_safe[m][0]) * size_t(K) + at.x;
        a_ptr[m][1] = a + size_t(r_safe[m][1]) * size_t(K) + at.x;
    }
    const device uint16_t* w_ptr[2][2];
    _Pragma("clang loop unroll(full)") for (short n = 0; n < 2; ++n) {
        w_ptr[n][0] = w16 + size_t(min(sg_col + n * 16 + at.y, N - 1)) * size_t(K4) + (at.x >> 2);
        w_ptr[n][1] = w16 + size_t(min(sg_col + n * 16 + at.y + 8, N - 1)) * size_t(K4) + (at.x >> 2);
    }

    vec<float, 8> acc_f[4][2];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        acc_f[m][0] = vec<float, 8>(0.0f);
        acc_f[m][1] = vec<float, 8>(0.0f);
    }

    for (int blk = 0; blk < NB; ++blk) {
        threadgroup_barrier(mem_flags::mem_none);
        vec<int, 8> acc[4][2];
        _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
            acc[m][0] = vec<int, 8>(0);
            acc[m][1] = vec<int, 8>(0);
        }
        const int depth = blk << 8;
        const int d4 = depth >> 2;
        _Pragma("clang loop unroll_count(4)")
        for (int dk = 0; dk < 256; dk += 16) {
            const int k = depth + dk;
            const int k4 = d4 + (dk >> 2);
            vec<int8_t, 8> left[4], right[2];
            _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
                char4 v0 = *(const device char4*)(a_ptr[m][0] + k);
                char4 v1 = *(const device char4*)(a_ptr[m][1] + k);
                left[m] = vec<int8_t, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
            }
            _Pragma("clang loop unroll(full)") for (short n = 0; n < 2; ++n) {
                right[n] = unpack_w4_i8(w_ptr[n][0][k4], w_ptr[n][1][k4]);
            }
            _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
                mul_frag<true, int8_t, int8_t, int>(acc[m][0], acc[m][1], left[m], right[0], right[1]);
            }
        }
        _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
            float s0 = a_scale[size_t(r_safe[m][0]) * size_t(NB) + blk];
            float s1 = a_scale[size_t(r_safe[m][1]) * size_t(NB) + blk];
            _Pragma("clang loop unroll(full)") for (short n = 0; n < 2; ++n) {
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                    acc_f[m][n][j]     += float(acc[m][n][j]) * s0;
                    acc_f[m][n][4 + j] += float(acc[m][n][4 + j]) * s1;
                }
            }
        }
    }

    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            int r = sg_row + m * 16 + at.y + i * 8;
            if (r < M) {
                _Pragma("clang loop unroll(full)") for (short n = 0; n < 2; ++n) {
                    int c = sg_col + n * 16 + at.x;
                    float4 ws4 = *(const device float4*)(w_scale + c);
                    *(device bfloat4*)(out + size_t(r) * size_t(N) + c) = bfloat4(
                        bfloat(acc_f[m][n][i * 4 + 0] * ws4.x),
                        bfloat(acc_f[m][n][i * 4 + 1] * ws4.y),
                        bfloat(acc_f[m][n][i * 4 + 2] * ws4.z),
                        bfloat(acc_f[m][n][i * 4 + 3] * ws4.w)
                    );
                }
            }
        }
    }
"#;

pub(crate) const CONVROT_TILE_ROWS: usize = 32;
const _: () = assert!(CONVROT_TILE_ROWS == 32);
pub(crate) const W4A8_TILE_ROWS: usize = 64;

// Grouped MoE per-256-block W4A8 Gate+Up + Fused Token Gather + Clamped SwiGLU
// (64T split, Verus-proved tile plan). Reads x_i8/x_scale directly via `tokens` (zero take_axis).
const MPP_W4A8_BLK_MOE_GU_SRC: &str = r#"
    const int K = a_shape[1];
    const int NB = K >> 8;
    const int N = w_shape[1];
    const int H = N >> 1;
    const int K4 = K >> 2;
    const uint tid = thread_position_in_threadgroup.x;
    const ushort simd = ushort(tid >> 5);
    const ushort lane = ushort(tid & 31);
    const short2 at = frag_coord(lane);

    const uint tile_id = threadgroup_position_in_grid.y;
    const uint expert = tiles[tile_id * 3 + 0];
    const int row_start = int(tiles[tile_id * 3 + 1]);
    const int row_end = int(tiles[tile_id * 3 + 2]);

    const int sg_row = row_start;
    const int sg_out_col = int(threadgroup_position_in_grid.x) * 32 + int(simd) * 16;

    const device uint16_t* w16 = ((const device uint16_t*)w) + size_t(expert) * size_t(N) * size_t(K4);
    const device float* ws = w_scale + size_t(expert) * size_t(N);

    const device int8_t* a_ptr[4][2];
    int tok_idx[4][2];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        tok_idx[m][0] = int(tokens[min(sg_row + m * 16 + at.y, row_end - 1)]);
        tok_idx[m][1] = int(tokens[min(sg_row + m * 16 + at.y + 8, row_end - 1)]);
        a_ptr[m][0] = a + size_t(tok_idx[m][0]) * size_t(K) + at.x;
        a_ptr[m][1] = a + size_t(tok_idx[m][1]) * size_t(K) + at.x;
    }
    const device uint16_t* wg0 = w16 + size_t(sg_out_col + at.y) * size_t(K4) + (at.x >> 2);
    const device uint16_t* wg1 = w16 + size_t(sg_out_col + at.y + 8) * size_t(K4) + (at.x >> 2);
    const device uint16_t* wu0 = w16 + size_t(H + sg_out_col + at.y) * size_t(K4) + (at.x >> 2);
    const device uint16_t* wu1 = w16 + size_t(H + sg_out_col + at.y + 8) * size_t(K4) + (at.x >> 2);

    vec<float, 8> acc_f[4][2];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        acc_f[m][0] = vec<float, 8>(0.0f);
        acc_f[m][1] = vec<float, 8>(0.0f);
    }

    for (int blk = 0; blk < NB; ++blk) {
        vec<int, 8> acc[4][2];
        _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
            acc[m][0] = vec<int, 8>(0);
            acc[m][1] = vec<int, 8>(0);
        }
        const int depth = blk << 8;
        const int d4 = depth >> 2;
        _Pragma("clang loop unroll_count(4)")
        for (int dk = 0; dk < 256; dk += 16) {
            const int k = depth + dk;
            const int k4 = d4 + (dk >> 2);
            vec<int8_t, 8> left[4];
            _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
                char4 v0 = *(const device char4*)(a_ptr[m][0] + k);
                char4 v1 = *(const device char4*)(a_ptr[m][1] + k);
                left[m] = vec<int8_t, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
            }
            vec<int8_t, 8> rg = unpack_w4_i8(wg0[k4], wg1[k4]);
            vec<int8_t, 8> ru = unpack_w4_i8(wu0[k4], wu1[k4]);
            _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
                mul_frag<true, int8_t, int8_t, int>(acc[m][0], acc[m][1], left[m], rg, ru);
            }
        }
        _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
            float s0 = a_scale[size_t(tok_idx[m][0]) * size_t(NB) + blk];
            float s1 = a_scale[size_t(tok_idx[m][1]) * size_t(NB) + blk];
            _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                acc_f[m][0][j]     += float(acc[m][0][j]) * s0;
                acc_f[m][0][4 + j] += float(acc[m][0][4 + j]) * s1;
                acc_f[m][1][j]     += float(acc[m][1][j]) * s0;
                acc_f[m][1][4 + j] += float(acc[m][1][4 + j]) * s1;
            }
        }
    }

    const int c = sg_out_col + at.x;
    float4 wsg = *(const device float4*)(ws + c);
    float4 wsu = *(const device float4*)(ws + H + c);
    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            int r = sg_row + m * 16 + at.y + i * 8;
            if (r < row_end) {
                float4 gv = float4(acc_f[m][0][i * 4 + 0], acc_f[m][0][i * 4 + 1], acc_f[m][0][i * 4 + 2], acc_f[m][0][i * 4 + 3]) * wsg;
                float4 uv = float4(acc_f[m][1][i * 4 + 0], acc_f[m][1][i * 4 + 1], acc_f[m][1][i * 4 + 2], acc_f[m][1][i * 4 + 3]) * wsu;
                float4 g = min(gv, float4(7.0f));
                float4 l = clamp(uv, float4(-7.0f), float4(7.0f));
                float4 act = g * (1.0f / (1.0f + metal::exp(-1.702f * g))) * (l + 1.0f);
                *(device bfloat4*)(out + size_t(r) * size_t(H) + c) = bfloat4(bfloat(act.x), bfloat(act.y), bfloat(act.z), bfloat(act.w));
            }
        }
    }
"#;

// Grouped MoE per-256-block W4A8 Down projection (64T split, Verus-proved tile plan).
const MPP_W4A8_BLK_MOE_DN_SRC: &str = r#"
    const int K = a_shape[1];
    const int NB = K >> 8;
    const int N = w_shape[1];
    const int K4 = K >> 2;
    const uint tid = thread_position_in_threadgroup.x;
    const ushort simd = ushort(tid >> 5);
    const ushort lane = ushort(tid & 31);
    const short2 at = frag_coord(lane);

    const uint tile_id = threadgroup_position_in_grid.y;
    const uint expert = tiles[tile_id * 3 + 0];
    const int row_start = int(tiles[tile_id * 3 + 1]);
    const int row_end = int(tiles[tile_id * 3 + 2]);

    const int sg_row = row_start;
    const int sg_col = int(threadgroup_position_in_grid.x) * 64 + int(simd) * 32;

    const device uint16_t* w16 = ((const device uint16_t*)w) + size_t(expert) * size_t(N) * size_t(K4);
    const device float* ws = w_scale + size_t(expert) * size_t(N);

    const device int8_t* a_ptr[4][2];
    int r_safe[4][2];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        r_safe[m][0] = min(sg_row + m * 16 + at.y, row_end - 1);
        r_safe[m][1] = min(sg_row + m * 16 + at.y + 8, row_end - 1);
        a_ptr[m][0] = a + size_t(r_safe[m][0]) * size_t(K) + at.x;
        a_ptr[m][1] = a + size_t(r_safe[m][1]) * size_t(K) + at.x;
    }
    const device uint16_t* w_ptr[2][2];
    _Pragma("clang loop unroll(full)") for (short n = 0; n < 2; ++n) {
        w_ptr[n][0] = w16 + size_t(sg_col + n * 16 + at.y) * size_t(K4) + (at.x >> 2);
        w_ptr[n][1] = w16 + size_t(sg_col + n * 16 + at.y + 8) * size_t(K4) + (at.x >> 2);
    }

    vec<float, 8> acc_f[4][2];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        acc_f[m][0] = vec<float, 8>(0.0f);
        acc_f[m][1] = vec<float, 8>(0.0f);
    }

    for (int blk = 0; blk < NB; ++blk) {
        vec<int, 8> acc[4][2];
        _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
            acc[m][0] = vec<int, 8>(0);
            acc[m][1] = vec<int, 8>(0);
        }
        const int depth = blk << 8;
        const int d4 = depth >> 2;
        _Pragma("clang loop unroll_count(4)")
        for (int dk = 0; dk < 256; dk += 16) {
            const int k = depth + dk;
            const int k4 = d4 + (dk >> 2);
            vec<int8_t, 8> left[4], right[2];
            _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
                char4 v0 = *(const device char4*)(a_ptr[m][0] + k);
                char4 v1 = *(const device char4*)(a_ptr[m][1] + k);
                left[m] = vec<int8_t, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
            }
            _Pragma("clang loop unroll(full)") for (short n = 0; n < 2; ++n) {
                right[n] = unpack_w4_i8(w_ptr[n][0][k4], w_ptr[n][1][k4]);
            }
            _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
                mul_frag<true, int8_t, int8_t, int>(acc[m][0], acc[m][1], left[m], right[0], right[1]);
            }
        }
        _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
            float s0 = a_scale[size_t(r_safe[m][0]) * size_t(NB) + blk];
            float s1 = a_scale[size_t(r_safe[m][1]) * size_t(NB) + blk];
            _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                acc_f[m][0][j]     += float(acc[m][0][j]) * s0;
                acc_f[m][0][4 + j] += float(acc[m][0][4 + j]) * s1;
                acc_f[m][1][j]     += float(acc[m][1][j]) * s0;
                acc_f[m][1][4 + j] += float(acc[m][1][4 + j]) * s1;
            }
        }
    }

    float4 ws0 = *(const device float4*)(ws + sg_col + at.x);
    float4 ws1 = *(const device float4*)(ws + sg_col + 16 + at.x);
    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            int r = sg_row + m * 16 + at.y + i * 8;
            if (r < row_end) {
                *(device bfloat4*)(out + size_t(r) * size_t(N) + sg_col + at.x) = bfloat4(
                    bfloat(acc_f[m][0][i * 4 + 0] * ws0.x),
                    bfloat(acc_f[m][0][i * 4 + 1] * ws0.y),
                    bfloat(acc_f[m][0][i * 4 + 2] * ws0.z),
                    bfloat(acc_f[m][0][i * 4 + 3] * ws0.w)
                );
                *(device bfloat4*)(out + size_t(r) * size_t(N) + sg_col + 16 + at.x) = bfloat4(
                    bfloat(acc_f[m][1][i * 4 + 0] * ws1.x),
                    bfloat(acc_f[m][1][i * 4 + 1] * ws1.y),
                    bfloat(acc_f[m][1][i * 4 + 2] * ws1.z),
                    bfloat(acc_f[m][1][i * 4 + 3] * ws1.w)
                );
            }
        }
    }
"#;

// Blood/mmh3-inspired GQA-8 Lockstep Metal 4 MPP INT8-QK + FP16-V Flash Attention
// with exact learnable attention sinks + fused per-head gate + token-major BF16 output.
const MPP_ATTN_I8QK_GQA8_GATED_SRC: &str = r#"
    const int H = q8_shape[0];
    const int T = q8_shape[1];
    const int KV_H = k8_shape[0];
    const int gqa = H / KV_H;
    const int blocks = (T + 15) >> 4;

    const uint g = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const ushort simd = ushort(tid >> 5);
    const ushort lane = ushort(tid & 31);
    const short2 at = frag_coord(lane);

    const int kv_head = int(g / uint(blocks));
    const int block = int(g % uint(blocks));
    const int head = kv_head * gqa + int(simd);
    const int first = block * 16;
    const int mine = T - first;

    const device int8_t* q_head = q8 + size_t(head) * size_t(T) * 128;
    const device int8_t* k_head = k8 + size_t(kv_head) * size_t(T) * 128;
    const device half* v_head = v + size_t(kv_head) * size_t(T) * 128;
    const device float* qs_head = qs + size_t(head) * size_t(T);
    const device float* ks_head = ks + size_t(kv_head) * size_t(T);

    vec<int8_t, 8> saved[8];
    float qsc[2] = {0.0f, 0.0f};
    constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    if (mine > 0) {
        _Pragma("clang loop unroll(full)") for (short p = 0; p < 8; ++p) {
            saved[p] = load_frag_128<true, int8_t>(q_head + size_t(first) * 128 + p * 16, mine, at);
        }
        if (at.y < mine) qsc[0] = qs_head[first + at.y] * scale_log2;
        if (at.y + 8 < mine) qsc[1] = qs_head[first + at.y + 8] * scale_log2;
    } else {
        _Pragma("clang loop unroll(full)") for (short p = 0; p < 8; ++p) saved[p] = vec<int8_t, 8>(0);
    }

    vec<float, 8> acc_o[8];
    _Pragma("clang loop unroll(full)") for (short p = 0; p < 8; ++p) acc_o[p] = vec<float, 8>(0.0f);
    // Exact attention sink initialisation: one virtual key with logit = sinks[head] and V = 0.
    float sink_log2 = float(sinks[head]) * 1.4426950408889634f;
    float ref_m[2] = {sink_log2, sink_log2};
    float tot[2] = {1.0f, 1.0f};

    const int full_end = T & ~63;
    for (int base = 0; base < full_end; base += 64) {
        threadgroup_barrier(mem_flags::mem_none);
        const device int8_t* kb = k_head + size_t(base) * 128;
        const device half* vb = v_head + size_t(base) * 128;
        const device float* ksb = ks_head + base;

        vec<int, 8> p0 = vec<int, 8>(0), p1 = vec<int, 8>(0);
        vec<int, 8> p2 = vec<int, 8>(0), p3 = vec<int, 8>(0);
        _Pragma("clang loop unroll(full)") for (short p = 0; p < 8; ++p) {
            vec<int8_t, 8> b0 = load_frag_128<false, int8_t>(kb + p * 16, 64, at);
            vec<int8_t, 8> b1 = load_frag_128<false, int8_t>(kb + 16 * 128 + p * 16, 48, at);
            mul_frag<true, int8_t, int8_t, int>(p0, p1, saved[p], b0, b1);
            vec<int8_t, 8> b2 = load_frag_128<false, int8_t>(kb + 32 * 128 + p * 16, 32, at);
            vec<int8_t, 8> b3 = load_frag_128<false, int8_t>(kb + 48 * 128 + p * 16, 16, at);
            mul_frag<true, int8_t, int8_t, int>(p2, p3, saved[p], b2, b3);
        }

        // The key-scale stride is the token count, including variable-length text.
        float4 ksc0, ksc1, ksc2, ksc3;
        _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
            ksc0[j] = ksb[at.x + j];
            ksc1[j] = ksb[16 + at.x + j];
            ksc2[j] = ksb[32 + at.x + j];
            ksc3[j] = ksb[48 + at.x + j];
        }

        vec<float, 8> s0, s1, s2, s3;
        float mx[2];
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            mx[i] = ref_m[i];
            float qs_i = qsc[i];
            _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                float x0 = float(p0[i * 4 + j]) * qs_i * ksc0[j];
                float x1 = float(p1[i * 4 + j]) * qs_i * ksc1[j];
                float x2 = float(p2[i * 4 + j]) * qs_i * ksc2[j];
                float x3 = float(p3[i * 4 + j]) * qs_i * ksc3[j];
                s0[i * 4 + j] = x0;
                s1[i * 4 + j] = x1;
                s2[i * 4 + j] = x2;
                s3[i * 4 + j] = x3;
                mx[i] = max(mx[i], max(max(x0, x1), max(x2, x3)));
            }
            mx[i] = max(mx[i], simd_shuffle_xor(mx[i], 1));
            mx[i] = max(mx[i], simd_shuffle_xor(mx[i], 8));
        }

        vec<half, 8> h0, h1, h2, h3;
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            float shift = mx[i];
            float corr = exp2(ref_m[i] - shift);
            float sum = 0.0f;
            _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                float e0 = exp2(s0[i * 4 + j] - shift);
                float e1 = exp2(s1[i * 4 + j] - shift);
                float e2 = exp2(s2[i * 4 + j] - shift);
                float e3 = exp2(s3[i * 4 + j] - shift);
                h0[i * 4 + j] = half(e0);
                h1[i * 4 + j] = half(e1);
                h2[i * 4 + j] = half(e2);
                h3[i * 4 + j] = half(e3);
                sum += (e0 + e1) + (e2 + e3);
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            tot[i] = tot[i] * corr + sum;
            ref_m[i] = mx[i];
            _Pragma("clang loop unroll(full)") for (short p = 0; p < 8; ++p)
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j)
                    acc_o[p][i * 4 + j] *= corr;
        }

        _Pragma("clang loop unroll(full)") for (short p = 0; p < 8; p += 2) {
            vec<half, 8> v00 = load_frag_128<false, half>(vb + p * 16, 64, at);
            vec<half, 8> v01 = load_frag_128<false, half>(vb + (p + 1) * 16, 64, at);
            mul_frag<false, half, half, float>(acc_o[p], acc_o[p + 1], h0, v00, v01);
            vec<half, 8> v10 = load_frag_128<false, half>(vb + 16 * 128 + p * 16, 48, at);
            vec<half, 8> v11 = load_frag_128<false, half>(vb + 16 * 128 + (p + 1) * 16, 48, at);
            mul_frag<false, half, half, float>(acc_o[p], acc_o[p + 1], h1, v10, v11);
            vec<half, 8> v20 = load_frag_128<false, half>(vb + 32 * 128 + p * 16, 32, at);
            vec<half, 8> v21 = load_frag_128<false, half>(vb + 32 * 128 + (p + 1) * 16, 32, at);
            mul_frag<false, half, half, float>(acc_o[p], acc_o[p + 1], h2, v20, v21);
            vec<half, 8> v30 = load_frag_128<false, half>(vb + 48 * 128 + p * 16, 16, at);
            vec<half, 8> v31 = load_frag_128<false, half>(vb + 48 * 128 + (p + 1) * 16, 16, at);
            mul_frag<false, half, half, float>(acc_o[p], acc_o[p + 1], h3, v30, v31);
        }
    }

    for (int rem_base = full_end; rem_base < T; rem_base += 32) {
        int len = min(32, T - rem_base);
        const device int8_t* kb = k_head + size_t(rem_base) * 128;
        const device half* vb = v_head + size_t(rem_base) * 128;
        const device float* ksb = ks_head + rem_base;

        vec<int, 8> p0 = vec<int, 8>(0), p1 = vec<int, 8>(0);
        _Pragma("clang loop unroll(full)") for (short p = 0; p < 8; ++p) {
            vec<int8_t, 8> b0 = load_frag_128<true, int8_t>(kb + p * 16, len, at);
            vec<int8_t, 8> b1 = load_frag_128<true, int8_t>(kb + 16 * 128 + p * 16, max(len - 16, 0), at);
            mul_frag<true, int8_t, int8_t, int>(p0, p1, saved[p], b0, b1);
        }

        vec<float, 8> s0, s1;
        float mx[2];
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            mx[i] = ref_m[i];
            float qs_i = qsc[i];
            _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                int k0 = at.x + j;
                int k1 = 16 + at.x + j;
                float x0 = k0 < len ? float(p0[i * 4 + j]) * qs_i * ksb[k0] : -INFINITY;
                float x1 = k1 < len ? float(p1[i * 4 + j]) * qs_i * ksb[k1] : -INFINITY;
                s0[i * 4 + j] = x0;
                s1[i * 4 + j] = x1;
                mx[i] = max(mx[i], max(x0, x1));
            }
            mx[i] = max(mx[i], simd_shuffle_xor(mx[i], 1));
            mx[i] = max(mx[i], simd_shuffle_xor(mx[i], 8));
        }

        vec<half, 8> h0, h1;
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            float shift = mx[i];
            float corr = exp2(ref_m[i] - shift);
            float sum = 0.0f;
            _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                float e0 = exp2(s0[i * 4 + j] - shift);
                float e1 = exp2(s1[i * 4 + j] - shift);
                h0[i * 4 + j] = half(e0);
                h1[i * 4 + j] = half(e1);
                sum += e0 + e1;
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            tot[i] = tot[i] * corr + sum;
            ref_m[i] = mx[i];
            _Pragma("clang loop unroll(full)") for (short p = 0; p < 8; ++p)
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j)
                    acc_o[p][i * 4 + j] *= corr;
        }

        _Pragma("clang loop unroll(full)") for (short p = 0; p < 8; p += 2) {
            vec<half, 8> v00 = load_frag_128<true, half>(vb + p * 16, len, at);
            vec<half, 8> v01 = load_frag_128<true, half>(vb + (p + 1) * 16, len, at);
            mul_frag<false, half, half, float>(acc_o[p], acc_o[p + 1], h0, v00, v01);
            vec<half, 8> v10 = load_frag_128<true, half>(vb + 16 * 128 + p * 16, max(len - 16, 0), at);
            vec<half, 8> v11 = load_frag_128<true, half>(vb + 16 * 128 + (p + 1) * 16, max(len - 16, 0), at);
            mul_frag<false, half, half, float>(acc_o[p], acc_o[p + 1], h1, v10, v11);
        }
    }

    const int Q = H * 128;
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
        int r = at.y + i * 8;
        if (r >= mine) continue;
        float sc = gate[size_t(first + r) * size_t(H) + size_t(head)] / tot[i];
        size_t row_base = size_t(first + r) * size_t(Q) + size_t(head) * 128;
        _Pragma("clang loop unroll(full)") for (short p = 0; p < 8; ++p) {
            size_t off = row_base + size_t(p * 16 + at.x);
            bfloat4 ov = bfloat4(
                bfloat(acc_o[p][i * 4 + 0] * sc),
                bfloat(acc_o[p][i * 4 + 1] * sc),
                bfloat(acc_o[p][i * 4 + 2] * sc),
                bfloat(acc_o[p][i * 4 + 3] * sc)
            );
            *(device bfloat4*)(out + off) = ov;
        }
    }
"#;

thread_local! {
    static K_CONVROT: MetalKernel = MetalKernel::new(
        "fast_convrot256",
        &["x"],
        &["out"],
        FAST_CONVROT_SRC,
        MetalKernelOptions {
            header: CONVROT_HELPER.to_string(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fast_convrot256 kernel");

    static K_SWIGLU_CONVROT: MetalKernel = MetalKernel::new(
        "fused_swiglu_convrot256",
        &["pair"],
        &["out"],
        FUSED_SWIGLU_CONVROT_SRC,
        MetalKernelOptions {
            header: CONVROT_HELPER.to_string(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_swiglu_convrot256 kernel");

    static K_INTERLEAVED_SWIGLU: MetalKernel = MetalKernel::new(
        "fused_interleaved_swiglu",
        &["pair"],
        &["out"],
        FUSED_INTERLEAVED_SWIGLU_SRC,
        MetalKernelOptions {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_interleaved_swiglu kernel");

    static K_ROUTE_TOP_EIGHT: MetalKernel = MetalKernel::new(
        "route_top_eight",
        &["logits", "bias"],
        &["ids", "scores"],
        ROUTE_TOP_EIGHT,
        MetalKernelOptions {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("top eight router kernel");

    static K_MOE_RESTORE_MIX: MetalKernel = MetalKernel::new(
        "fused_moe_restore_mix",
        &["chunks", "restore", "probs"],
        &["out"],
        FUSED_MOE_RESTORE_MIX_SRC,
        MetalKernelOptions {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_moe_restore_mix kernel");

    static K_QKV_NORM_ROPE: MetalKernel = MetalKernel::new(
        "fused_qkv_norm_rope",
        &["values", "weight", "sine", "cosine"],
        &["out"],
        FUSED_QKV_NORM_ROPE_SRC,
        MetalKernelOptions {
            header: QKV_NORM.to_owned(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_qkv_norm_rope kernel");

    static K_ATTN_GATE_TRANSPOSE: MetalKernel = MetalKernel::new(
        "fused_attn_gate_transpose",
        &["mixed", "gate"],
        &["out"],
        FUSED_ATTN_GATE_TRANSPOSE_SRC,
        MetalKernelOptions {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_attn_gate_transpose kernel");

    static K_SINKHORN: MetalKernel = MetalKernel::new(
        "fused_sinkhorn",
        &["h"],
        &["pre", "post", "mat"],
        FUSED_SINKHORN_SRC,
        MetalKernelOptions {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_sinkhorn kernel");

    static K_MERGE_STREAMS: MetalKernel = MetalKernel::new(
        "fused_merge_streams",
        &["x", "pre"],
        &["out"],
        FUSED_MERGE_STREAMS_SRC,
        MetalKernelOptions {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_merge_streams kernel");

    static K_UPDATE_STREAMS: MetalKernel = MetalKernel::new(
        "fused_update_streams",
        &["x", "mat", "branch", "post"],
        &["out"],
        FUSED_UPDATE_STREAMS_SRC,
        MetalKernelOptions {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_update_streams kernel");

    static K_DEQUANT_INT4: MetalKernel = MetalKernel::new(
        "dequant_signed_int4",
        &["words", "scales"],
        &["out"],
        DEQUANT_SIGNED_INT4_SRC,
        MetalKernelOptions {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("dequant_signed_int4 kernel");

    static K_CONVROT_BLK256_I8: MetalKernel = MetalKernel::new(
        "fused_convrot_blk256_i8",
        &["x"],
        &["out_q", "out_scale"],
        FUSED_CONVROT_BLK256_I8_SRC,
        MetalKernelOptions {
            header: CONVROT_HELPER.to_string(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_convrot_blk256_i8 kernel");

    static K_SWIGLU_CONVROT_BLK256_I8: MetalKernel = MetalKernel::new(
        "fused_swiglu_convrot_blk256_i8",
        &["pair"],
        &["out_q", "out_scale"],
        FUSED_SWIGLU_CONVROT_BLK256_I8_SRC,
        MetalKernelOptions {
            header: CONVROT_HELPER.to_string(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_swiglu_convrot_blk256_i8 kernel");

    static K_QKV_NORM_ROPE_I8: MetalKernel = MetalKernel::new(
        "fused_qkv_norm_rope_i8",
        &["values", "weight", "sine", "cosine"],
        &["out_q", "out_scale"],
        FUSED_QKV_NORM_ROPE_I8_SRC,
        MetalKernelOptions {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_qkv_norm_rope_i8 kernel");

    static K_V_HEAD_F16: MetalKernel = MetalKernel::new(
        "fused_v_head_f16",
        &["values"],
        &["out"],
        FUSED_V_HEAD_F16_SRC,
        MetalKernelOptions {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("fused_v_head_f16 kernel");

    static K_MPP_W4A8_BLK_DENSE: MetalKernel = MetalKernel::new(
        "mpp_w4a8_blk_dense",
        &["a", "a_scale", "w", "w_scale"],
        &["out"],
        MPP_W4A8_BLK_DENSE_SRC,
        MetalKernelOptions {
            header: MPP_HEADER.to_string(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("mpp_w4a8_blk_dense kernel");

    static K_MPP_W4A8_BLK_MOE_GU: MetalKernel = MetalKernel::new(
        "mpp_w4a8_blk_moe_gu",
        &["a", "a_scale", "w", "w_scale", "tiles", "tokens"],
        &["out"],
        MPP_W4A8_BLK_MOE_GU_SRC,
        MetalKernelOptions {
            header: MPP_HEADER.to_string(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("mpp_w4a8_blk_moe_gu kernel");

    static K_MPP_W4A8_BLK_MOE_DN: MetalKernel = MetalKernel::new(
        "mpp_w4a8_blk_moe_dn",
        &["a", "a_scale", "w", "w_scale", "tiles"],
        &["out"],
        MPP_W4A8_BLK_MOE_DN_SRC,
        MetalKernelOptions {
            header: MPP_HEADER.to_string(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("mpp_w4a8_blk_moe_dn kernel");

    static K_MPP_ATTN_I8QK_GQA8: MetalKernel = MetalKernel::new(
        "mpp_attn_i8qk_gqa8_gated",
        &["q8", "k8", "v", "qs", "ks", "sinks", "gate"],
        &["out"],
        MPP_ATTN_I8QK_GQA8_GATED_SRC,
        MetalKernelOptions {
            header: MPP_HEADER.to_string(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    ).expect("mpp_attn_i8qk_gqa8_gated kernel");
}

fn simd_tg_x(blocks: i32) -> i32 {
    if blocks % 8 == 0 {
        256
    } else if blocks % 4 == 0 {
        128
    } else if blocks % 2 == 0 {
        64
    } else {
        32
    }
}

pub fn fast_convrot(x: &Array) -> Result<Array> {
    let orig = x.shape().to_vec();
    let k = *orig.last().unwrap();
    ensure!(k % 256 == 0, "ConvRot needs groups of 256");
    let flat = x.reshape(&[-1, k])?;
    let m = flat.shape()[0];
    let blocks = k / 256;
    let out = K_CONVROT.with(|kernel| unsafe {
        kernel.apply(
            &[&flat],
            &[MetalKernelOutput {
                shape: vec![m, k],
                dtype: Dtype::Bfloat16,
            }],
            (32 * blocks, m, 1),
            (simd_tg_x(blocks), 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out[0].reshape(&orig)?)
}

pub fn fused_swiglu_convrot(pair: &Array) -> Result<Array> {
    let mut orig = pair.shape().to_vec();
    let k2 = *orig.last().unwrap();
    let k = k2 / 2;
    ensure!(
        k2 % 512 == 0,
        "fused_swiglu_convrot needs 2*K multiple of 512"
    );
    *orig.last_mut().unwrap() = k;
    let flat = pair.reshape(&[-1, k2])?;
    let m = flat.shape()[0];
    let blocks = k / 256;
    let out = K_SWIGLU_CONVROT.with(|kernel| unsafe {
        kernel.apply(
            &[&flat],
            &[MetalKernelOutput {
                shape: vec![m, k],
                dtype: Dtype::Bfloat16,
            }],
            (32 * blocks, m, 1),
            (simd_tg_x(blocks), 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out[0].reshape(&orig)?)
}

pub fn fused_interleaved_swiglu(pair: &Array) -> Result<Array> {
    ensure!(
        pair.dtype() == Dtype::Bfloat16 && pair.ndim() == 2 && pair.shape().iter().all(|&x| x > 0),
        "expected a non-empty BF16 SwiGLU matrix"
    );
    let mut orig = pair.shape().to_vec();
    let k2 = *orig.last().unwrap();
    let k = k2 / 2;
    ensure!(
        k2 % 8 == 0,
        "fused_interleaved_swiglu needs 2*K multiple of 8"
    );
    *orig.last_mut().unwrap() = k;
    let flat = pair.reshape(&[-1, k2])?;
    let m = flat.shape()[0];
    let cols4 = k / 4;
    let tg_x = 256.min(cols4);
    let out = K_INTERLEAVED_SWIGLU.with(|kernel| unsafe {
        kernel.apply(
            &[&flat],
            &[MetalKernelOutput {
                shape: vec![m, k],
                dtype: Dtype::Bfloat16,
            }],
            (cols4, m, 1),
            (tg_x, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out[0].reshape(&orig)?)
}

pub(super) fn route_top_eight(logits: &Array, bias: &Array) -> Result<(Array, Array)> {
    let &[heads, rows, 256] = logits.shape() else {
        anyhow::bail!("expected 256 experts per router head");
    };
    ensure!(rows > 0 && heads > 0 && logits.dtype() == Dtype::Float32);
    ensure!(bias.shape() == [heads, 1, 256] && bias.dtype() == Dtype::Float32);
    let shape = vec![heads, rows, 8];
    let out = K_ROUTE_TOP_EIGHT.with(|kernel| unsafe {
        kernel.apply(
            &[logits, bias],
            &[
                MetalKernelOutput {
                    shape: shape.clone(),
                    dtype: Dtype::Uint32,
                },
                MetalKernelOutput {
                    shape,
                    dtype: Dtype::Float32,
                },
            ],
            (32, rows, heads),
            (32, 4.min(rows), 1),
            Default::default(),
        )
    })?;
    let mut values = out.into_iter();
    Ok((values.next().unwrap(), values.next().unwrap()))
}

const RESTORE_SIXTEEN: &str = r#"
    uint col = thread_position_in_grid.x * 4;
    uint row = thread_position_in_grid.y;
    const device bfloat* base[16] = {b0, b1, b2,  b3,  b4,  b5,  b6,  b7,
                                     b8, b9, b10, b11, b12, b13, b14, b15};
    float4 acc = float4(0.0f);
    _Pragma("clang loop unroll_count(2)")
    for (uint k = 0; k < 8; ++k) {
        const uint pos = row * 8 + k;
        const uint index = restore[pos];
        uint bank = index >= starts[8] ? 8 : 0;
        bank += index >= starts[bank + 4] ? 4 : 0;
        bank += index >= starts[bank + 2] ? 2 : 0;
        bank += index >= starts[bank + 1] ? 1 : 0;
        const size_t offset = size_t(index - starts[bank]) * 512 + col;
        bfloat4 v = *(const device bfloat4*)(base[bank] + offset);
        volatile float4 term = float4(v) * probs[pos];
        acc += term;
    }
    *(device bfloat4*)(out + size_t(row) * 512 + col) = bfloat4(acc);
"#;
thread_local! {
    static MIX_SIXTEEN: MetalKernel = MetalKernel::new("magi2_mix_16_banks",
        &["b0","b1","b2","b3","b4","b5","b6","b7","b8","b9","b10","b11","b12","b13","b14","b15","starts","restore","probs"],&["out"],RESTORE_SIXTEEN,
        MetalKernelOptions{header:String::new(),ensure_row_contiguous:true,atomic_outputs:false}).expect("MAGI-2 mixture");
}
pub(super) fn mix_sixteen(parts: &[Array], restore: &Array, probs: &Array) -> Result<Array> {
    let [t, 8] = *restore.shape() else {
        anyhow::bail!("expected eight expert indices per token")
    };
    ensure!(parts.len() == 16 && t > 0 && probs.shape() == restore.shape());
    ensure!(restore.dtype() == Dtype::Uint32 && probs.dtype() == Dtype::Float32);
    let mut starts = [0u32; 16];
    let mut end = 0;
    for (offset, part) in starts.iter_mut().zip(parts) {
        let [rows, 512] = *part.shape() else {
            anyhow::bail!("expected 512 expert outputs")
        };
        ensure!(rows > 0 && part.dtype() == Dtype::Bfloat16);
        *offset = end;
        end = end
            .checked_add(rows as u32)
            .context("expert row overflow")?;
    }
    ensure!(end as usize == restore.size());
    let starts = Array::from_slice(&starts, &[16]);
    let mut inputs: Vec<_> = parts.iter().collect();
    inputs.extend([&starts, restore, probs]);
    let mut out = MIX_SIXTEEN.with(|kernel| unsafe {
        kernel.apply(
            &inputs,
            &[MetalKernelOutput {
                shape: vec![t, 512],
                dtype: Dtype::Bfloat16,
            }],
            (128, t, 1),
            (128, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out.remove(0))
}

pub fn fused_moe_restore_mix(
    chunks: &Array,
    restore: &Array,
    probs: &Array,
    round_product: bool,
) -> Result<Array> {
    let t = restore.shape()[0];
    let d = chunks.shape()[1];
    ensure!(d % 4 == 0, "moe dim must be multiple of 4");
    let cols4 = d / 4;
    let tg_x = cols4.min(256);
    let out = K_MOE_RESTORE_MIX.with(|kernel| unsafe {
        kernel.apply(
            &[chunks, restore, probs],
            &[MetalKernelOutput {
                shape: vec![t, d],
                dtype: Dtype::Bfloat16,
            }],
            (cols4, t, 1),
            (tg_x, 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![("ROUND_PRODUCT".into(), TemplateArg::Bool(round_product))],
                ..Default::default()
            },
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

#[allow(clippy::too_many_arguments)]
pub fn fused_qkv_norm_rope(
    values: &Array,
    weight: &Array,
    sine: &Array,
    cosine: &Array,
    col_offset: i32,
    heads: i32,
    s0: i32,
    s1: i32,
) -> Result<Array> {
    let t = values.shape()[0];
    let sine2d = sine.reshape(&[t, 48])?;
    let cos2d = cosine.reshape(&[t, 48])?;
    let out = K_QKV_NORM_ROPE.with(|kernel| unsafe {
        kernel.apply(
            &[values, weight, &sine2d, &cos2d],
            &[MetalKernelOutput {
                shape: vec![1, heads, t, 128],
                dtype: Dtype::Bfloat16,
            }],
            (32 * heads, t, 1),
            (simd_tg_x(heads), 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![
                    ("COL_OFFSET".to_string(), TemplateArg::Int(col_offset)),
                    ("S0".to_string(), TemplateArg::Int(s0)),
                    ("S1".to_string(), TemplateArg::Int(s1)),
                ],
                ..Default::default()
            },
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

pub fn fused_attn_gate_transpose(mixed: &Array, gate: &Array) -> Result<Array> {
    let h = mixed.shape()[1];
    let t = mixed.shape()[2];
    let d = mixed.shape()[3];
    let q = h * d;
    ensure!(q % 4 == 0);
    let cols4 = q / 4;
    let tg_x = 256.min(cols4);
    let out = K_ATTN_GATE_TRANSPOSE.with(|kernel| unsafe {
        kernel.apply(
            &[mixed, gate],
            &[MetalKernelOutput {
                shape: vec![t, q],
                dtype: Dtype::Bfloat16,
            }],
            (cols4, t, 1),
            (tg_x, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

pub fn fused_sinkhorn(h: &Array, reference: bool) -> Result<(Array, Array, Array)> {
    let &[t, 24] = h.shape() else {
        anyhow::bail!("expected 24 stream coefficients per token");
    };
    ensure!(t > 0 && h.dtype() == Dtype::Float32);
    let outs = K_SINKHORN.with(|kernel| unsafe {
        kernel.apply(
            &[h],
            &[
                MetalKernelOutput {
                    shape: vec![t, 4],
                    dtype: Dtype::Bfloat16,
                },
                MetalKernelOutput {
                    shape: vec![t, 4],
                    dtype: Dtype::Bfloat16,
                },
                MetalKernelOutput {
                    shape: vec![t, 4, 4],
                    dtype: Dtype::Bfloat16,
                },
            ],
            (t, 1, 1),
            (256.min(t), 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![("REFERENCE".into(), TemplateArg::Bool(reference))],
                ..Default::default()
            },
        )
    })?;
    let mut it = outs.into_iter();
    Ok((it.next().unwrap(), it.next().unwrap(), it.next().unwrap()))
}

pub fn fused_merge_streams(x: &Array, pre: &Array) -> Result<Array> {
    let t = x.shape()[0];
    let d = x.shape()[2];
    ensure!(d % 4 == 0);
    let cols4 = d / 4;
    let tg_x = 256.min(cols4);
    let out = K_MERGE_STREAMS.with(|kernel| unsafe {
        kernel.apply(
            &[x, pre],
            &[MetalKernelOutput {
                shape: vec![t, d],
                dtype: Dtype::Bfloat16,
            }],
            (cols4, t, 1),
            (tg_x, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

pub fn fused_update_streams(x: &Array, mat: &Array, branch: &Array, post: &Array) -> Result<Array> {
    let t = x.shape()[0];
    let d = x.shape()[2];
    ensure!(d % 4 == 0);
    let cols4 = d / 4;
    let tg_x = 256.min(cols4);
    let out = K_UPDATE_STREAMS.with(|kernel| unsafe {
        kernel.apply(
            &[x, mat, branch, post],
            &[MetalKernelOutput {
                shape: vec![t, 4, d],
                dtype: Dtype::Bfloat16,
            }],
            (cols4, t, 1),
            (tg_x, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

pub fn dequant_signed_int4(words: &Array, scales: &Array) -> Result<Array> {
    let orig = words.shape().to_vec();
    let w_cols = *orig.last().unwrap();
    let k = w_cols * 8;
    let total_rows: i32 = orig[..orig.len() - 1].iter().product();
    let flat_w = words.reshape(&[total_rows, w_cols])?;
    let flat_s = scales.reshape(&[total_rows])?;
    let mut out_shape = orig;
    *out_shape.last_mut().unwrap() = k;
    let tg_x = if w_cols % 256 == 0 {
        256
    } else if w_cols % 128 == 0 {
        128
    } else if w_cols % 64 == 0 {
        64
    } else {
        32.min(w_cols)
    };
    let out = K_DEQUANT_INT4.with(|kernel| unsafe {
        kernel.apply(
            &[&flat_w, &flat_s],
            &[MetalKernelOutput {
                shape: vec![total_rows, k],
                dtype: Dtype::Bfloat16,
            }],
            (w_cols, total_rows, 1),
            (tg_x, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out[0].reshape(&out_shape)?)
}

pub fn fused_convrot_blk256_i8(x: &Array) -> Result<(Array, Array)> {
    let orig = x.shape().to_vec();
    let k = *orig.last().unwrap();
    ensure!(k % 256 == 0, "ConvRot block INT8 needs groups of 256");
    let flat = x.reshape(&[-1, k])?;
    let m = flat.shape()[0];
    fused_convrot_blk256_i8_active(&flat, m)
}

/// Like `fused_convrot_blk256_i8`, but allocates output with `x.shape()[0]` rows (for bucketed
/// MTLBuffer reuse) while only dispatching GPU threads over the first `active_rows` rows.
pub fn fused_convrot_blk256_i8_active(flat: &Array, active_rows: i32) -> Result<(Array, Array)> {
    let m_buf = flat.shape()[0];
    let k = flat.shape()[1];
    ensure!(
        k % 256 == 0 && active_rows > 0 && active_rows <= m_buf,
        "ConvRot block INT8 active rows out of range"
    );
    let blocks = k / 256;
    let outs = K_CONVROT_BLK256_I8.with(|kernel| unsafe {
        kernel.apply(
            &[flat],
            &[
                MetalKernelOutput {
                    shape: vec![m_buf, k],
                    dtype: Dtype::Int8,
                },
                MetalKernelOutput {
                    shape: vec![m_buf, blocks],
                    dtype: Dtype::Float32,
                },
            ],
            (blocks * 32, active_rows, 1),
            (simd_tg_x(blocks), 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    let mut it = outs.into_iter();
    Ok((it.next().unwrap(), it.next().unwrap()))
}

pub fn fused_swiglu_convrot_blk256_i8(pair: &Array) -> Result<(Array, Array)> {
    let orig = pair.shape().to_vec();
    let k2 = *orig.last().unwrap();
    let k = k2 / 2;
    ensure!(
        k2 % 512 == 0,
        "fused_swiglu_convrot_blk256_i8 needs 2*K multiple of 512"
    );
    let flat = pair.reshape(&[-1, k2])?;
    let m = flat.shape()[0];
    let blocks = k / 256;
    let outs = K_SWIGLU_CONVROT_BLK256_I8.with(|kernel| unsafe {
        kernel.apply(
            &[&flat],
            &[
                MetalKernelOutput {
                    shape: vec![m, k],
                    dtype: Dtype::Int8,
                },
                MetalKernelOutput {
                    shape: vec![m, blocks],
                    dtype: Dtype::Float32,
                },
            ],
            (blocks * 32, m, 1),
            (simd_tg_x(blocks), 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    let mut it = outs.into_iter();
    Ok((it.next().unwrap(), it.next().unwrap()))
}

pub fn mpp_w4a8_blk_dense(
    a_i8: &Array,
    a_scale: &Array,
    w_u32: &Array,
    w_scale: &Array,
) -> Result<Array> {
    let m = a_i8.shape()[0];
    let k = a_i8.shape()[1];
    let n = w_u32.shape()[0];
    ensure!(k % 256 == 0 && n % 128 == 0);
    let total_tgs = ((n + 127) / 128) * ((m + 127) / 128);
    let out = K_MPP_W4A8_BLK_DENSE.with(|kernel| unsafe {
        kernel.apply(
            &[a_i8, a_scale, w_u32, w_scale],
            &[MetalKernelOutput {
                shape: vec![m, n],
                dtype: Dtype::Bfloat16,
            }],
            (total_tgs * 256, 1, 1),
            (256, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

#[allow(clippy::too_many_arguments)]
pub fn mpp_w4a8_blk_moe_gate_up_swiglu(
    a_i8: &Array,
    a_scale: &Array,
    w_u32: &Array,
    w_scale: &Array,
    tiles: &Array,
    tokens: &Array,
    out_rows: i32,
) -> Result<Array> {
    let n = w_u32.shape()[1];
    let h = n / 2;
    let n_tiles = tiles.shape()[0];
    ensure!(
        h % 32 == 0 && a_i8.shape()[1] % 256 == 0 && out_rows >= tokens.shape()[0],
        "invalid mpp_w4a8_blk_moe_gate_up_swiglu dimensions"
    );
    let out = K_MPP_W4A8_BLK_MOE_GU.with(|kernel| unsafe {
        kernel.apply(
            &[a_i8, a_scale, w_u32, w_scale, tiles, tokens],
            &[MetalKernelOutput {
                shape: vec![out_rows, h],
                dtype: Dtype::Bfloat16,
            }],
            ((h / 32) * 64, n_tiles, 1),
            (64, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

pub fn mpp_w4a8_blk_moe_down(
    a_i8: &Array,
    a_scale: &Array,
    w_u32: &Array,
    w_scale: &Array,
    tiles: &Array,
) -> Result<Array> {
    let m = a_i8.shape()[0];
    let n = w_u32.shape()[1];
    let n_tiles = tiles.shape()[0];
    ensure!(n % 64 == 0 && a_i8.shape()[1] % 256 == 0);
    let out = K_MPP_W4A8_BLK_MOE_DN.with(|kernel| unsafe {
        kernel.apply(
            &[a_i8, a_scale, w_u32, w_scale, tiles],
            &[MetalKernelOutput {
                shape: vec![m, n],
                dtype: Dtype::Bfloat16,
            }],
            ((n / 64) * 64, n_tiles, 1),
            (64, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

#[allow(clippy::too_many_arguments)]
pub fn fused_qkv_norm_rope_i8(
    values: &Array,
    weight: &Array,
    sine: &Array,
    cosine: &Array,
    col_offset: i32,
    heads: i32,
    s0: i32,
    s1: i32,
) -> Result<(Array, Array)> {
    let t = values.shape()[0];
    let opts = MetalKernelApplyOptions {
        template_args: vec![
            ("COL_OFFSET".to_string(), TemplateArg::Int(col_offset)),
            ("S0".to_string(), TemplateArg::Int(s0)),
            ("S1".to_string(), TemplateArg::Int(s1)),
        ],
        ..Default::default()
    };
    let outs = K_QKV_NORM_ROPE_I8.with(|kernel| unsafe {
        kernel.apply(
            &[values, weight, sine, cosine],
            &[
                MetalKernelOutput {
                    shape: vec![heads, t, 128],
                    dtype: Dtype::Int8,
                },
                MetalKernelOutput {
                    shape: vec![heads, t],
                    dtype: Dtype::Float32,
                },
            ],
            (heads * 32, t, 1),
            (simd_tg_x(heads), 1, 1),
            opts,
        )
    })?;
    let mut it = outs.into_iter();
    Ok((it.next().unwrap(), it.next().unwrap()))
}

pub fn fused_v_head_f16(values: &Array, col_offset: i32, heads: i32) -> Result<Array> {
    let t = values.shape()[0];
    let opts = MetalKernelApplyOptions {
        template_args: vec![("COL_OFFSET".to_string(), TemplateArg::Int(col_offset))],
        ..Default::default()
    };
    let out = K_V_HEAD_F16.with(|kernel| unsafe {
        kernel.apply(
            &[values],
            &[MetalKernelOutput {
                shape: vec![heads, t, 128],
                dtype: Dtype::Float16,
            }],
            (heads * 32, t, 1),
            (simd_tg_x(heads), 1, 1),
            opts,
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

pub fn mpp_attn_i8qk_gqa8_gated(
    q8: &Array,
    k8: &Array,
    v_f16: &Array,
    qs: &Array,
    ks: &Array,
    sinks: &Array,
    gate: &Array,
) -> Result<Array> {
    let h = q8.shape()[0];
    let t = q8.shape()[1];
    let kv_h = k8.shape()[0];
    ensure!(h == kv_h * 8 && q8.shape()[2] == 128);
    let blocks = (t + 15) / 16;
    let total_tgs = blocks * kv_h;
    let out = K_MPP_ATTN_I8QK_GQA8.with(|kernel| unsafe {
        kernel.apply(
            &[q8, k8, v_f16, qs, ks, sinks, gate],
            &[MetalKernelOutput {
                shape: vec![t, h * 128],
                dtype: Dtype::Bfloat16,
            }],
            (total_tgs * 256, 1, 1),
            (256, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::engine::int4::{DenseInt4, Int4, Packed};
    pub(super) fn matrices(
        groups: i32,
        rows: i32,
        width: i32,
        salt: u32,
    ) -> Result<(DenseInt4, Vec<Int4>)> {
        let elements = rows * width / 8;
        let words = (0..(elements * groups) as u32)
            .map(|i| {
                i.wrapping_add(salt)
                    .wrapping_mul(0x354b_8fad)
                    .rotate_left(i % 32)
            })
            .collect::<Vec<_>>();
        let scales = (0..rows * groups)
            .map(|i| (i % 157 + 1) as f32 / 5203.)
            .collect::<Vec<_>>();
        let packed = DenseInt4 {
            codes: Array::from_slice(&words, &[rows * groups, width / 8]),
            scales: Array::from_slice(&scales, &[rows * groups]),
        };
        let reference = words
            .chunks_exact(elements as usize)
            .zip(scales.chunks_exact(rows as usize))
            .map(|(w, s)| {
                Packed::Signed {
                    words: crate::shard::PackedRows::full(
                        w.iter().map(|v| v ^ 0x8888_8888).collect(),
                    ),
                    scales: s.to_vec(),
                    shape: vec![rows, width / 2],
                }
                .upload()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((packed, reference))
    }

    pub(super) fn fixture(shape: &[i32], seed: u64) -> Array {
        let mut state = seed;
        let values: Vec<f32> = (0..shape.iter().product::<i32>())
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as i32 as f32 / i32::MAX as f32
            })
            .collect();
        Array::from_slice(&values, shape)
    }

    pub(super) fn exact(actual: &Array, expected: &Array) -> Result<()> {
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), expected.dtype());
        let mismatch = match actual.dtype() {
            Dtype::Bfloat16 => actual.view::<u16>()?.ne(&expected.view::<u16>()?)?,
            Dtype::Float32 => actual.view::<u32>()?.ne(&expected.view::<u32>()?)?,
            other => panic!("unexpected output dtype {other:?}"),
        };
        assert_eq!(
            mismatch.as_type::<i32>()?.sum(false)?.item_exact::<i32>(),
            0
        );
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn expert_table_keeps_the_bf16_activation_rounding() -> Result<()> {
        let levels = [
            0x0000u16, 0x8000, 0x0001, 0x8001, 0x0080, 0x8080, 0x3f00, 0xbf00, 0x3f7f, 0xbf7f,
            0x3f80, 0xbf80, 0x3f81, 0xbf81, 0x4000, 0xc000, 0x40df, 0xc0df, 0x40e0, 0xc0e0, 0x40e1,
            0xc0e1, 0x3eaa, 0xbeaa, 0x42a0, 0xc2a0, 0x3b80, 0xbb80, 0x1234, 0x9234, 0x7f7f, 0xff7f,
        ];
        let columns = Array::from_slice(&levels, &[32]);
        let table = expert::swiglu_factors()?;
        assert_eq!(table.shape(), &[65536]);
        assert_eq!(table.dtype(), Dtype::Float32);
        let kernel = MetalKernel::new(
            "magi2_check_expert_table",
            &["columns", "lut"],
            &["actual", "expected"],
            r#"
                const uint i = thread_position_in_grid.x;
                vec<float, 8> acc[2];
                for (uint j = 0; j < 8; ++j) {
                    const uint k = 8 * i + j;
                    const ushort bits = ushort(k);
                    acc[0][j] = (bits & 0x7f80) == 0x7f80 ? 0.0f : as_type<float>(uint(bits) << 16);
                    acc[1][j] = as_type<float>(uint(columns[k >> 16]) << 16);
                }
                const auto a = table_activation(acc, lut);
                const auto b = expert_activation(acc);
                for (uint j = 0; j < 8; ++j) {
                    actual[8 * i + j] = a[j];
                    expected[8 * i + j] = b[j];
                }
            "#,
            MetalKernelOptions {
                header: [MPP_HEADER, expert::HEADER, expert::TABLE_ACTIVATION].concat(),
                ensure_row_contiguous: true,
                atomic_outputs: false,
            },
        )?;
        const ELEMENTS: i32 = 32 * 65536;
        let output = || MetalKernelOutput {
            shape: vec![ELEMENTS],
            dtype: Dtype::Bfloat16,
        };
        let result = unsafe {
            kernel.apply(
                &[&columns, &table],
                &[output(), output()],
                (ELEMENTS / 8, 1, 1),
                (256, 1, 1),
                MetalKernelApplyOptions::default(),
            )
        }?;
        exact(&result[0], &result[1])
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn signed_weights_preserve_all_codes_and_finite_bf16_scales() -> Result<()> {
        // Sweep every packed halfword at unity, then every signed level at every finite
        // BF16 scale. Dividing the scale first can flush tiny normal values to zero.
        let words = Array::from_slice(&(0..=u16::MAX).collect::<Vec<_>>(), &[65536]);
        let kernel = MetalKernel::new(
            "magi2_check_signed_levels",
            &["words"],
            &["actual", "expected"],
            r#"
                const uint i = thread_position_in_grid.x;
                const uint group = i >> 16;
                const ushort bits = ushort(i);
                const uint slot = group ? (group - 1) * 0x1111u : bits;
                const float scale = !group || (bits & 0x7f80) == 0x7f80
                    ? 1.0f : as_type<float>(uint(bits) << 16);
                const ushort4 raw = ushort4(words[slot] ^ 0x8888);
                const float4 levels = float4((raw >> ushort4(0, 4, 8, 12)) & 15) - 8.0f;
                ((device bfloat4*)actual)[i] = convrot_values<false>(words, slot * 4, scale);
                ((device bfloat4*)expected)[i] = bfloat4(levels * scale);
            "#,
            MetalKernelOptions {
                header: WEIGHT_PAIR.into(),
                ensure_row_contiguous: true,
                atomic_outputs: false,
            },
        )?;
        const ROWS: i32 = 17 * 65536;
        let output = || MetalKernelOutput {
            shape: vec![ROWS, 4],
            dtype: Dtype::Bfloat16,
        };
        let result = unsafe {
            kernel.apply(
                &[&words],
                &[output(), output()],
                (ROWS, 1, 1),
                (256, 1, 1),
                MetalKernelApplyOptions::default(),
            )
        }?;
        exact(&result[0], &result[1])
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn fused_rotation_respects_uneven_expert_tiles_and_padding() -> Result<()> {
        use crate::engine::{
            int4::{RawInt4, Rotation},
            tiles,
        };
        let input = fixture(&[37, 512], 892).as_dtype(Dtype::Bfloat16)?;
        let bank = RawInt4 {
            codes: fixture(&[4, 4096, 64], 1409).view::<u32>()?,
            scales: fixture(&[4, 4096], 659),
        };
        let ids: Vec<u32> = (0..513)
            .map(|i| match i {
                0 => 0,
                1..=32 => 2,
                _ => 3,
            })
            .collect();
        let tokens: Vec<u32> = (0..513).map(|i| (i * 13) % 37).collect();
        let plan = tiles::plan_tiles(&ids, 4, CONVROT_TILE_ROWS);
        let tiles = Array::from_slice(&tiles::pack_tile_words(&plan), &[plan.len() as i32, 3]);
        let tokens = Array::from_slice(&tokens, &[513]);
        let down = RawInt4 {
            codes: fixture(&[4, 512, 256], 1237).view::<u32>()?,
            scales: fixture(&[4, 512], 7001),
        };
        let window = ExpertWindow::from_banks((&bank, None), (&down, None), 4)?;
        let project = |mode| window.project_padded(&input, &tiles, &tokens, mode);
        let gate = project(ExpertProjection::Gate)?;
        let fused = project(ExpertProjection::RotatedGate)?;
        assert_eq!(fused.shape(), &[1024, 2048]);
        let rotation = Rotation::new()?;
        exact(&fused, &rotation.apply(&gate)?)?;
        let ids = Array::from_slice(&ids, &[513]);
        let x = input.take_axis(&tokens, 0)?.expand_dims(1)?;
        let gu = bank.affine_slice(0..4)?.forward(&x, Some(&ids))?;
        let y = rotation.apply(&crate::engine::int4::swiglu(&gu)?)?;
        let reference = down.affine_slice(0..4)?.forward(&y, Some(&ids))?;
        exact(
            &window.forward(&input, &tiles, &tokens)?,
            &reference.reshape(&[513, 512])?,
        )
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn fused_codebook_experts_ignore_the_unused_end_of_a_slot() -> Result<()> {
        use crate::engine::{
            int4::{ExpertCodebook, Int4, RawInt4, Rotation, swiglu},
            tiles,
        };
        // The final window has two live experts in a slot allocated for three.
        let lut: Vec<i8> = (0..127 * 16)
            .map(|i| ((i * 17 + 5) % 83 - 41) as i8)
            .collect();
        let table = Array::from_slice(&lut, &[127, 16]);
        let bank = |n: i32, k: i32| -> Result<(RawInt4, Array, Int4)> {
            let words: Vec<u32> = [0x7654_3210, 0xfedc_ba98].repeat((3 * n * k / 16) as usize);
            let scales: Vec<f32> = (0..3 * n)
                .map(|i| (13 + i % 41) as f32 * 0.000137)
                .collect();
            let relative: Vec<u8> = (0..3 * n * k / 16)
                .map(|i| ((i * 67) % 127) as u8)
                .collect();
            let packed = RawInt4 {
                codes: Array::from_slice(&words, &[3, n, k / 8]),
                scales: Array::from_slice(&scales, &[3, n]),
            };
            let dense: Vec<f32> = (0..(2 * n * k) as usize)
                .map(|i| {
                    let row = usize::from(relative[i / 16]);
                    f32::from(lut[16 * row + i % 16]) * scales[i / k as usize]
                })
                .collect();
            let matrix = Array::from_slice(&dense, &[2, n, k])
                .as_dtype(Dtype::Bfloat16)?
                .transpose_axes(&[0, 2, 1])?;
            Ok((
                packed,
                Array::from_slice(&relative, &[3 * n, k / 16]),
                Int4::Codebook(matrix),
            ))
        };
        let (up, u, up_ref) = bank(4096, 512)?;
        let (down, d, down_ref) = bank(512, 2048)?;
        let window = ExpertWindow::from_banks(
            (
                &up,
                Some(ExpertCodebook {
                    table: &table,
                    relative: &u,
                    experts: 2,
                }),
            ),
            (
                &down,
                Some(ExpertCodebook {
                    table: &table,
                    relative: &d,
                    experts: 2,
                }),
            ),
            2,
        )?;
        let ids: Vec<u32> = (0..97).map(|i| u32::from(i >= 33)).collect();
        let plan = tiles::plan_tiles(&ids, 2, CONVROT_TILE_ROWS);
        let tiles = Array::from_slice(&tiles::pack_tile_words(&plan), &[plan.len() as i32, 3]);
        let tokens = Array::from_slice(&(0..97u32).collect::<Vec<_>>(), &[97]);
        let input = fixture(&[97, 512], 7919).as_dtype(Dtype::Bfloat16)?;
        let ids = Array::from_slice(&ids, &[97]);
        let gate = swiglu(&up_ref.forward(&input.expand_dims(1)?, Some(&ids))?)?;
        let hidden = Rotation::new()?.apply(&gate)?;
        let out = down_ref.forward(&hidden, Some(&ids))?;
        exact(
            &window.forward(&input, &tiles, &tokens)?,
            &out.reshape(&[97, 512])?,
        )
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn expert_rotation_matches_the_full_bf16_product() -> Result<()> {
        let rot = crate::engine::int4::Rotation::new()?;
        let check = |x: Array| exact(&expert::rotate_expert(&x)?, &rot.apply(&x)?);
        for rows in [1, 2, 15, 16, 17, 31, 32, 33, 511, 512, 513, 2_048] {
            check(fixture(&[rows, 2048], 711).as_dtype(Dtype::Bfloat16)?)?;
        }
        let mut values = vec![0.0f32; 256 * 256];
        for (i, group) in values.as_chunks_mut::<256>().0.iter_mut().enumerate() {
            group[i] = 1.;
        }
        check(Array::from_slice(&values, &[32, 2048]).as_dtype(Dtype::Bfloat16)?)?;
        for (i, group) in values.as_chunks_mut::<256>().0.iter_mut().enumerate() {
            for (j, x) in group.iter_mut().enumerate() {
                let sign = if (i ^ j).count_ones().is_multiple_of(2) {
                    1.
                } else {
                    -1.
                };
                *x = sign * if i == j { 1. / 524_288. } else { 1. };
            }
        }
        check(Array::from_slice(&values, &[32, 2048]).as_dtype(Dtype::Bfloat16)?)?;
        // Choose signs so that one column per row only accumulates negative zero.
        let zeros: Vec<u16> = (0..=u16::MAX)
            .map(|index| {
                let bits = (index >> 8) ^ (index & 255);
                let flips = (bits & (bits >> 1) & 0x55).count_ones();
                if flips.is_multiple_of(2) { 0x8000 } else { 0 }
            })
            .collect();
        check(Array::from_slice(&zeros, &[32, 2048]).view_dtype(Dtype::Bfloat16)?)?;
        // A negative, non-zero sum can legitimately round to negative zero in BF16.
        let mut impulse = vec![0u16; 32 * 2048];
        for (i, group) in impulse.as_chunks_mut::<256>().0.iter_mut().enumerate() {
            group[i] = 0x8001;
        }
        check(Array::from_slice(&impulse, &[32, 2048]).view_dtype(Dtype::Bfloat16)?)?;
        // Comparing an FP32 accumulator with zero can flush tiny non-zero values on Metal.
        let tiny: Vec<u16> = (0..values.len())
            .map(|i| {
                let bits = (i as u32).wrapping_mul(3_368_574_113);
                ((bits >> 16) as u16) & 0x83ff
            })
            .collect();
        check(Array::from_slice(&tiny, &[32, 2048]).view_dtype(Dtype::Bfloat16)?)?;
        assert!(expert::rotate_expert(&fixture(&[1, 2048], 72)).is_err());
        assert!(
            expert::rotate_expert(&fixture(&[2, 1024], 72).as_dtype(Dtype::Bfloat16)?).is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn projections_reproduce_split_and_single_row_reductions() -> Result<()> {
        use crate::engine::row_blocks;
        use mlx_rs::ops::indexing::IndexOp;
        for (k, n, counts) in [
            (24576, 24, &[1, 2, 16, 17, 2048, 2049, 2050, 2051][..]),
            (
                6144,
                64,
                &[
                    1, 2, 16, 352, 353, 672, 673, 1216, 1217, 2048, 2049, 2050, 2117,
                ][..],
            ),
        ] {
            let weights = fixture(&[n, k], 71).transpose()?;
            let source = fixture(&[*counts.last().unwrap(), k], 137).as_dtype(Dtype::Bfloat16)?;
            source.eval()?;
            for &rows in counts {
                let x = source.index(..rows);
                let expected = row_blocks(rows, |range| {
                    let raw = x.index(range).as_type::<f32>()?;
                    let input = if n == 24 {
                        mlx_rs::fast::rms_norm(raw, None, 1e-6)?
                    } else {
                        raw
                    };
                    Ok(input.matmul(&weights)?)
                })?;
                exact(&projections::gate(&x, &weights, n == 24, None)?, &expected)?;
                if n == 24 {
                    let gain = stream_gain(&x)?;
                    exact(
                        &projections::gate(&x, &weights, true, Some(&gain))?,
                        &expected,
                    )?;
                }
            }
        }
        let w = fixture(&[16, 256, 512], 63).transpose_axes(&[0, 2, 1])?;
        for rows in [2, 16, 17, 137, 2043, 2048] {
            let x = fixture(&[16, rows, 512], 13).as_dtype(Dtype::Bfloat16)?;
            exact(
                &projections::router(&x, &w)?,
                &x.as_type::<f32>()?.matmul(&w)?,
            )?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn restore_from_sixteen_uneven_banks_matches_concatenation() -> Result<()> {
        for counts in [
            [1; 16],
            std::array::from_fn(|i| i as i32 + 1),
            std::array::from_fn(|i| if i == 7 { 2041 } else { 1 }),
        ] {
            let parts = counts
                .into_iter()
                .enumerate()
                .map(|(i, n)| fixture(&[n, 512], i as u64 + 1).as_dtype(Dtype::Bfloat16))
                .collect::<Result<Vec<_>, _>>()?;
            let total = counts.iter().sum::<i32>() as u32;
            let tokens = (total / 8) as i32;
            let restore = (0..total)
                .map(|i| (i * 79 + 13) % total)
                .collect::<Vec<_>>();
            let restore = Array::from_slice(&restore, &[tokens, 8]);
            let weights = fixture(&[tokens, 8], 17);
            let expected = fused_moe_restore_mix(
                &mlx_rs::ops::concatenate(&parts, 0)?,
                &restore,
                &weights,
                true,
            )?;
            exact(&mix_sixteen(&parts, &restore, &weights)?, &expected)?;
            let short = Array::from_slice(&[0u32; 8], &[1, 8]);
            assert!(mix_sixteen(&parts, &short, &fixture(&[1, 8], 17)).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn qkv_keeps_modality_weights_and_global_positions() -> Result<()> {
        use mlx_rs::ops::indexing::IndexOp;

        let (dense, affine) = matrices(3, 10240, 6144, 141)?;
        let qw = fixture(&[3, 128], 37);
        let kw = fixture(&[3, 128], 97);
        for sizes @ [video, audio, text] in [[32, 32, 13], [96, 64, 33], [64, 224, 267]] {
            let av = video + audio;
            let rows = av + text;
            let x = fixture(&[rows, 6144], 89).as_dtype(Dtype::Bfloat16)?;
            let sine = fixture(&[rows, 1, 48], 283);
            let cosine = fixture(&[rows, 1, 48], 421);
            let project = |spans, norm: &Array| {
                project_qkv(&x, &dense, norm, &kw, &sine, &cosine, Some(spans))
            };
            let actual = project(sizes, &qw)?;
            let values = mlx_rs::ops::concatenate(
                &[
                    affine[0].forward(&x.index(..video), None)?,
                    affine[1].forward(&x.index(video..av), None)?,
                    affine[2].forward(&x.index(av..), None)?,
                ],
                0,
            )?;
            let query = fused_qkv_norm_rope(&values, &qw, &sine, &cosine, 0, 64, video, av)?;
            let key = fused_qkv_norm_rope(&values, &kw, &sine, &cosine, 8192, 8, video, av)?;
            let value = values
                .index((.., 9216..))
                .reshape(&[rows, 8, 128])?
                .transpose_axes(&[1, 0, 2])?
                .expand_dims(0)?;
            let expected = PackedQkv::from_heads(&query, &key, &value)?;
            exact(&actual.query, &expected.query)?;
            exact(&actual.key, &expected.key)?;
            exact(&actual.value, &expected.value)?;
            assert!(project([video - 1, audio + 1, text], &qw).is_err());
            assert!(project([video, audio, text + 1], &qw).is_err());
            assert!(project(sizes, &qw.index(0)).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn qkv_matches_separate_projections_and_zeroes_the_packed_tail() -> Result<()> {
        use mlx_rs::ops::indexing::IndexOp;

        let words = (0..10240 * 768u32)
            .map(|i| i.wrapping_mul(0x354b_8fad).rotate_left(i % 32))
            .collect::<Vec<_>>();
        let scales = (0..10240)
            .map(|i| (i % 127 + 1) as f32 / 7001.)
            .collect::<Vec<_>>();
        let dense = DenseInt4 {
            codes: Array::from_slice(&words, &[10240, 768]),
            scales: Array::from_slice(&scales, &[10240]),
        };
        let affine = Packed::Signed {
            words: crate::shard::PackedRows::full(
                words.into_iter().map(|w| w ^ 0x8888_8888).collect(),
            ),
            scales,
            shape: vec![10240, 6144 / 2],
        }
        .upload()?;
        let qw = fixture(&[128], 37);
        let kw = fixture(&[128], 97);
        for rows in [12, 13, 31, 32, 33, 63, 64, 65, 127, 128, 129, 267] {
            let x = fixture(&[rows, 6144], 89).as_dtype(Dtype::Bfloat16)?;
            let sine = fixture(&[rows, 1, 48], 283);
            let cosine = fixture(&[rows, 1, 48], 421);
            let result = project_qkv(&x, &dense, &qw, &kw, &sine, &cosine, None);
            if rows == 12 {
                assert!(result.is_err());
                continue;
            }
            let actual = result?;
            let values = affine.forward(&x, None)?;
            let q = fused_qkv_norm_rope(&values, &qw, &sine, &cosine, 0, 64, rows, rows)?;
            let k = fused_qkv_norm_rope(&values, &kw, &sine, &cosine, 8192, 8, rows, rows)?;
            let v = values
                .index((.., 9216..))
                .reshape(&[rows, 8, 128])?
                .transpose_axes(&[1, 0, 2])?
                .expand_dims(0)?;
            let expected = PackedQkv::from_heads(&q, &k, &v)?;
            exact(&actual.query, &expected.query)?;
            exact(&actual.key, &expected.key)?;
            exact(&actual.value, &expected.value)?;
            if rows == 33 {
                let sinks = fixture(&[64], 37).as_dtype(Dtype::Bfloat16)?;
                let gate = fixture(&[rows, 64], 127);
                exact(
                    &actual.attend(&sinks, &gate)?,
                    &expected.attend(&sinks, &gate)?,
                )?;
                assert!(
                    project_qkv(&x, &dense, &qw.index(..127), &kw, &sine, &cosine, None).is_err()
                );
                assert!(
                    project_qkv(&x, &dense, &qw, &kw, &sine.index(1..), &cosine, None).is_err()
                );
                assert!(
                    project_qkv(&x.as_type::<f32>()?, &dense, &qw, &kw, &sine, &cosine, None)
                        .is_err()
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn gated_attention_matches_full_and_partial_key_blocks() -> Result<()> {
        let sinks = fixture(&[64], 413).as_dtype(Dtype::Bfloat16)?;
        for rows in (9..=96).chain([127, 128, 129, 267, 515, 1023, 1024, 1025]) {
            let q = fixture(&[1, 64, rows, 128], 7).as_dtype(Dtype::Bfloat16)?;
            let k = fixture(&[1, 8, rows, 128], 31).as_dtype(Dtype::Bfloat16)?;
            let v = fixture(&[1, rows, 8, 128], 79)
                .as_dtype(Dtype::Bfloat16)?
                .transpose_axes(&[0, 2, 1, 3])?;
            let gates = mlx_rs::ops::sigmoid(fixture(&[rows, 64], 123))?;
            let y = mlx_rs::fast::scaled_dot_product_attention(
                &q,
                &k,
                &v,
                128f32.sqrt().recip(),
                None,
                &sinks,
            )?;
            let expected = fused_attn_gate_transpose(&y, &gates)?;
            exact(&full_gqa(&q, &k, &v, &sinks, &gates)?, &expected)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn attention_keeps_independent_maxima_across_blocks() -> Result<()> {
        // The two query rows in each lane favour opposite ends of each block.
        // The last key has the highest positive logit for the first row.
        for rows in [33, 64, 65, 95, 96, 97, 257] {
            let queries = (0..64 * rows * 128)
                .map(|i| {
                    if (i / 128 % rows / 8) % 2 == 0 {
                        1.0f32
                    } else {
                        -1.0
                    }
                })
                .collect::<Vec<_>>();
            let keys = (0..8 * rows * 128)
                .map(|i| {
                    let r = i / 128 % rows;
                    if r == rows - 1 {
                        4.0f32
                    } else {
                        let sign = if r % 32 < 16 { -1.0 } else { 1.0 };
                        sign * (1.0 + (r / 32) as f32 / 4.0)
                    }
                })
                .collect::<Vec<_>>();
            let q = Array::from_slice(&queries, &[1, 64, rows, 128]).as_dtype(Dtype::Bfloat16)?;
            let k = Array::from_slice(&keys, &[1, 8, rows, 128]).as_dtype(Dtype::Bfloat16)?;
            let v = fixture(&[1, 8, rows, 128], 331).as_dtype(Dtype::Bfloat16)?;
            let sink_logits: [f32; 64] = std::array::from_fn(|h| (h as f32 - 32.0) * 2.0);
            let sinks = Array::from_slice(&sink_logits, &[64]).as_dtype(Dtype::Bfloat16)?;
            let gates = mlx_rs::ops::sigmoid(fixture(&[rows, 64], 237))?;
            let y = mlx_rs::fast::scaled_dot_product_attention(
                &q,
                &k,
                &v,
                128f32.sqrt().recip(),
                None,
                &sinks,
            )?;
            exact(
                &full_gqa(&q, &k, &v, &sinks, &gates)?,
                &fused_attn_gate_transpose(&y, &gates)?,
            )?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn attention_keeps_the_sink_when_negative_products_overflow() -> Result<()> {
        let sinks = Array::from_slice(&[-1.0e38_f32; 64], &[64]).as_dtype(Dtype::Bfloat16)?;
        // Adjacent finite BF16 values straddle overflow in the base-two conversion.
        let boundary: [f32; 64] =
            std::array::from_fn(|h| f32::from_bits([0xff31_0000, 0xff32_0000, 0xff7f_0000][h % 3]));
        let extreme = Array::from_slice(&boundary, &[64]).as_dtype(Dtype::Bfloat16)?;
        for rows in [32, 33, 64, 65] {
            let heads = |n, x: f32| {
                Array::from_slice(&vec![x; (n * rows * 128) as usize], &[1, n, rows, 128])
                    .as_dtype(Dtype::Bfloat16)
            };
            let q = heads(64, 2.0_f32.powi(64))?;
            let k = heads(8, -2.0_f32.powi(64))?;
            let v = heads(8, 1.0)?;
            let gates = Array::from_slice(&vec![1_f32; (rows * 64) as usize], &[rows, 64]);
            let y = mlx_rs::fast::scaled_dot_product_attention(
                &q,
                &k,
                &v,
                128f32.sqrt().recip(),
                None,
                &sinks,
            )?;
            let expected = fused_attn_gate_transpose(&y, &gates)?;
            let zeros = Array::from_slice(&vec![0_f32; (rows * 8192) as usize], &[rows, 8192])
                .as_dtype(Dtype::Bfloat16)?;
            exact(&expected, &zeros)?;
            exact(&full_gqa(&q, &k, &v, &sinks, &gates)?, &expected)?;
            // MLX itself can yield NaNs after sink conversion. With every key at
            // negative infinity, the sink alone has positive mass and supplies no value.
            exact(&full_gqa(&q, &k, &v, &extreme, &gates)?, &zeros)?;
            if rows % 32 != 0 {
                let mut keys = vec![-2.0_f32.powi(64); (8 * rows * 128) as usize];
                for head in keys.chunks_exact_mut((rows * 128) as usize) {
                    head[((rows - 1) * 128) as usize..].fill(0.0);
                }
                let last =
                    Array::from_slice(&keys, &[1, 8, rows, 128]).as_dtype(Dtype::Bfloat16)?;
                let ones = Array::from_slice(&vec![1_f32; (rows * 8192) as usize], &[rows, 8192])
                    .as_dtype(Dtype::Bfloat16)?;
                exact(&full_gqa(&q, &last, &v, &extreme, &gates)?, &ones)?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn attention_preserves_cancellation_across_key_halves() -> Result<()> {
        // Each pair of identical keys contributes nearly opposite values.
        // An alternative grouping of the FP32 products can change the BF16 result.
        for rows in [31, 32, 33, 63, 64, 65, 129, 513] {
            let q = fixture(&[1, 64, rows, 128], 211).as_dtype(Dtype::Bfloat16)?;
            let sinks = fixture(&[64], 33).as_dtype(Dtype::Bfloat16)?;
            let gate = mlx_rs::ops::sigmoid(fixture(&[rows, 64], 199))?;
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for h in 0..8 {
                for r in 0..rows {
                    for c in 0..128 {
                        keys.push(((h * 7 + r % 16 * 3 + c * 5) % 19 - 9) as f32 / 8.);
                        let v = if r % 16 == 15 {
                            1. / 4096.
                        } else {
                            ((c + h + r % 16) % 7 + 1) as f32
                        };
                        values.push(if r % 32 < 16 || r % 16 == 15 { v } else { -v });
                    }
                }
            }
            let shape = [1, 8, rows, 128];
            let k = Array::from_slice(&keys, &shape).as_dtype(Dtype::Bfloat16)?;
            let v = Array::from_slice(&values, &shape).as_dtype(Dtype::Bfloat16)?;
            let y = mlx_rs::fast::scaled_dot_product_attention(
                &q,
                &k,
                &v,
                128f32.sqrt().recip(),
                None,
                &sinks,
            )?;
            exact(
                &full_gqa(&q, &k, &v, &sinks, &gate)?,
                &fused_attn_gate_transpose(&y, &gate)?,
            )?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn attention_key_scales_follow_unpadded_token_strides() -> Result<()> {
        for t in 64..=67 {
            let q = Array::from_slice(&vec![1i8; 16 * t * 128], &[16, t as i32, 128]);
            let k = Array::from_slice(&vec![1i8; 2 * t * 128], &[2, t as i32, 128]);
            let v: Vec<f32> = (0..2 * t)
                .flat_map(|i| std::iter::repeat_n((i % t) as f32, 128))
                .collect();
            let v = Array::from_slice(&v, &[2, t as i32, 128]).as_dtype(Dtype::Float16)?;
            let qs = Array::from_slice(&vec![1f32; 16 * t], &[16, t as i32]);
            let ks: Vec<f32> = (0..2 * t)
                .map(|i| ((i % t) * 11 % 29) as f32 / 32.)
                .collect();
            let ks = Array::from_slice(&ks, &[2, t as i32]);
            let sinks = Array::from_slice(&[0f32; 16], &[16]);
            let gate = Array::from_slice(&vec![1f32; t * 16], &[t as i32, 16]);
            let output =
                mpp_attn_i8qk_gqa8_gated(&q, &k, &v, &qs, &ks, &sinks, &gate)?.as_type::<f32>()?;
            let (rows, tail) = output.try_as_slice::<f32>()?.as_chunks::<{ 16 * 128 }>();
            assert_eq!(rows.len(), t);
            assert!(tail.is_empty());
            for row in rows {
                assert!(row[0] > 0. && row[0] < t as f32);
                assert_eq!(row[..8 * 128], row[8 * 128..]);
            }
        }
        Ok(())
    }
}
