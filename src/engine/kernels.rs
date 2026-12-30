#![allow(unsafe_code)]

use anyhow::{Result, ensure};
use mlx_rs::{
    Array, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
};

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

const FUSED_MOE_RESTORE_MIX_SRC: &str = r#"
    uint col4 = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint D = uint(chunks_shape[1]);
    uint K = uint(restore_shape[1]);
    uint col = col4 * 4;
    const device uint* r = restore + size_t(t) * size_t(K);
    const device float* p = probs + size_t(t) * size_t(K);
    float4 acc = float4(0.0f);
    for (uint k = 0; k < K; ++k) {
        uint row = r[k];
        bfloat4 v = *(const device bfloat4*)(chunks + size_t(row) * size_t(D) + col);
        acc += float4(v) * p[k];
    }
    *(device bfloat4*)(out + size_t(t) * size_t(D) + col) = bfloat4(acc);
"#;

const FUSED_QKV_NORM_ROPE_SRC: &str = r#"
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
    *(device bfloat4*)(out + (size_t(h) * size_t(T) + size_t(t)) * 128 + lane * 4) = bfloat4(res);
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
        pre_out[i] = bfloat(1.0f / (1.0f + metal::exp(-row[i])));
        post_out[i] = bfloat(2.0f / (1.0f + metal::exp(-row[4 + i])));
    }
    float m[4][4];
    for (int r = 0; r < 4; ++r) {
        float mx = row[8 + r * 4];
        for (int c = 1; c < 4; ++c) mx = max(mx, row[8 + r * 4 + c]);
        float s = 0.0f;
        for (int c = 0; c < 4; ++c) {
            m[r][c] = metal::exp(row[8 + r * 4 + c] - mx);
            s += m[r][c];
        }
        float inv = 1.0f / s;
        for (int c = 0; c < 4; ++c) m[r][c] = m[r][c] * inv + 1e-12f;
    }
    for (int it = 0; it < 20; ++it) {
        for (int c = 0; c < 4; ++c) {
            float inv = 1.0f / (m[0][c] + m[1][c] + m[2][c] + m[3][c] + 1e-12f);
            for (int r = 0; r < 4; ++r) m[r][c] *= inv;
        }
        for (int r = 0; r < 4; ++r) {
            float inv = 1.0f / (m[r][0] + m[r][1] + m[r][2] + m[r][3] + 1e-12f);
            for (int c = 0; c < 4; ++c) m[r][c] *= inv;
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
    const device bfloat* p = pre + size_t(t) * 4;
    float4 acc = float4(x0) * float(p[0])
               + float4(x1) * float(p[1])
               + float4(x2) * float(p[2])
               + float4(x3) * float(p[3]);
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
    const device bfloat* po = post + size_t(t) * 4;
    for (int o = 0; o < 4; ++o) {
        float4 acc = x0 * float(m[o * 4 + 0])
                   + x1 * float(m[o * 4 + 1])
                   + x2 * float(m[o * 4 + 2])
                   + x3 * float(m[o * 4 + 3])
                   + br * float(po[o]);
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

const MPP_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>
using namespace mpp::tensor_ops;

constant constexpr int FRAG = 16;

inline short2 frag_coord(ushort lane) {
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
                    _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                        int c = sg_col + n * 16 + at.x + j;
                        if (c < N) {
                            out[size_t(r) * size_t(N) + c] = bfloat(acc_f[m][n][i * 4 + j] * w_scale[c]);
                        }
                    }
                }
            }
        }
    }
"#;

// Grouped MoE per-256-block W4A8 Gate+Up + Fused Clamped SwiGLU (64T split, Verus-proved tile plan).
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
    int r_safe[4][2];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        r_safe[m][0] = min(sg_row + m * 16 + at.y, row_end - 1);
        r_safe[m][1] = min(sg_row + m * 16 + at.y + 8, row_end - 1);
        a_ptr[m][0] = a + size_t(r_safe[m][0]) * size_t(K) + at.x;
        a_ptr[m][1] = a + size_t(r_safe[m][1]) * size_t(K) + at.x;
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

    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            int r = sg_row + m * 16 + at.y + i * 8;
            if (r < row_end) {
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                    int c = sg_out_col + at.x + j;
                    float gv = acc_f[m][0][i * 4 + j] * ws[c];
                    float uv = acc_f[m][1][i * 4 + j] * ws[H + c];
                    float g = min(gv, 7.0f);
                    float l = clamp(uv, -7.0f, 7.0f);
                    float act = g * (1.0f / (1.0f + metal::exp(-1.702f * g))) * (l + 1.0f);
                    out[size_t(r) * size_t(H) + c] = bfloat(act);
                }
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

    _Pragma("clang loop unroll(full)") for (short m = 0; m < 4; ++m) {
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            int r = sg_row + m * 16 + at.y + i * 8;
            if (r < row_end) {
                _Pragma("clang loop unroll(full)") for (short n = 0; n < 2; ++n) {
                    _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                        int c = sg_col + n * 16 + at.x + j;
                        out[size_t(r) * size_t(N) + c] = bfloat(acc_f[m][n][i * 4 + j] * ws[c]);
                    }
                }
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

    const int full_end = T & ~31;
    for (int base = 0; base < full_end; base += 32) {
        threadgroup_barrier(mem_flags::mem_none);
        const device int8_t* kb = k_head + size_t(base) * 128;
        const device half* vb = v_head + size_t(base) * 128;
        const device float* ksb = ks_head + base;

        vec<int, 8> p0 = vec<int, 8>(0), p1 = vec<int, 8>(0);
        _Pragma("clang loop unroll(full)") for (short p = 0; p < 8; ++p) {
            vec<int8_t, 8> b0 = load_frag_128<false, int8_t>(kb + p * 16, 32, at);
            vec<int8_t, 8> b1 = load_frag_128<false, int8_t>(kb + 16 * 128 + p * 16, 16, at);
            mul_frag<true, int8_t, int8_t, int>(p0, p1, saved[p], b0, b1);
        }

        float4 ksc0 = *(const device float4*)(ksb + at.x);
        float4 ksc1 = *(const device float4*)(ksb + 16 + at.x);

        vec<float, 8> s0, s1;
        float mx[2];
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            mx[i] = ref_m[i];
            float qs_i = qsc[i];
            _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                float x0 = float(p0[i * 4 + j]) * qs_i * ksc0[j];
                float x1 = float(p1[i * 4 + j]) * qs_i * ksc1[j];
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
            vec<half, 8> v00 = load_frag_128<false, half>(vb + p * 16, 32, at);
            vec<half, 8> v01 = load_frag_128<false, half>(vb + (p + 1) * 16, 32, at);
            mul_frag<false, half, half, float>(acc_o[p], acc_o[p + 1], h0, v00, v01);
            vec<half, 8> v10 = load_frag_128<false, half>(vb + 16 * 128 + p * 16, 16, at);
            vec<half, 8> v11 = load_frag_128<false, half>(vb + 16 * 128 + (p + 1) * 16, 16, at);
            mul_frag<false, half, half, float>(acc_o[p], acc_o[p + 1], h1, v10, v11);
        }
    }

    if (full_end < T) {
        int len = T - full_end;
        const device int8_t* kb = k_head + size_t(full_end) * 128;
        const device half* vb = v_head + size_t(full_end) * 128;
        const device float* ksb = ks_head + full_end;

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
            header: String::new(),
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
        &["a", "a_scale", "w", "w_scale", "tiles"],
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

pub fn fused_moe_restore_mix(chunks: &Array, restore: &Array, probs: &Array) -> Result<Array> {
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
            MetalKernelApplyOptions::default(),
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

pub fn fused_sinkhorn(h: &Array) -> Result<(Array, Array, Array)> {
    let t = h.shape()[0];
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
            MetalKernelApplyOptions::default(),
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

pub fn mpp_w4a8_blk_moe_gate_up_swiglu(
    a_i8: &Array,
    a_scale: &Array,
    w_u32: &Array,
    w_scale: &Array,
    tiles: &Array,
) -> Result<Array> {
    let m = a_i8.shape()[0];
    let n = w_u32.shape()[1];
    let h = n / 2;
    let n_tiles = tiles.shape()[0];
    ensure!(h % 32 == 0 && a_i8.shape()[1] % 256 == 0);
    let out = K_MPP_W4A8_BLK_MOE_GU.with(|kernel| unsafe {
        kernel.apply(
            &[a_i8, a_scale, w_u32, w_scale, tiles],
            &[MetalKernelOutput {
                shape: vec![m, h],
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
