#include <metal_stdlib>
using namespace metal;

kernel void qwen_bf16(
    device bfloat* out [[buffer(0)]],
    const device bfloat* prompt [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]],
    constant uint& m [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant uint& k [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr ushort TILE = 8;
    const uint row = pos.y * TILE;
    const uint col = (pos.x >> 5) * TILE;
    float sum[TILE][TILE] = {};
    #pragma clang loop unroll_count(2)
    for (uint u = lane; u < k; u += 32) {
        float w[TILE];
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < TILE; ++j)
            w[j] = float(weight[(col + j) * k + u]);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < TILE; ++i) {
            float x = float(prompt[min(m - 1, row + i) * k + u]);
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < TILE; ++j)
                sum[i][j] = fma(x, w[j], sum[i][j]);
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < TILE; ++i) {
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < TILE; ++j) {
            // The pinned arm64 CPU dot product halves eight four-float accumulators,
            // then reduces the last four lanes pairwise. simd_sum changes that order.
            float v = sum[i][j];
            v += simd_shuffle_xor(v, ushort(16));
            v += simd_shuffle_xor(v, ushort(8));
            v += simd_shuffle_xor(v, ushort(4));
            v += simd_shuffle_xor(v, ushort(1));
            v += simd_shuffle_xor(v, ushort(2));
            if (lane == (i * TILE + j) % 32 && row + i < m)
                out[(row + i) * n + col + j] = bfloat(v);
        }
    }
}
