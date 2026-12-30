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

// Each CPU dot product accumulates every 32nd feature into the same lane.
// Place those features next to each other before multiplying the 16 x 32 tiles.
kernel void qwen_pack(
    device bfloat* out [[buffer(0)]],
    const device bfloat* src [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& k [[buffer(3)]],
    constant uint& weight [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    const uint width = k / 32;
    const uint tile = i / 256;
    const uint x = i % 32;
    const uint y = (i / 32) % 8;
    const uint row = weight ? tile / width * 32 : tile / (width / 32);
    const uint col = weight ? tile % width : tile % (width / 32) * 32;
    threadgroup bfloat data[32][33];
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 32; j += 8) {
        const uint offset = weight ? (row + y + j) * k + col * 32 : row * k + (col + y + j) * 32;
        data[y + j][x] = src[offset + x];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 32; j += 8) {
        const uint offset = weight ? col * rows + row : row * width + col;
        out[(y + j) * (width * rows) + offset + x] = data[x][y + j];
    }
}

kernel void qwen_partials(
    device float* out [[buffer(0)]],
    const device bfloat* prompt [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]],
    constant uint& m [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant uint& k [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    using Tile = simdgroup_matrix<float, 8, 8>;
    // Access to thread_elements assumes the M5 layout of an 8 x 8 FP32 fragment.
    const uint r = ((lane & 16) >> 2) | ((lane >> 1) & 3);
    const uint c = ((lane & 1) << 1) | ((lane & 8) >> 1);
    const uint row = group.y * 16 + r;
    const uint col = group.x * 32 + c;
    const uint width = k / 32;
    float2 pairs[2][2][4];
    // Combine lanes 16 apart first, then lanes 8 apart, before writing partials.
    #pragma clang loop unroll(full)
    for (ushort pass = 0; pass < 4; ++pass) {
        const uint stripe = group.z + (pass & 1) * 16 + (pass >> 1) * 8;
        Tile sum[2][4];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; ++i) {
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j)
                reinterpret_cast<thread float2&>(sum[i][j].thread_elements()) = float2(0);
        }
        #pragma clang loop unroll_count(2)
        for (uint d = 0; d < width; d += 8) {
            Tile right[4];
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                const uint index = (stripe * width + d + r) * n + col + j * 8;
                reinterpret_cast<thread float2&>(right[j].thread_elements()) =
                    float2(*(const device bfloat2*)(weight + index));
            }
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 2; ++i) {
                Tile left;
                const uint index = (stripe * m + min(row + i * 8, m - 1)) * width + d + c;
                reinterpret_cast<thread float2&>(left.thread_elements()) =
                    float2(*(const device bfloat2*)(prompt + index));
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(sum[i][j], left, right[j], sum[i][j]);
            }
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; ++i) {
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                const float2 term = reinterpret_cast<thread float2&>(sum[i][j].thread_elements());
                if (pass & 1)
                    pairs[pass >> 1][i][j] += term;
                else
                    pairs[pass >> 1][i][j] = term;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 2; ++i) {
        if (row + i * 8 >= m) continue;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            const uint index = (group.z * m + row + i * 8) * n + col + j * 8;
            *(device float2*)(out + index) = pairs[0][i][j] + pairs[1][i][j];
        }
    }
}

kernel void qwen_reduce(
    device bfloat* out [[buffer(0)]],
    const device float* partials [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    // The last three arm64 reductions pair lanes 4, 1 and 2 apart, in that order.
    float4 v;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 4; ++j)
        v[j] = partials[j * size + i] + partials[(j + 4) * size + i];
    volatile float lo = v.x + v.y;
    volatile float hi = v.z + v.w;
    out[i] = bfloat(lo + hi);
}
