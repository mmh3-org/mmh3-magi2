#include <metal_stdlib>
using namespace metal;

kernel void turbo_conv(
    device float* dst [[buffer(0)]],
    const device float* input [[buffer(1)]],
    const device float* weight [[buffer(2)]],
    const device float* bias [[buffer(3)]],
    constant uint& ci [[buffer(4)]],
    constant uint& co [[buffer(5)]],
    constant uint& t [[buffer(6)]],
    constant uint& h [[buffer(7)]],
    constant uint& w [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    using Tile = simdgroup_matrix<float, 8, 8>;
    const uint r = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint c = ((lane >> 2) & 2) * 2 + (lane & 1) * 2;
    const uint channel = gid.z * 64 + r;
    const uint x = gid.x * 16 + c;
    const uint y = gid.y % h;
    const uint z = gid.y / h;
    const uint depth = ci * 27;
    Tile acc[8][2];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 8; ++i) {
        const float2 init = float2(bias[channel + 8 * i]);
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 2; ++j)
            reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) = init;
    }
    // Bias comes first. Advancing eight terms at a time retains the CPU
    // channel, time, row and column order without materialising the patches.
    #pragma clang loop unroll_count(2)
    for (uint d = 0; d < depth; d += 8) {
        const uint cur = d + r;
        const uint source = cur / 27;
        const uint frame = clamp(int(z) + int((cur / 9) % 3) - 1, 0, int(t) - 1);
        const uint yy = uint(int(y) + int((cur / 3) % 3) - 1);
        const uint left = uint(int(x) + int(cur % 3) - 1);
        const uint base = ((source * t + frame) * h + min(yy, h - 1)) * w;
        Tile patches[2];
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 2; ++j) {
            const uint xx = left + 8 * j;
            const float a = xx < w && yy < h ? input[base + xx] : 0.0f;
            const float b = xx + 1 < w && yy < h ? input[base + xx + 1] : 0.0f;
            reinterpret_cast<thread float2&>(patches[j].thread_elements()) = float2(a, b);
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 8; ++i) {
            Tile filter;
            const uint offset = (channel + 8 * i) * depth + d + c;
            reinterpret_cast<thread float2&>(filter.thread_elements()) =
                *(const device float2*)(weight + offset);
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 2; ++j)
                simdgroup_multiply_accumulate(acc[i][j], filter, patches[j], acc[i][j]);
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 8; ++i) {
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 2; ++j) {
            const uint xx = x + 8 * j;
            if (xx < w) {
                const uint offset = ((channel + 8 * i) * t + z) * h * w + y * w + xx;
                *(device float2*)(dst + offset) =
                    reinterpret_cast<thread float2&>(acc[i][j].thread_elements());
            }
        }
    }
}
