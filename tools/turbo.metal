#include <metal_stdlib>
using namespace metal;

kernel void turbo_conv(
    device float4* dst [[buffer(0)]],
    const device float* input [[buffer(1)]],
    const device float* weight [[buffer(2)]],
    const device float* bias [[buffer(3)]],
    constant uint& ci [[buffer(4)]],
    constant uint& co [[buffer(5)]],
    constant uint& t [[buffer(6)]],
    constant uint& h [[buffer(7)]],
    constant uint& w [[buffer(8)]],
    uint3 pos [[thread_position_in_grid]]
) {
    constexpr uint outputs = TILE;
    const uint x = pos.x * 4, y = pos.y % h, z = pos.y / h;
    const uint c = pos.z * outputs;
    const uint plane = h * w;
    float4 sums[outputs];
    #pragma clang loop unroll(full)
    for (ushort o = 0; o < outputs; ++o) sums[o] = float4(bias[c + o]);
    // Matching the pinned arm64 accumulator requires the bias first, then
    // a fused multiply-add for each channel, time, row and column in order.
    for (uint k = 0; k < ci; ++k) {
        #pragma clang loop unroll(full)
        for (ushort dt = 0; dt < DEPTH; ++dt) {
            const uint input_frame = clamp(int(z) + dt - DEPTH / 2, 0, int(t) - 1);
            const uint start = (DIMS == 2 ? input_frame * ci + k : k * t + input_frame) * plane;
#if SPATIAL == 1
            const float4 mid = *((const device float4*)(input + start + y * w + x));
            const device float* p = weight + (k * DEPTH + dt) * co + c;
            #pragma clang loop unroll(full)
            for (ushort o = 0; o < outputs; ++o) sums[o] = fma(mid, p[o], sums[o]);
#else
            #pragma clang loop unroll(full)
            for (ushort dy = 0; dy < 3; ++dy) {
                const uint input_row = uint(int(y) + dy - 1);
                if (input_row >= h) continue;
#if UPSAMPLE
                const device float* s = input + start / 4 + (input_row / 2) * (w / 2) + x / 2;
                const float2 pair = *(const device float2*)s;
                const float4 mid = pair.xxyy;
                const float4 l = float4(x > 0 ? s[-1] : 0.0f, mid.xyz);
                const float4 r = float4(mid.yzw, x + 4 < w ? s[2] : 0.0f);
#else
                const device float* s = input + start + input_row * w + x;
                const float4 mid = *((const device float4*)s);
                const float4 l = float4(x > 0 ? s[-1] : 0.0f, mid.xyz);
                const float4 r = float4(mid.yzw, x + 4 < w ? s[4] : 0.0f);
#endif
                const device float* p = weight + ((k * DEPTH + dt) * 3 + dy) * 3 * co + c;
                #pragma clang loop unroll(full)
                for (ushort o = 0; o < outputs; ++o) {
                    sums[o] = fma(l, p[o], sums[o]);
                    sums[o] = fma(mid, p[co + o], sums[o]);
                    sums[o] = fma(r, p[2 * co + o], sums[o]);
                }
            }
#endif
        }
    }
    #pragma clang loop unroll(full)
    for (ushort o = 0; o < outputs; ++o) {
        const uint channel = DIMS == 2 ? z * co + c + o : (c + o) * t + z;
        dst[(channel * plane + y * w + x) / 4] = sums[o];
    }
}
