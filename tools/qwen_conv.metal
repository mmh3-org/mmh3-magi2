#include <metal_stdlib>
using namespace metal;

// Qwen3.5's 10,240 groups otherwise become separate four-tap CPU convolutions.
// Keep the FP32 accumulation order and return the full padded result to ATen.
kernel void qwen_causal(
    device bfloat* out [[buffer(0)]],
    const device bfloat* src [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]
) {
    const uint channel = pos.x;
    const uint t = pos.y;
    const float4 w = float4(*(const device bfloat4*)(weight + 4 * channel));
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) {
        const uint row = t + i - 3;
        const float x = row < rows ? float(src[row * 10240 + channel]) : 0.0f;
        sum = fma(x, w[i], sum);
    }
    out[channel * (rows + 3) + t] = bfloat(sum);
}
