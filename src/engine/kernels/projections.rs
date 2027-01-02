use anyhow::{Result, ensure};
use mlx_rs::{
    Array, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
    ops::{self, indexing::IndexOp},
};

use crate::engine::tiles::{PROJECTION_ROWS, gate_partitions, projection_matrix_rows};

const DOT: &str = r#"
    // Match the pinned 8x8 SIMD product without rounding the FP32 inputs to TF32.
    using Tile = simdgroup_matrix<float, 8, 8>;
    constexpr uint width = N == 24 ? 24 : 32;
    constexpr uint columns = width / 8;
    constexpr uint length = ROUTER ? K : K / PARTS;
    const uint lane = thread_position_in_threadgroup.x & 31;
    const uint row = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint col = ((lane >> 2) & 2) * 2 + (lane & 1) * 2;
    const uint rows = a_shape[ROUTER ? 1 : 0];
    const uint part = threadgroup_position_in_grid.z;
    const uint first = thread_position_in_grid.x / 32 * 32;
    const uint c = threadgroup_position_in_grid.y * width + col;
    const device float* w0 = w + (part * length + row) * N + c;
    Tile acc[4][columns];
    size_t offset[4];
#if NORMALISE
    float scale[4];
#endif
    _Pragma("clang loop unroll(full)")
    for (ushort i = 0; i < 4; ++i) {
        const uint m = min(first + row + 8 * i, rows - 1);
        offset[i] = (ROUTER ? size_t(part) * rows + m : m) * K + col;
        if constexpr (!ROUTER)
            offset[i] += part * length;
#if NORMALISE
        scale[i] = gain[m];
#endif
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < columns; ++j)
            reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) = float2(0);
    }
    _Pragma("clang loop unroll_count(2)")
    for (uint d = 0; d < length; d += 8) {
        Tile rhs[columns];
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < columns; ++j)
            reinterpret_cast<thread float2&>(rhs[j].thread_elements()) =
                *(const device float2*)(w0 + d * N + j * 8);
        _Pragma("clang loop unroll(full)")
        for (ushort i = 0; i < 4; ++i) {
            Tile lhs;
            float2 x = float2(*(const device bfloat2*)(a + offset[i] + d));
#if NORMALISE
            x *= scale[i];
#endif
            reinterpret_cast<thread float2&>(lhs.thread_elements()) = x;
            _Pragma("clang loop unroll(full)")
            for (ushort j = 0; j < columns; ++j)
                simdgroup_multiply_accumulate(acc[i][j], lhs, rhs[j], acc[i][j]);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (ushort i = 0; i < 4; ++i) {
        const uint m = first + row + i * 8;
        if (m >= rows)
            break;
        const size_t base = (size_t(part) * rows + m) * N + c;
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < columns; ++j)
            *(device float2*)(out + base + j * 8) =
                reinterpret_cast<thread float2&>(acc[i][j].thread_elements());
    }
"#;

const REDUCE: &str = r#"
    const uint row = thread_position_in_grid.y;
    const uint col = thread_position_in_grid.x * 4;
    const uint width = partials_shape[2];
    const size_t stride = size_t(partials_shape[1]) * width;
    const size_t base = size_t(row) * width + col;
    // Reducing in a tree here can change a later routing decision.
    float4 sum = float4(0);
    for (uint i = 0; i < uint(partials_shape[0]); ++i)
        sum += *(const device float4*)(partials + stride * i + base);
    *(device float4*)(out + base) = sum;
"#;

fn kernel(name: &str, inputs: &[&str], body: &str, normalise: bool) -> MetalKernel {
    MetalKernel::new(name, inputs, &["out"], body, MetalKernelOptions{
        header: format!("#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\n#define NORMALISE {}\n", u8::from(normalise)),
        ensure_row_contiguous:true, atomic_outputs:false,
    }).expect("MAGI-2 projection")
}

thread_local! {
    static STREAM: MetalKernel = kernel("magi2_stream_projection", &["a","w","gain"], DOT, true);
    static LINEAR: MetalKernel = kernel("magi2_gate_projection", &["a","w"], DOT, false);
    static REDUCTION: MetalKernel = kernel("magi2_sum_partials", &["partials"], REDUCE, false);
}

fn output(shape: Vec<i32>) -> MetalKernelOutput {
    MetalKernelOutput {
        shape,
        dtype: Dtype::Float32,
    }
}

fn products(x: &Array, weight: &Array, parts: i32, gain: Option<&Array>) -> Result<Array> {
    let router = x.ndim() == 3;
    let rows = x.shape()[usize::from(router)];
    ensure!((1..=i32::MAX - 127).contains(&rows));
    let [.., k, n] = *weight.shape() else {
        anyhow::bail!("expected a projection matrix")
    };
    let computed = if n == 24 && gain.is_none() {
        Some(super::stream_gain(x)?)
    } else {
        None
    };
    let mut inputs = vec![x, weight];
    let dot = if let Some(g) = gain.or(computed.as_ref()) {
        inputs.push(g);
        &STREAM
    } else {
        &LINEAR
    };
    let mut result = dot.with(|kernel| unsafe {
        kernel.apply(
            &inputs,
            &[output(vec![parts, rows, n])],
            ((rows + 127) / 128 * 128, (n + 31) / 32, parts),
            (128, 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![
                    ("K".into(), TemplateArg::Int(k)),
                    ("N".into(), TemplateArg::Int(n)),
                    ("PARTS".into(), TemplateArg::Int(parts)),
                    ("ROUTER".into(), TemplateArg::Bool(router)),
                ],
                ..Default::default()
            },
        )
    })?;
    let partial = result.remove(0);
    if router {
        return Ok(partial);
    }
    let mut result = REDUCTION.with(|kernel| unsafe {
        kernel.apply(
            &[&partial],
            &[output(vec![rows, n])],
            (n / 4, rows, 1),
            (n / 4, 16, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(result.remove(0))
}

pub(in crate::engine) fn router(x: &Array, weight: &Array) -> Result<Array> {
    ensure!(matches!(x.shape(),[16,t,512] if *t>1) && weight.shape() == [16, 512, 256]);
    ensure!(x.dtype() == Dtype::Bfloat16 && weight.dtype() == Dtype::Float32);
    products(x, weight, 16, None)
}

fn matrix(x: &Array, w: &Array, gain: Option<&Array>) -> Result<Array> {
    let rows = x.shape()[0];
    if w.shape()[1] == 24 {
        return products(x, w, 32, gain);
    }
    // Only the partial block can have a different split count.
    let last = rows % PROJECTION_ROWS as i32;
    let parts = gate_partitions(last as usize) as i32;
    if parts == 4 || rows == last {
        return products(x, w, parts, None);
    }
    let cut = rows - last;
    let packed = w.contiguous()?;
    let start = products(&x.index(..cut), &packed, 4, None)?;
    let end = products(&x.index(cut..), &packed, parts, None)?;
    Ok(ops::concatenate(&[start, end], 0)?)
}

pub(in crate::engine) fn gate(
    x: &Array,
    weight: &Array,
    normalise: bool,
    gain: Option<&Array>,
) -> Result<Array> {
    let expected = if normalise { [24576, 24] } else { [6144, 64] };
    ensure!(weight.shape() == expected && x.ndim() == 2 && x.shape()[1] == expected[0]);
    ensure!(x.dtype() == Dtype::Bfloat16 && weight.dtype() == Dtype::Float32);
    let total = x.shape()[0];
    ensure!(total > 0);
    if let Some(g) = gain {
        ensure!(normalise && g.shape() == [total, 1] && g.dtype() == Dtype::Float32);
    }
    let rows = projection_matrix_rows(total as usize) as i32;
    if rows == total {
        return matrix(x, weight, gain);
    }
    // MLX uses a vector reduction when the last 2,048-row block has a single row.
    let last = x.index(rows..).as_type::<f32>()?;
    let input = if normalise {
        mlx_rs::fast::rms_norm(last, None, 1e-6)?
    } else {
        last
    };
    let tail = input.matmul(weight)?;
    if rows == 0 {
        return Ok(tail);
    }
    let scale = gain.map(|g| g.index(..rows));
    let main = matrix(&x.index(..rows), weight, scale.as_ref())?;
    Ok(ops::concatenate(&[main, tail], 0)?)
}
