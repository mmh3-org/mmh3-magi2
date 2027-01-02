use super::{
    Array, Dtype, MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput,
    Result, TemplateArg, ensure,
};

const THREADS: i32 = 512;
const HEADER: &str = r#"
template <uint Slots>
inline float stream_rms(const thread bfloat4 (&values)[Slots], uint tid, threadgroup float* partials) {
    // A thread owns two of MLX's 1,024 partial sums. Keep their terms
    // separate and restore their original SIMD groups before the final sum.
    float sums[2] = {0, 0};
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < Slots; ++j) {
        const float4 v = float4(values[j]);
        _Pragma("clang loop unroll(full)") for (uint k = 0; k < 4; ++k)
            sums[j & 1] += v[k] * v[k];
    }
    const uint lane = tid & 31u;
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < 2; ++j) {
        const float sum = simd_sum(sums[j]);
        if (lane == 0) partials[j * 16 + tid / 32] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return metal::precise::rsqrt(simd_sum(partials[lane]) / float(2048 * Slots) + 1e-6f);
}
"#;

const MERGE: &str = r#"
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint group = VIDEO == 0 ? 0 : uint(row >= uint(VIDEO)) + uint(row >= uint(AV));
    const float4 coeff = float4(((const device bfloat4*)pre)[row]);
    const device bfloat4* src = (const device bfloat4*)x + size_t(row) * 6144;
    bfloat4 values[3];
    threadgroup float partials[32];
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < 3; ++j) {
        const device bfloat4* p = src + tid + j * 512;
        const float4 mix = float4(p[0]) * coeff.x + float4(p[1536]) * coeff.y
                         + float4(p[3072]) * coeff.z + float4(p[4608]) * coeff.w;
        values[j] = bfloat4(mix);
    }
    const float norm = stream_rms<3>(values, tid, partials);
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < 3; ++j) {
        const uint i = tid + j * 512;
        const float4 w = ((const device float4*)weight)[group * 1536 + i];
        ((device bfloat4*)out)[size_t(row) * 1536 + i] = bfloat4((float4(values[j]) * norm) * w);
    }
"#;

const UPDATE: &str = r#"
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const size_t base = size_t(row) * 6144;
    const float4 coeff = float4(((const device bfloat4*)post)[row]);
    bfloat4 values[12];
    threadgroup float partials[32];
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < 3; ++j) {
        const uint i = tid + j * 512;
        const device bfloat4* p = (const device bfloat4*)x + base + i;
        const float4 a = float4(p[0]), b = float4(p[1536]), c = float4(p[3072]), d = float4(p[4608]);
        const float4 v = float4(((const device bfloat4*)branch)[size_t(row) * 1536 + i]);
        _Pragma("clang loop unroll(full)") for (uint s = 0; s < 4; ++s) {
            const float4 w = float4(((const device bfloat4*)mat)[size_t(row) * 4 + s]);
            const bfloat4 y = bfloat4(a * w.x + b * w.y + c * w.z + d * w.w + v * coeff[s]);
            ((device bfloat4*)out)[base + i + s * 1536] = y;
            values[s * 3 + j] = y;
        }
    }
    const float norm = stream_rms<12>(values, tid, partials);
    if (tid == 0) gain[row] = norm;
"#;

fn options() -> MetalKernelOptions {
    MetalKernelOptions {
        header: HEADER.into(),
        ensure_row_contiguous: true,
        atomic_outputs: false,
    }
}

thread_local! {
    static MIX_NORM: MetalKernel = MetalKernel::new(
        "magi2_mix_norm", &["x", "pre", "weight"], &["out"], MERGE, options(),
    ).expect("MAGI-2 residual merge");
    static UPDATE_NORM: MetalKernel = MetalKernel::new(
        "magi2_update_norm", &["x", "mat", "branch", "post"], &["out", "gain"], UPDATE, options(),
    ).expect("MAGI-2 residual update");
}

fn rows(x: &Array, coefficients: &Array) -> Result<i32> {
    let [rows, 4, 6144] = *x.shape() else {
        anyhow::bail!("expected four MAGI-2 residual streams")
    };
    ensure!(rows > 0 && coefficients.shape() == [rows, 4]);
    ensure!(x.dtype() == Dtype::Bfloat16 && coefficients.dtype() == Dtype::Bfloat16);
    Ok(rows)
}

pub(in crate::engine) fn merge(
    x: &Array,
    pre: &Array,
    weight: &Array,
    [video, audio, text]: [i32; 3],
) -> Result<Array> {
    let n = rows(x, pre)?;
    ensure!(video > 0 && audio >= 0 && text >= 0);
    ensure!(i64::from(video) + i64::from(audio) + i64::from(text) == i64::from(n));
    ensure!(weight.dtype() == Dtype::Float32);
    let (v, av) = match weight.shape() {
        [1, 6144] => (0, 0),
        [3, 6144] => (video, video + audio),
        _ => anyhow::bail!("expected one shared or three modality-specific normalisation weights"),
    };
    let mut result = MIX_NORM.with(|kernel| unsafe {
        kernel.apply(
            &[x, pre, weight],
            &[MetalKernelOutput {
                shape: vec![n, 6144],
                dtype: Dtype::Bfloat16,
            }],
            (THREADS, n, 1),
            (THREADS, 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![
                    ("VIDEO".into(), TemplateArg::Int(v)),
                    ("AV".into(), TemplateArg::Int(av)),
                ],
                ..Default::default()
            },
        )
    })?;
    Ok(result.remove(0))
}

pub(in crate::engine) fn update(
    x: &Array,
    mat: &Array,
    branch: &Array,
    post: &Array,
) -> Result<(Array, Array)> {
    let n = rows(x, post)?;
    ensure!(mat.shape() == [n, 4, 4] && branch.shape() == [n, 6144]);
    ensure!(mat.dtype() == Dtype::Bfloat16 && branch.dtype() == Dtype::Bfloat16);
    let result = UPDATE_NORM.with(|kernel| unsafe {
        kernel.apply(
            &[x, mat, branch, post],
            &[
                MetalKernelOutput {
                    shape: vec![n, 24576],
                    dtype: Dtype::Bfloat16,
                },
                MetalKernelOutput {
                    shape: vec![n, 1],
                    dtype: Dtype::Float32,
                },
            ],
            (THREADS, n, 1),
            (THREADS, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    let [values, gain] = result
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected updated streams and RMS gain"))?;
    Ok((values, gain))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::kernels::{
        branch_rms, fused_merge_streams, fused_update_streams, projections, stream_gain,
        tests::{exact, fixture},
    };
    use mlx_rs::ops::{self, indexing::IndexOp};

    #[test]
    #[ignore = "uses the local Metal device"]
    fn residual_outputs_match_separate_rounded_reductions() -> Result<()> {
        let samples = |shape: &[i32], seed| fixture(shape, seed).as_dtype(Dtype::Bfloat16);
        let x = samples(&[37, 4, 6144], 31)?;
        let pre = samples(&[37, 4], 32)?;
        let post = samples(&[37, 4], 33)?;
        let mat = samples(&[37, 4, 4], 34)?;
        let branch = samples(&[37, 6144], 35)?;
        let weights = fixture(&[3, 6144], 36);

        let mix = fused_merge_streams(&x, &pre)?;
        let expected = branch_rms(&mix, &weights.index(0))?;
        exact(
            &merge(&x, &pre, &weights.index(..1), [7, 1, 29])?,
            &expected,
        )?;
        let parts = [
            branch_rms(&mix.index(..7), &weights.index(0))?,
            branch_rms(&mix.index(7..8), &weights.index(1))?,
            branch_rms(&mix.index(8..), &weights.index(2))?,
        ];
        exact(
            &merge(&x, &pre, &weights, [7, 1, 29])?,
            &ops::concatenate(&parts, 0)?,
        )?;

        let expected = fused_update_streams(&x, &mat, &branch, &post)?.reshape(&[37, 24576])?;
        let (values, gain) = update(&x, &mat, &branch, &post)?;
        exact(&values, &expected)?;
        exact(&gain, &stream_gain(&expected)?)?;
        let w = fixture(&[24, 24576], 37).transpose()?;
        for r in [0..7, 7..8, 8..37, 0..37] {
            let raw = values.index(r.clone());
            exact(
                &projections::gate(&raw, &w, true, Some(&gain.index(r)))?,
                &projections::gate(&raw, &w, true, None)?,
            )?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn residual_dispatch_rejects_invalid_views() -> Result<()> {
        let x = fixture(&[5, 4, 6144], 41).as_dtype(Dtype::Bfloat16)?;
        let coeff = fixture(&[5, 4], 42).as_dtype(Dtype::Bfloat16)?;
        let w = fixture(&[3, 6144], 43);
        for sizes in [[3, 1, 0], [0, 3, 2], [5, -1, 1], [i32::MAX, 1, 5]] {
            assert!(merge(&x, &coeff, &w, sizes).is_err());
        }
        assert!(merge(&x, &coeff, &w.index(..2), [3, 1, 1]).is_err());
        assert!(merge(&x, &coeff.index(1..), &w, [3, 1, 1]).is_err());
        let matrix = fixture(&[5, 4, 4], 44).as_dtype(Dtype::Bfloat16)?;
        assert!(update(&x, &matrix.index(..4), &x.index((.., 0)), &coeff).is_err());
        assert!(update(&x, &matrix, &w, &coeff).is_err());
        let raw = x.reshape(&[5, 24576])?;
        let projection = fixture(&[24, 24576], 45).transpose()?;
        let gain = stream_gain(&raw)?;
        assert!(projections::gate(&raw, &projection, true, Some(&gain.index(..4))).is_err());
        assert!(
            projections::gate(
                &raw,
                &projection,
                true,
                Some(&gain.as_dtype(Dtype::Bfloat16)?)
            )
            .is_err()
        );
        Ok(())
    }
}
