use std::{collections::BTreeMap, path::Path};

use anyhow::{Context, Result, ensure};
use mlx_rs::{Array, Dtype};
use serde::Serialize;

use crate::{
    clip::Request,
    engine::{self, int4::Weights},
    model::{Architecture, Model},
    run::python_tool,
    shard::Shard,
};

const SMALL: Architecture = Architecture {
    layers: 3,
    outer: 1,
    hidden: 256,
    text: 32,
    query_heads: 4,
    kv_heads: 2,
    head_dim: 128,
    dense: 512,
    heads: 2,
    experts: 8,
    top_k: 2,
    expert_dim: 256,
    expert_hidden: 512,
};

#[derive(Serialize)]
pub struct Report {
    update_relative_l2: BTreeMap<String, f64>,
    expert_relative_l2: Option<f64>,
    pipeline_checked: bool,
}

fn compare(
    label: &str,
    actual: &[f32],
    expected: &[f32],
    baseline: &[f32],
    limit: f64,
) -> Result<f64> {
    ensure!(
        actual.len() == expected.len() && expected.len() == baseline.len(),
        "shape mismatch for {label}"
    );
    let squared_distance = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x - y).powi(2))
            .sum()
    };
    // Compare the denoising update itself so the initial noise cannot hide a bad step.
    let relative =
        (squared_distance(actual, expected) / squared_distance(expected, baseline)).sqrt();
    ensure!(
        relative < limit,
        "{label} relative L2 error {relative} exceeds {limit}"
    );
    Ok(relative)
}

fn check_bf16_bits(key: &str, actual: &Array, reference: &Array) -> Result<()> {
    ensure!(
        actual.dtype() == Dtype::Bfloat16 && reference.dtype() == Dtype::Bfloat16,
        "{key} expected BF16"
    );
    ensure!(
        actual.size() == reference.size() && actual.shape().last() == reference.shape().last(),
        "{key} shape mismatch"
    );
    let a = actual.view::<u16>()?.contiguous()?;
    let b = reference.view::<u16>()?.contiguous()?;
    let mismatches = a
        .try_as_slice::<u16>()?
        .iter()
        .zip(b.try_as_slice::<u16>()?)
        .filter(|(x, y)| x != y)
        .count();
    ensure!(
        mismatches == 0,
        "{key} differs at {mismatches} of {} BF16 values",
        a.size()
    );
    Ok(())
}

fn check_expert_output(
    key: &str,
    actual: &Array,
    reference: &Array,
    live: i32,
    padded: i32,
) -> Result<()> {
    use mlx_rs::ops::indexing::IndexOp;
    ensure!(actual.shape()[0] == padded, "{key} output height");
    if padded > live {
        let tail = actual.index(live..).view::<u16>()?.contiguous()?;
        ensure!(
            tail.try_as_slice::<u16>()?.iter().all(|v| *v == 0),
            "{key} non-zero padding"
        );
    }
    check_bf16_bits(key, &actual.index(..live), reference)
}

fn check_exact_expert(weights: &Weights<'_>, x: &Array) -> Result<()> {
    use engine::int4::{Rotation, swiglu};
    use engine::kernels::{ExpertProjection, ExpertWindow};
    let rotation = Rotation::new()?;
    let x = rotation.apply(x)?;
    use crate::model::Encoding;
    let codebook = weights.shard.contains("W_gate_up.weight_codebook");
    let encoding = if codebook {
        Encoding::Codebook
    } else {
        Encoding::Signed
    };
    let pool = engine::int4::RawSlotPool::verification(weights, encoding)?;
    let bank = pool.get(0);
    let tables = codebook.then(|| weights.expert_tables()).transpose()?;
    let window = ExpertWindow::new(bank, tables.as_ref(), 1)?;
    // One and two tiles put the tile list in MLX's constant address space.
    let counts: &[u32] = if codebook {
        &[
            1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 65, 145, 511, 512, 513, 1023, 1024, 1025,
        ]
    } else {
        &[17, 32, 33, 65, 145, 511, 512, 513, 1023, 1024, 1025]
    };
    for &count in counts {
        let tokens: Vec<u32> = (0..count).map(|r| (r * 7 + 3) % 17).collect();
        let local = vec![0u32; tokens.len()];
        let plan = engine::tiles::plan_tiles(&local, 1, engine::kernels::CONVROT_TILE_ROWS);
        let tiles = Array::from_slice(
            &engine::tiles::pack_tile_words(&plan),
            &[plan.len() as i32, 3],
        );
        let ids = Array::from_slice(&local, &[local.len() as i32]);
        let rows = Array::from_slice(&tokens, &[tokens.len() as i32]);
        let mut reference = x.take_axis(&rows, 0)?.expand_dims(1)?;
        let project = |mode| window.project_padded(&x, &tiles, &rows, mode);
        let live = count as i32;
        let padded = engine::io_plan::convrot_rows(live);
        let pair = weights
            .matrix("W_gate_up", 0..1)?
            .forward(&reference, Some(&ids))?;
        reference = swiglu(&pair)?;
        check_expert_output(
            "gate",
            &project(ExpertProjection::Gate)?,
            &reference,
            live,
            padded,
        )?;
        reference = rotation.apply(&reference)?;
        check_expert_output(
            "rotated gate",
            &project(ExpertProjection::RotatedGate)?,
            &reference,
            live,
            padded,
        )?;
        reference = weights
            .matrix("W_down", 0..1)?
            .forward(&reference, Some(&ids))?;
        check_expert_output(
            "down",
            &project(ExpertProjection::Down)?,
            &reference,
            live,
            padded,
        )?;
    }
    Ok(())
}

fn check_expert(shard: &Shard) -> Result<f64> {
    let weights = Weights {
        shard,
        prefix: String::new(),
    };
    let x = weights.float("input")?.as_dtype(Dtype::Bfloat16)?;
    if shard.contains("W_gate_up.weight_codebook") {
        check_exact_expert(&weights, &x)?;
        use mlx_rs::ops::indexing::IndexOp;
        let rotation = engine::int4::Rotation::new()?;
        let ids = Array::from_slice(&[0u32; 17], &[17]);
        let mut values = x.expand_dims(1)?;
        for key in ["W_gate_up", "W_down"] {
            let matrix = weights.matrix(key, 0..1)?;
            let engine::int4::Int4::Codebook(expanded) = &matrix else {
                anyhow::bail!("expected a codebook bank");
            };
            let got = expanded
                .index(0)
                .transpose()?
                .as_type::<f32>()?
                .contiguous()?;
            let expected = weights.float(&format!("{key}.expanded"))?;
            ensure!(
                got.shape() == expected.shape()
                    && got
                        .try_as_slice::<f32>()?
                        .iter()
                        .zip(expected.try_as_slice::<f32>()?)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{key} does not match the reference codebook weights"
            );
            values = matrix.forward(&rotation.apply(&values)?, Some(&ids))?;
            if key == "W_gate_up" {
                values = engine::int4::swiglu(&values)?;
            }
        }
        let actual = values.as_type::<f32>()?.contiguous()?;
        let expected = shard.floats("expected", 0..17)?;
        return compare(
            "codebook expert",
            actual.try_as_slice::<f32>()?,
            &expected,
            &vec![0.; expected.len()],
            0.01,
        );
    }
    check_exact_expert(&weights, &x)?;
    let up = weights.raw_matrix("W_gate_up", 0..1)?;
    let down = weights.raw_matrix("W_down", 0..1)?;
    let local = vec![0u32; 17];
    let tokens: Vec<u32> = (0..17).collect();
    let verified = engine::tiles::plan_tiles(&local, 1, engine::kernels::W4A8_TILE_ROWS);
    let tile_words = engine::tiles::pack_tile_words(&verified);
    let tiles = Array::from_slice(&tile_words, &[verified.len() as i32, 3]);
    let rows = Array::from_slice(&tokens, &[17]);
    let (x_i8, x_sc) = engine::kernels::fused_convrot_blk256_i8(&x)?;
    let act = engine::kernels::mpp_w4a8_blk_moe_gate_up_swiglu(
        &x_i8, &x_sc, &up.codes, &up.scales, &tiles, &rows, 17,
    )?;
    let (h_i8, h_sc) = engine::kernels::fused_convrot_blk256_i8(&act)?;
    let y =
        engine::kernels::mpp_w4a8_blk_moe_down(&h_i8, &h_sc, &down.codes, &down.scales, &tiles)?
            .as_type::<f32>()?
            .contiguous()?;
    let expected = shard.floats("expected", 0..17)?;
    compare(
        "expert",
        y.try_as_slice::<f32>()?,
        &expected,
        &vec![0.; expected.len()],
        0.01,
    )
}

fn check_sampler(
    errors: &mut BTreeMap<String, f64>,
    expert_shard: Option<&Path>,
    codebook: bool,
) -> Result<Option<f64>> {
    let tmp = crate::run::private_dir(&std::env::temp_dir())?;
    let root = tmp.path();
    let mut command = python_tool("reference.py");
    if let Some(shard) = expert_shard {
        crate::model::MAGI2.validate_layer(&Shard::open(shard)?, 2)?;
        command.env("MAGI2_EXPERT_SHARD", shard);
    } else {
        command.env_remove("MAGI2_EXPERT_SHARD");
    }
    command.arg(root);
    if codebook {
        command.arg("--codebook");
    }
    let status = command
        .status()
        .context("starting the pinned PyTorch reference")?;
    ensure!(status.success(), "PyTorch reference failed ({status})");
    let expert_relative_l2 = expert_shard
        .map(|_| check_expert(&Shard::open(&root.join("expert.safetensors"))?))
        .transpose()?;
    let model = Model::open(root, SMALL)?;
    ensure!(
        codebook == (model.encoding == crate::model::Encoding::Codebook),
        "unexpected sampler fixture encoding"
    );
    let prefix = if codebook { "codebook/" } else { "" };
    let mut request = Request {
        width: 64,
        height: 64,
        seconds: 0.4,
        fps: 12.5,
        steps: 2,
        fast: false,
        w4a8: false,
        mlx_experts: false,
        experts_per_batch: 3,
        ram_cache_layers: 0,
        step_cache: 0.0,
    };
    for mode in ["text", "image"] {
        let input = root.join(format!("{mode}-input.safetensors"));
        let initial = Shard::open(&input)?;
        for (fast, batch) in [(false, 1), (false, 3), (false, 8), (true, 3)] {
            request.fast = fast;
            request.experts_per_batch = batch;
            let plan = request.plan()?;
            let suffix = if fast { "-fast" } else { "" };
            let expected =
                Shard::open(&root.join(format!("{mode}{suffix}-reference.safetensors")))?;
            let mut output = tempfile::NamedTempFile::new_in(root)?;
            engine::sample(&model, &plan, &input, &mut output)?;
            let actual = Shard::open(output.path())?;
            for key in ["video", "audio"] {
                ensure!(
                    actual.shape(key)? == expected.shape(key)?,
                    "incorrect {key} shape"
                );
                let n = actual.shape(key)?[0];
                let mut noise = initial.floats(key, 0..n)?;
                let values = actual.floats(key, 0..n)?;
                if mode == "image" && key == "video" {
                    let first = initial.floats("first_frame", 0..n)?;
                    for ((v, x), f) in values
                        .chunks(32)
                        .zip(noise.chunks_mut(32))
                        .zip(first.chunks(16))
                    {
                        ensure!(&v[..16] == f, "first frame changed");
                        x[..16].copy_from_slice(f);
                    }
                }
                let label = format!("{prefix}{mode}{suffix}/{key}/batch-{batch}");
                let error = compare(&label, &values, &expected.floats(key, 0..n)?, &noise, 0.025)?;
                errors.insert(label, error);
            }
        }
    }
    Ok(expert_relative_l2)
}

pub fn run(expert_shard: Option<&Path>, pipeline: bool) -> Result<Report> {
    let mut errors = BTreeMap::new();
    let expert_relative_l2 = check_sampler(&mut errors, expert_shard, false)?;
    check_sampler(&mut errors, None, true)?;
    if pipeline {
        let status = python_tool("test_pipeline.py")
            .arg(std::env::current_exe()?)
            .env("HF_HUB_OFFLINE", "1")
            .env("OMP_NUM_THREADS", "2")
            .env("TOKENIZERS_PARALLELISM", "false")
            .status()
            .context("starting the offline MP4 check")?;
        ensure!(status.success(), "synthetic MP4 check failed ({status})");
    }
    Ok(Report {
        update_relative_l2: errors,
        expert_relative_l2,
        pipeline_checked: pipeline,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_no_op_cannot_pass_on_the_strength_of_the_input_noise() {
        assert!(compare("noise", &[10_000.], &[10_001.], &[10_000.], 0.025).is_err());
        assert!(compare("NaN", &[f32::NAN], &[1.], &[0.], 0.025).is_err());
        assert!(compare("match", &[1.], &[1.], &[0.], 0.025).is_ok());
    }
}
