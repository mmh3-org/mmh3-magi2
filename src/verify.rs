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

fn check_expert(shard: &Shard) -> Result<f64> {
    let weights = Weights {
        shard,
        prefix: String::new(),
    };
    let x = weights.float("input")?.as_dtype(Dtype::Bfloat16)?;
    let up = weights.raw_matrix("W_gate_up", 0..1)?;
    let down = weights.raw_matrix("W_down", 0..1)?;
    let local = vec![0u32; 17];
    let verified = engine::tiles::plan_tiles(&local, 1, 64);
    let tile_words = engine::tiles::pack_tile_words(&verified);
    let tiles = Array::from_slice(&tile_words, &[verified.len() as i32, 3]);
    let (x_i8, x_sc) = engine::kernels::fused_convrot_blk256_i8(&x)?;
    let act = engine::kernels::mpp_w4a8_blk_moe_gate_up_swiglu(
        &x_i8, &x_sc, &up.codes, &up.scales, &tiles,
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

pub fn run(expert_shard: Option<&Path>, pipeline: bool) -> Result<Report> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut command = python_tool("reference.py");
    if let Some(shard) = expert_shard {
        command.env("MAGI2_EXPERT_SHARD", shard);
    } else {
        command.env_remove("MAGI2_EXPERT_SHARD");
    }
    let status = command
        .arg(root)
        .status()
        .context("starting the pinned PyTorch reference")?;
    ensure!(status.success(), "PyTorch reference failed ({status})");
    let expert_relative_l2 = expert_shard
        .map(|_| check_expert(&Shard::open(&root.join("expert.safetensors"))?))
        .transpose()?;
    let mut errors = BTreeMap::new();
    let model = Model::open(root, SMALL)?;
    let mut request = Request {
        width: 64,
        height: 64,
        seconds: 0.4,
        fps: 12.5,
        steps: 2,
        fast: false,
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
                let label = format!("{mode}{suffix}/{key}/batch-{batch}");
                let error = compare(&label, &values, &expected.floats(key, 0..n)?, &noise, 0.025)?;
                errors.insert(label, error);
            }
        }
    }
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
