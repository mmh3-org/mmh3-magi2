pub(crate) mod int4;
mod layer;
mod moe;
mod routes;

use std::{io::Write, ops::Range, path::Path, time::Instant};

use anyhow::{Context, Result, ensure};
use mlx_rs::{
    Array, Dtype, fast, memory,
    ops::{self, indexing::IndexOp},
};

use crate::{
    clip::Plan,
    model::Model,
    shard::{self, Shard},
};
use int4::{Rotation, Weights};
use layer::{Layer, Sequence};

const BLOCK_ROWS: i32 = 2048;

type Kernel =
    std::cell::RefCell<Box<dyn FnMut(&[Array]) -> Result<Array, mlx_rs::error::Exception>>>;

fn pointwise(f: fn(&[Array]) -> Result<Array, mlx_rs::error::Exception>) -> Kernel {
    // Only the tile lengths change. Reuse MLX's compiled graph across full and partial tiles.
    let graph = move |inputs: &[Array]| f(inputs).map(|y| vec![y]);
    let mut run = mlx_rs::transforms::compile::compile(graph, true);
    std::cell::RefCell::new(Box::new(move |inputs| Ok(run(inputs)?.remove(0))))
}

fn row_blocks(count: i32, f: impl Fn(Range<i32>) -> Result<Array>) -> Result<Array> {
    let mut blocks = Vec::new();
    for start in (0..count).step_by(BLOCK_ROWS as usize) {
        let part = f(start..(start + BLOCK_ROWS).min(count))?;
        // Finish each tile before MLX can retain the full clip's float32 intermediates.
        part.eval()?;
        if count <= BLOCK_ROWS {
            return Ok(part);
        }
        blocks.push(part);
    }
    let result = ops::concatenate(&blocks, 0)?;
    result.eval()?;
    Ok(result)
}

struct State {
    video: Array,
    audio: Array,
    text: Array,
    first: Option<Array>,
}

impl State {
    fn read(path: &Path, plan: &Plan, model: &Model) -> Result<Self> {
        let input = Shard::open(path)?;
        let [t, h, w] = plan.video_grid;
        let [l, channels] = *input.shape("text")? else {
            anyhow::bail!("expected text [tokens, channels]")
        };
        ensure!(
            l <= plan.max_text_tokens && channels == model.arch.text,
            "expected up to {} text tokens of width {}",
            plan.max_text_tokens,
            model.arch.text
        );
        input.expect("video", shard::Dtype::F32, &[48, t, h, w])?;
        input.expect("audio", shard::Dtype::F32, &[plan.audio_tokens, 64])?;
        input.expect("text", shard::Dtype::F32, &[l, channels])?;
        let conditioned = input.keys().any(|k| k == "first_frame");
        if conditioned {
            input.expect("first_frame", shard::Dtype::F32, &[48, 1, h, w])?;
        }
        let weights = Weights {
            shard: &input,
            prefix: String::new(),
        };
        let as_rows = |key| -> Result<Array> {
            Ok(weights
                .float(key)?
                .reshape(&[48, -1])?
                .transpose()?
                .contiguous()?)
        };
        let mut state = Self {
            video: as_rows("video")?,
            audio: weights.float("audio")?,
            text: weights.float("text")?,
            first: conditioned.then(|| as_rows("first_frame")).transpose()?,
        };
        state.condition()?;
        Ok(state)
    }

    fn condition(&mut self) -> Result<()> {
        if let Some(first) = &self.first {
            let n = first.shape()[0];
            self.video = if n == self.video.shape()[0] {
                first.clone()
            } else {
                ops::concatenate(&[first, &self.video.index(n..)], 0)?
            };
        }
        Ok(())
    }

    fn advance(&mut self, v: &Array, a: &Array, dt: [f32; 2]) -> Result<()> {
        self.video = self.video.subtract(v.multiply(Array::from_f32(dt[0]))?)?;
        self.audio = self.audio.subtract(a.multiply(Array::from_f32(dt[1]))?)?;
        self.condition()?;
        for x in [&self.video, &self.audio] {
            ensure!(
                x.is_finite()?.all(false)?.item_exact::<bool>(),
                "non-finite latent after Euler update"
            );
        }
        Ok(())
    }

    fn write(&self, plan: &Plan, out: &mut impl Write) -> Result<()> {
        let [t, h, w] = plan.video_grid;
        let video = self.video.transpose()?.contiguous()?;
        let audio = self.audio.contiguous()?;
        shard::write_tensors(
            out,
            &[
                ("video", &[48, t, h, w], video.try_as_slice::<f32>()?),
                (
                    "audio",
                    &[plan.audio_tokens, 64],
                    audio.try_as_slice::<f32>()?,
                ),
            ],
        )
    }
}

fn time_channels(t: f32, count: i32) -> Result<Array> {
    let phase: [f32; 32] =
        std::array::from_fn(|i| (-(10000f32.ln()) * i as f32 / 32.).exp() * t * 1000.);
    let values = Array::from_slice(&phase, &[1, 32]);
    let embedding = ops::concatenate(&[values.cos()?, values.sin()?], 1)?;
    Ok(ops::broadcast_to(
        embedding.as_dtype(Dtype::Bfloat16)?,
        &[count, 64],
    )?)
}

fn embed(weights: &Weights, name: &str, x: &Array, t: f32, fixed: i32) -> Result<Array> {
    let key = format!("pre_adapter.{name}_embedder");
    let weight = weights.float(&format!("{key}.weight"))?;
    let bias = weights.float(&format!("{key}.bias"))?;
    let rows = x.shape()[0];
    let time = if fixed == 0 {
        time_channels(t, rows)?
    } else if fixed == rows {
        time_channels(0., rows)?
    } else {
        ops::concatenate(
            &[time_channels(0., fixed)?, time_channels(t, rows - fixed)?],
            0,
        )?
    };
    let matrix = weight.transpose()?;
    row_blocks(rows, |range| {
        let projected = x
            .index(range.clone())
            .matmul(&matrix)?
            .add(&bias)?
            .as_dtype(Dtype::Bfloat16)?;
        Ok(ops::concatenate(
            &[time.index(range), projected.index((.., 64..))],
            1,
        )?)
    })
}

fn velocity(weights: &Weights, name: &str, x: &Array) -> Result<Array> {
    let linear = weights
        .float(&format!("post_adapter.final_linear_{name}.weight"))?
        .transpose()?;
    row_blocks(x.shape()[0], |range| {
        Ok(fast::rms_norm(x.index(range).as_type::<f32>()?, None, 1e-6)?.matmul(&linear)?)
    })
}

fn denoise(model: &Model, plan: &Plan, state: &mut State) -> Result<()> {
    let seq = Sequence::new(plan, state.text.shape()[0], model.arch)?;
    let rotation = Rotation::new()?;
    let weights = Weights {
        shard: &model.adapters,
        prefix: String::new(),
    };
    let text = embed(&weights, "text", &state.text, 0., 0)?;
    let fixed = state.first.as_ref().map_or(0, |x| x.shape()[0]);
    for i in 0..plan.steps {
        let start = Instant::now();
        let now = plan.time(i);
        let next = plan.time(i + 1);
        let video = embed(&weights, "video", &state.video, now[0], fixed)?;
        let audio = embed(&weights, "audio", &state.audio, now[1], 0)?;
        let mut hidden = ops::concatenate(&[&video, &audio, &text], 0)?;
        hidden.eval()?;
        drop((video, audio));
        for (index, shard) in model.layers.iter().enumerate() {
            let layer = Layer {
                arch: model.arch,
                routed: model.arch.routed(index),
                seq: &seq,
                rotation: &rotation,
                batch: plan.experts_per_batch,
                weights: Weights {
                    shard,
                    prefix: format!("block.layers.{index}."),
                },
            };
            hidden = layer
                .run(hidden)
                .with_context(|| format!("step {}, layer {index}", i + 1))?;
            eprintln!(
                "step {}/{}  layer {}/{}  {:.1}s  MLX peak {:.2} GiB",
                i + 1,
                plan.steps,
                index + 1,
                model.layers.len(),
                start.elapsed().as_secs_f32(),
                memory::peak_memory()? as f64 / (1u64 << 30) as f64
            );
        }
        let [v, a, _] = seq.sizes;
        let dv = velocity(&weights, "video", &hidden.index(..v))?;
        let da = velocity(&weights, "audio", &hidden.index(v..v + a))?;
        state.advance(&dv, &da, [now[0] - next[0], now[1] - next[1]])?;
    }
    Ok(())
}

pub fn sample(model: &Model, plan: &Plan, input: &Path, out: &mut impl Write) -> Result<()> {
    let mut state = State::read(input, plan, model)?;
    let previous = memory::set_cache_limit(4 * 1024 * 1024 * 1024)?;
    let result = denoise(model, plan, &mut state).and_then(|()| state.write(plan, out));
    drop(state);
    memory::clear_cache()?;
    memory::set_cache_limit(previous)?;
    result
}
