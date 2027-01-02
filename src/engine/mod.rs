mod cache;
pub(crate) mod int4;
pub(crate) mod io_plan;
pub(crate) mod kernels;
mod layer;
mod moe;
#[allow(dead_code)]
pub(crate) mod nibble;
pub(crate) mod refiner;
pub(crate) mod refiner_grid;
mod routes;
pub(crate) mod tiles;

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
use int4::{RawSlotPool, Weights, has_magi2_experts};
use layer::{Layer, Sequence, Streams};

const BLOCK_ROWS: i32 = tiles::PROJECTION_ROWS as i32;

type Kernel =
    std::cell::RefCell<Box<dyn FnMut(&[Array]) -> Result<Array, mlx_rs::error::Exception>>>;

fn pointwise(f: fn(&[Array]) -> Result<Array, mlx_rs::error::Exception>) -> Kernel {
    // Only the tile lengths change. Reuse MLX's compiled graph across full and partial tiles.
    let graph = move |inputs: &[Array]| f(inputs).map(|y| vec![y]);
    let mut run = mlx_rs::transforms::compile::compile(graph, true);
    std::cell::RefCell::new(Box::new(move |inputs| Ok(run(inputs)?.remove(0))))
}

fn row_blocks(count: i32, f: impl Fn(Range<i32>) -> Result<Array>) -> Result<Array> {
    schedule_blocks(count, false, f)
}

fn schedule_blocks(
    count: i32,
    batch: bool,
    f: impl Fn(Range<i32>) -> Result<Array>,
) -> Result<Array> {
    let mut blocks = Vec::new();
    for start in (0..count).step_by(BLOCK_ROWS as usize) {
        let part = f(start..(start + BLOCK_ROWS).min(count))?;
        // Let MLX submit a 5-second clip's independent blocks together.
        // Bound the number of outstanding intermediates on longer sequences.
        if !batch || count > BLOCK_ROWS * 16 {
            part.eval()?;
        }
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
                "non-finite latent after sampler update"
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

fn relative_l1(a: &Array, b: &Array) -> Result<f32> {
    let num = a.subtract(b)?.abs()?.as_type::<f32>()?.sum(false)?;
    let den = b.abs()?.as_type::<f32>()?.sum(false)?;
    let ratio = num.divide(den.add(Array::from_f32(1e-6))?)?;
    Ok(ratio.item_exact::<f32>())
}

#[allow(clippy::too_many_arguments)]
fn run_layer(
    model: &Model,
    plan: &Plan,
    seq: &Sequence,
    caches: &mut [cache::LayerCache],
    pool: Option<&mut RawSlotPool>,
    step: (u16, Instant),
    index: usize,
    hidden: Streams,
) -> Result<Streams> {
    let (step_idx, start) = step;
    let mut layer = Layer {
        arch: model.arch,
        routed: model.arch.routed(index),
        seq,
        batch: plan.experts_per_batch,
        weights: Weights {
            shard: &model.layers[index],
            prefix: format!("block.layers.{index}."),
        },
        cache: &mut caches[index],
    };
    let out = layer
        .run(hidden, pool)
        .with_context(|| format!("step {}, layer {index}", step_idx + 1))?;
    eprintln!(
        "step {}/{}  layer {}/{}  {:.1}s  MLX peak {:.2} GiB",
        step_idx + 1,
        plan.steps,
        index + 1,
        model.layers.len(),
        start.elapsed().as_secs_f32(),
        memory::peak_memory()? as f64 / (1u64 << 30) as f64
    );
    Ok(out)
}

fn denoise(model: &Model, plan: &Plan, state: &mut State) -> Result<()> {
    let signed = model.encoding == crate::model::Encoding::Signed;
    let seq = Sequence::new(plan, state.text.shape()[0], model.arch, signed)?;
    let weights = Weights {
        shard: &model.adapters,
        prefix: String::new(),
    };
    let text = embed(&weights, "text", &state.text, 0., 0)?;
    let fixed = state.first.as_ref().map_or(0, |x| x.shape()[0]);
    // Pin dense weights in unified memory only when the user opts into RAM caching; keeping
    // them streamed avoids ~12.5 GiB of persistent MLX allocations and prevents VM compression.
    let streamable = !plan.mlx_experts && has_magi2_experts(model.arch);
    let cache_dense = plan.steps > 1 && plan.ram_cache_layers > 0;
    let mut pinned_routed = 0usize;
    let mut caches: Vec<cache::LayerCache> = (0..model.layers.len())
        .map(|idx| {
            let pin = if cache_dense
                && signed
                && streamable
                && model.arch.routed(idx)
                && pinned_routed < plan.ram_cache_layers
            {
                pinned_routed += 1;
                true
            } else {
                false
            };
            cache::LayerCache::new(cache_dense, pin)
        })
        .collect();
    let has_unpinned_routed =
        (0..model.layers.len()).any(|idx| model.arch.routed(idx) && !caches[idx].pin_moe);
    let mut slot_pool = if has_unpinned_routed && streamable {
        let cap = io_plan::pool_capacity(8, 4, 4).expect("valid slot pool capacity");
        Some(RawSlotPool::new(
            model.arch,
            plan.experts_per_batch,
            cap,
            model.encoding,
        )?)
    } else {
        None
    };

    let n_layers = model.layers.len();
    let outer = model.arch.outer;
    let can_cache = plan.step_cache > 0.0 && n_layers > 2 * outer;
    let mut cached_delta_pre: Option<Array> = None;
    let mut cached_mid_residual: Option<Array> = None;
    let mut accumulated_diff = 0.0f32;
    let mut consecutive_skips = 0u32;

    let mut previous_audio: Option<Array> = None;
    for i in 0..plan.steps {
        let start = Instant::now();
        let step = plan.step(i);
        let now = step.time;
        let video = embed(&weights, "video", &state.video, now[0], fixed)?;
        let audio = embed(&weights, "audio", &state.audio, now[1], 0)?;
        let mut hidden = Streams::new(ops::concatenate(&[&video, &audio, &text], 0)?);
        hidden.values().eval()?;
        drop((video, audio));

        if !can_cache {
            for index in 0..n_layers {
                hidden = run_layer(
                    model,
                    plan,
                    &seq,
                    &mut caches,
                    slot_pool.as_mut(),
                    (i, start),
                    index,
                    hidden,
                )?;
            }
        } else {
            let h_in = hidden.values().clone();
            for index in 0..outer {
                hidden = run_layer(
                    model,
                    plan,
                    &seq,
                    &mut caches,
                    slot_pool.as_mut(),
                    (i, start),
                    index,
                    hidden,
                )?;
            }
            let h_pre = hidden.values().clone();
            let delta_pre = h_pre.subtract(&h_in)?;
            delta_pre.eval()?;
            drop(h_in);

            let threshold_milli = (plan.step_cache * 1000.0).round() as u32;
            let mut hit = false;
            if let (Some(prev_delta), Some(mid_res)) = (&cached_delta_pre, &cached_mid_residual) {
                let rel = relative_l1(&delta_pre, prev_delta)?;
                accumulated_diff += rel;
                let acc_milli = (accumulated_diff * 1000.0).round() as u32;
                if io_plan::can_skip_step(i, plan.steps, threshold_milli, acc_milli)
                    && consecutive_skips < 2
                {
                    hit = true;
                    consecutive_skips += 1;
                    hidden = Streams::new(h_pre.add(mid_res)?);
                    hidden.values().eval()?;
                    eprintln!(
                        "step {}/{}  step-cache HIT (rel_l1={rel:.4}, acc={accumulated_diff:.4}, skip layers {}..{})  {:.1}s",
                        i + 1,
                        plan.steps,
                        outer + 1,
                        n_layers - outer,
                        start.elapsed().as_secs_f32()
                    );
                } else if i >= 2 && i + 2 < plan.steps {
                    eprintln!(
                        "step {}/{}  step-cache FULL (rel_l1={rel:.4}, acc={accumulated_diff:.4})",
                        i + 1,
                        plan.steps
                    );
                }
            }
            if !hit {
                for index in outer..n_layers - outer {
                    hidden = run_layer(
                        model,
                        plan,
                        &seq,
                        &mut caches,
                        slot_pool.as_mut(),
                        (i, start),
                        index,
                        hidden,
                    )?;
                }
                if i >= 1 {
                    let mid_res = hidden.values().subtract(&h_pre)?;
                    mid_res.eval()?;
                    cached_delta_pre = Some(delta_pre);
                    cached_mid_residual = Some(mid_res);
                    accumulated_diff = 0.0;
                    consecutive_skips = 0;
                }
            }
            drop(h_pre);
            for index in n_layers - outer..n_layers {
                hidden = run_layer(
                    model,
                    plan,
                    &seq,
                    &mut caches,
                    slot_pool.as_mut(),
                    (i, start),
                    index,
                    hidden,
                )?;
            }
        }

        let [v, a, _] = seq.sizes;
        let dv = velocity(&weights, "video", &hidden.values().index(..v))?;
        let da = velocity(&weights, "audio", &hidden.values().index(v..v + a))?;
        let audio = if let Some([current, old]) = step.audio_ab2 {
            let prev = previous_audio
                .as_ref()
                .context("missing previous audio velocity")?;
            da.multiply(Array::from_f32(current))?
                .add(prev.multiply(Array::from_f32(old))?)?
        } else {
            da.clone()
        };
        state.advance(&dv, &audio, step.delta)?;
        if plan.fast {
            previous_audio = Some(da);
        }
    }
    Ok(())
}

pub fn sample(model: &Model, plan: &Plan, input: &Path, out: &mut impl Write) -> Result<()> {
    plan.validate_encoding(model.encoding)?;
    let mut state = State::read(input, plan, model)?;
    let previous = memory::set_cache_limit(4 * 1024 * 1024 * 1024)?;
    let result = denoise(model, plan, &mut state).and_then(|()| state.write(plan, out));
    drop(state);
    memory::clear_cache()?;
    memory::set_cache_limit(previous)?;
    result
}
