use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use mlx_rs::{
    Array, Dtype, fast, memory,
    ops::{self, indexing::IndexOp},
};

use super::{
    kernels::fused_interleaved_swiglu,
    refiner_grid::{invert_permutation, refiner_voxel_count},
};
use crate::shard::{self, Shard};

const MAX_REFINER_VOXELS: usize = 132_000;
const REFINER_DEPTH: usize = 30;
const REFINER_STRENGTH: f32 = 0.838_910_4;
const REFINER_SHIFT: f64 = 5.0;
const REFINER_TRAIN_STEPS: usize = 1000;

type Weights = HashMap<String, Array>;

pub(crate) fn temporal_size(frames: usize) -> Result<usize> {
    frames
        .checked_sub(1)
        .and_then(|n| frames.checked_add(n))
        .context("invalid temporal grid for refinement")
}

pub(crate) fn validate_grid([t, h, w]: [usize; 3]) -> Result<()> {
    refiner_voxel_count(t, h, w, MAX_REFINER_VOXELS)
        .context("Refiner grid exceeds the supported voxel budget")?;
    Ok(())
}

fn files(dir: &Path) -> impl Iterator<Item = PathBuf> + '_ {
    (1..=3).map(move |i| dir.join(format!("model-{i:05}-of-00003.safetensors")))
}

fn layout(mut expect: impl FnMut(&str, shard::Dtype, &[usize]) -> Result<()>) -> Result<()> {
    use shard::Dtype::{BF16, F32};
    expect("pre_adapter.rope.bands", F32, &[16])?;
    for (name, width) in [("video", 48), ("text", 5120)] {
        expect(
            &format!("pre_adapter.{name}_embedder.weight"),
            F32,
            &[4096, width],
        )?;
        expect(&format!("pre_adapter.{name}_embedder.bias"), F32, &[4096])?;
    }
    expect("post_adapter.final_norm_video.weight", F32, &[4096])?;
    expect("post_adapter.final_linear_video.weight", F32, &[48, 4096])?;
    for layer in 0..REFINER_DEPTH {
        let groups = if grouped(layer) { 3 } else { 1 };
        let mut weight = |name: &str, dtype, shape: &[usize]| {
            expect(&format!("block.layers.{layer}.{name}.weight"), dtype, shape)
        };
        for (name, n) in [
            ("attention.pre_norm", 4096),
            ("mlp.pre_norm", 4096),
            ("attention.k_norm", 128),
            ("attention.q_norm", 128),
        ] {
            weight(name, F32, &[groups * n])?;
        }
        for (name, rows, columns) in [
            ("attention.linear_qkv", 6144, 4096),
            ("attention.linear_g", 32, 4096),
            ("attention.linear_proj", 4096, 4096),
            ("mlp.up_gate_proj", 21840, 4096),
            ("mlp.down_proj", 4096, 10920),
        ] {
            weight(name, BF16, &[groups * rows, columns])?;
        }
    }
    Ok(())
}

fn grouped(layer: usize) -> bool {
    !(2..REFINER_DEPTH - 2).contains(&layer)
}

pub(crate) fn check_model(dir: &Path) -> Result<()> {
    let shards = files(dir)
        .map(|p| Shard::open(&p))
        .collect::<Result<Vec<_>>>()?;
    layout(|name, ty, shape| {
        let mut matches = shards.iter().filter(|s| s.contains(name));
        let shard = matches
            .next()
            .with_context(|| format!("missing Refiner tensor {name}"))?;
        ensure!(matches.next().is_none(), "duplicate Refiner tensor {name}");
        shard.expect(name, ty, shape)
    })
}

fn load_weights(dir: &Path) -> Result<Weights> {
    let mut weights = Weights::new();
    for file in files(dir) {
        let tensors = Array::load_safetensors(&file)
            .with_context(|| format!("loading Refiner shard {}", file.display()))?;
        for (k, v) in tensors {
            ensure!(weights.insert(k, v).is_none(), "duplicate Refiner tensor");
        }
    }
    layout(|name, ty, shape| {
        let array = weights
            .get(name)
            .with_context(|| format!("missing Refiner tensor {name}"))?;
        let expected = match ty {
            shard::Dtype::F32 => Dtype::Float32,
            shard::Dtype::BF16 => Dtype::Bfloat16,
            _ => anyhow::bail!("invalid weight type for {name}"),
        };
        ensure!(
            array.dtype() == expected
                && array
                    .shape()
                    .iter()
                    .map(|&x| x as usize)
                    .eq(shape.iter().copied()),
            "unexpected shape or dtype for {name}"
        );
        Ok(())
    })?;
    Ok(weights)
}

fn read_text(shard: &Shard, key: &str) -> Result<Array> {
    let &[tokens, 5120] = shard.shape(key)? else {
        anyhow::bail!("expected {key} text features [L, 5120]")
    };
    ensure!((1..=7000).contains(&tokens), "invalid {key} text length");
    let data = shard.floats(key, 0..tokens)?;
    Ok(Array::from_slice(&data, &[tokens as i32, 5120]))
}

struct Grid {
    order: Array,
    inverse: Array,
    sin: Array,
    cos: Array,
    video: i32,
    text: i32,
    grid: [i32; 3],
    regions: Vec<(i32, i32, Array)>,
}

impl Grid {
    fn new(grid: [i32; 3], text: i32, bands: &Array, batch: usize) -> Result<Self> {
        let [t, h, w] = grid;
        let video_u = refiner_voxel_count(t as usize, h as usize, w as usize, MAX_REFINER_VOXELS)
            .context("Refiner latent grid exceeds supported voxel budget")?;
        let video = video_u as i32;
        let mut blocks = Vec::new();
        let [nt, nh, nw] = [(t + 7) / 8, (h + 3) / 4, (w + 3) / 4];
        for a in 0..nt {
            for b in 0..nh {
                for c in 0..nw {
                    let mut block = Vec::new();
                    for i in a * 8..t.min(a * 8 + 8) {
                        for j in b * 4..h.min(b * 4 + 4) {
                            for k in c * 4..w.min(c * 4 + 4) {
                                block.push(((i * h + j) * w + k) as u32);
                            }
                        }
                    }
                    blocks.push(block);
                }
            }
        }
        let mut groups = BTreeMap::<(i32, i32), Vec<(usize, Vec<usize>)>>::new();
        for a in 0..nt {
            for b in 0..nh {
                for c in 0..nw {
                    let id = ((a * nh + b) * nw + c) as usize;
                    let mut around = Vec::new();
                    for i in (a - 2).max(0)..nt.min(a + 3) {
                        for j in (b - 2).max(0)..nh.min(b + 3) {
                            for k in (c - 2).max(0)..nw.min(c + 3) {
                                around.push(((i * nh + j) * nw + k) as usize);
                            }
                        }
                    }
                    let kv = around.iter().map(|&i| blocks[i].len() as i32).sum::<i32>() + text;
                    groups
                        .entry((blocks[id].len() as i32, kv))
                        .or_default()
                        .push((id, around));
                }
            }
        }
        let mut offsets = vec![0i32; blocks.len()];
        let mut order: Vec<u32> = Vec::with_capacity(video_u);
        for group in groups.values() {
            for (id, _) in group {
                offsets[*id] = order.len() as i32;
                order.extend_from_slice(&blocks[*id]);
            }
        }
        ensure!(order.len() == video_u, "window grid size mismatch");
        let inverse = invert_permutation(&order).context("window grid is not a bijection")?;
        let mut coords = Vec::with_capacity(((video + text) * 3) as usize);
        for &j in &order {
            let ji = j as i32;
            coords.extend_from_slice(&[
                (ji / (h * w)) as f32,
                (ji / w % h) as f32 - (h - 1) as f32 * 0.5,
                (ji % w) as f32 - (w - 1) as f32 * 0.5,
            ]);
        }
        coords.resize(((video + text) * 3) as usize, 0.0f32);
        if text == 1 {
            coords[(video * 3) as usize] = -1.0;
        }
        let angles = Array::from_slice(&coords, &[video + text, 3, 1])
            .multiply(bands)?
            .reshape(&[-1, 1, 48])?;
        let sin = angles.sin()?;
        let cos = angles.cos()?;
        sin.eval()?;
        cos.eval()?;

        let mut regions = Vec::new();
        let mut at = 0i32;
        for ((q, kv), group) in &groups {
            for chunk in group.chunks(batch) {
                let n = chunk.len() as i32;
                let entries = n
                    .checked_mul(*kv)
                    .filter(|&len| len <= i32::MAX / 1024)
                    .context("Refiner attention batch is too large")?;
                let mut rows = Vec::with_capacity(entries as usize);
                for (_, around) in chunk {
                    for &id in around {
                        rows.extend(offsets[id]..offsets[id] + blocks[id].len() as i32);
                    }
                    rows.extend(video..video + text);
                }
                ensure!(rows.len() == (n * kv) as usize);
                let ids = Array::from_slice(&rows, &[n, *kv]);
                regions.push((at, *q, ids));
                at += n * q;
            }
        }
        ensure!(at == video);
        let order_i32: Vec<i32> = order.into_iter().map(|v| v as i32).collect();
        let inverse_i32: Vec<i32> = inverse.into_iter().map(|v| v as i32).collect();
        Ok(Self {
            order: Array::from_slice(&order_i32, &[video]),
            inverse: Array::from_slice(&inverse_i32, &[video]),
            sin,
            cos,
            video,
            text,
            grid,
            regions,
        })
    }

    fn rope(&self, x: &Array, start: i32, stop: i32) -> Result<Array> {
        let a = x.index((.., .., ..48));
        let b = x.index((.., .., 48..96));
        let sin = self.sin.index(start..stop);
        let cos = self.cos.index(start..stop);
        let left = a.multiply(&cos)?.subtract(b.multiply(&sin)?)?;
        let right = b.multiply(&cos)?.add(a.multiply(&sin)?)?;
        Ok(
            ops::concatenate(&[left, right, x.index((.., .., 96..))], -1)?
                .as_dtype(Dtype::Bfloat16)?,
        )
    }

    fn attend(&self, q: &Array, k: &Array, v: &Array) -> Result<Array> {
        let run = |q: Array, k: Array, v: Array| -> Result<Array> {
            let perm = &[0, 2, 1, 3];
            let att = fast::scaled_dot_product_attention(
                q.transpose_axes(perm)?,
                k.transpose_axes(perm)?,
                v.transpose_axes(perm)?,
                128f32.sqrt().recip(),
                None,
                None,
            )?;
            Ok(att.transpose_axes(perm)?.reshape(&[-1, 32, 128])?)
        };
        let mut attended = Vec::<Array>::new();
        for (offset, len, ids) in &self.regions {
            let b = ids.shape()[0];
            let qb = q
                .index(*offset..*offset + len * b)
                .reshape(&[b, *len, 32, 128])?;
            let s = run(qb, k.take_axis(ids, 0)?, v.take_axis(ids, 0)?)?;
            mlx_rs::transforms::async_eval([&s])?;
            if attended.len() >= 2 {
                attended[attended.len() - 2].eval()?;
            }
            attended.push(s);
        }
        if self.text > 0 {
            attended.push(run(
                q.index(self.video..).expand_dims(0)?,
                k.expand_dims(0)?,
                v.expand_dims(0)?,
            )?);
        }
        let a = ops::concatenate(&attended, 0)?;
        a.eval()?;
        Ok(a)
    }
}

fn matmul_t(x: &Array, weight: &Array) -> Result<Array> {
    Ok(x.matmul(weight.transpose()?)?)
}

fn embed_linear(m: &Weights, part: &str, x: &Array) -> Result<Array> {
    let key = format!("pre_adapter.{part}_embedder");
    let w = &m[&format!("{key}.weight")];
    let b = &m[&format!("{key}.bias")];
    Ok(matmul_t(x, w)?.add(b)?.as_dtype(Dtype::Bfloat16)?)
}

fn rms(x: &Array, weight: &Array, ty: Dtype) -> Result<Array> {
    let scale = weight.add(Array::from_f32(1.0))?;
    Ok(fast::rms_norm(x.as_dtype(Dtype::Float32)?, Some(&scale), 1e-6)?.as_dtype(ty)?)
}

fn join_rows(parts: &[Array]) -> Result<Array> {
    let a = ops::concatenate(parts, 0)?;
    a.eval()?;
    Ok(a)
}

struct RefinerLayer<'a> {
    weights: &'a Weights,
    seq: &'a Grid,
    number: usize,
    tile: i32,
}

impl RefinerLayer<'_> {
    fn tiles(&self) -> Vec<(i32, i32, usize)> {
        let n = self.seq.video;
        let t = self.tile as usize;
        let mut pieces = Vec::new();
        if grouped(self.number) {
            for a in (0..n).step_by(t) {
                pieces.push((a, a.saturating_add(self.tile).min(n), 0));
            }
            for a in (0..self.seq.text).step_by(t) {
                pieces.push((a + n, a.saturating_add(self.tile).min(self.seq.text) + n, 2));
            }
        } else {
            let total = n + self.seq.text;
            for a in (0..total).step_by(t) {
                pieces.push((a, a.saturating_add(self.tile).min(total), 0));
            }
        }
        pieces
    }

    fn get(&self, name: &str, index: usize) -> Array {
        let w = &self.weights[&format!("block.layers.{}.{name}.weight", self.number)];
        if grouped(self.number) {
            let rows = w.shape()[0] / 3;
            let from = index as i32 * rows;
            w.index(from..from + rows)
        } else {
            w.clone()
        }
    }

    fn project(&self, x: &Array) -> Result<(Array, Array, Array, Array)> {
        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        let mut gs = Vec::new();
        for (a, b, i) in self.tiles() {
            let norm = rms(
                &x.index(a..b),
                &self.get("attention.pre_norm", i),
                Dtype::Bfloat16,
            )?;
            let qkv = matmul_t(&norm, &self.get("attention.linear_qkv", i))?;
            let raw = matmul_t(&norm, &self.get("attention.linear_g", i))?;
            let q = qkv.index((.., ..4096)).reshape(&[-1, 32, 128])?;
            let k = qkv.index((.., 4096..5120)).reshape(&[-1, 8, 128])?;
            let v = qkv
                .index((.., 5120..))
                .reshape(&[-1, 8, 128])?
                .contiguous()?;
            let q = self.seq.rope(
                &rms(&q, &self.get("attention.q_norm", i), Dtype::Float32)?,
                a,
                b,
            )?;
            let k = self.seq.rope(
                &rms(&k, &self.get("attention.k_norm", i), Dtype::Float32)?,
                a,
                b,
            )?;
            let gate = ops::sigmoid(raw.as_dtype(Dtype::Float32)?)?.expand_dims(-1)?;
            mlx_rs::transforms::eval([&q, &k, &v, &gate])?;
            qs.push(q);
            ks.push(k);
            vs.push(v);
            gs.push(gate);
        }
        Ok((
            join_rows(&qs)?,
            join_rows(&ks)?,
            join_rows(&vs)?,
            join_rows(&gs)?,
        ))
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let (q, k, v, g) = self.project(x)?;
        let mixed = self.seq.attend(&q, &k, &v)?;
        drop((q, k, v));
        let mut ys = Vec::new();
        for (a, b, i) in self.tiles() {
            let att = mixed
                .index(a..b)
                .as_dtype(Dtype::Float32)?
                .multiply(g.index(a..b))?
                .reshape(&[-1, 4096])?
                .as_dtype(Dtype::Bfloat16)?;
            let residual = x
                .index(a..b)
                .add(matmul_t(&att, &self.get("attention.linear_proj", i))?)?;
            let norm = rms(&residual, &self.get("mlp.pre_norm", i), Dtype::Bfloat16)?;
            let pair = matmul_t(&norm, &self.get("mlp.up_gate_proj", i))?;
            let act = fused_interleaved_swiglu(&pair)?;
            let update = matmul_t(&act, &self.get("mlp.down_proj", i))?.as_dtype(Dtype::Float32)?;
            let y = residual.add(update)?;
            y.eval()?;
            ys.push(y);
        }
        join_rows(&ys)
    }
}

fn predict_flow(
    weights: &Weights,
    seq: &Grid,
    video_thwc: &Array,
    text: &Array,
    tile: i32,
    label: &str,
) -> Result<Array> {
    let rows = video_thwc.reshape(&[-1, 48])?.take_axis(&seq.order, 0)?;
    let mut x = join_rows(&[
        embed_linear(weights, "video", &rows)?,
        embed_linear(weights, "text", text)?,
    ])?;
    for number in 0..REFINER_DEPTH {
        let t_layer = Instant::now();
        x = RefinerLayer {
            weights,
            seq,
            number,
            tile,
        }
        .forward(&x)?;
        eprintln!(
            "refine {label} layer {}/{}  {:.2}s",
            number + 1,
            REFINER_DEPTH,
            t_layer.elapsed().as_secs_f32()
        );
    }
    let visible = x.index(..seq.video).take_axis(&seq.inverse, 0)?;
    let norm = rms(
        &visible,
        &weights["post_adapter.final_norm_video.weight"],
        Dtype::Float32,
    )?;
    let [t, h, w] = seq.grid;
    let out = matmul_t(&norm, &weights["post_adapter.final_linear_video.weight"])?
        .reshape(&[t, h, w, 48])?;
    out.eval()?;
    Ok(out)
}

/// Exact FlowUniPC (order 2, bh2, predict_x0, lower_order_final) matching MAGI-2 Preview.
struct FlowUniPC {
    sigmas: Vec<f64>,
    model_outputs: [Option<Vec<f32>>; 2],
    last_sample: Option<Vec<f32>>,
    step_index: usize,
    this_order: usize,
    lower_order_nums: usize,
}

impl FlowUniPC {
    fn new(steps: usize, shift: f64) -> Self {
        // The training endpoint is stored as FP32 before interpolation.
        let endpoint = f64::from(1.0_f32 - 1.0 / REFINER_TRAIN_STEPS as f32);
        let sigmas = (0..=steps)
            .map(|i| {
                let s = endpoint * (steps - i) as f64 / steps as f64;
                f64::from((shift * s / (1.0 + (shift - 1.0) * s)) as f32)
            })
            .collect();
        Self {
            sigmas,
            model_outputs: [None, None],
            last_sample: None,
            step_index: 0,
            this_order: 1,
            lower_order_nums: 0,
        }
    }

    fn lambda(sigma: f64) -> f64 {
        (1.0 - sigma).ln() - sigma.ln()
    }

    fn step(&mut self, flow: &[f32], sample: &[f32]) -> Vec<f32> {
        let n = sample.len();
        let s_cur = self.sigmas[self.step_index];
        let x0_cur: Vec<f32> = sample
            .iter()
            .zip(flow)
            .map(|(&x, &f)| (f64::from(x) - s_cur * f64::from(f)) as f32)
            .collect();

        // UniC corrector on steps > 0
        let corrected: Vec<f32> = if self.step_index > 0
            && let Some(ref last_x) = self.last_sample
        {
            let m0 = self.model_outputs[1].as_ref().unwrap();
            let sigma_t = self.sigmas[self.step_index];
            let sigma_s0 = self.sigmas[self.step_index - 1];
            let alpha_t = 1.0 - sigma_t;
            let h = Self::lambda(sigma_t) - Self::lambda(sigma_s0);
            let hh = -h;
            let h_phi_1 = hh.exp_m1();
            let b_h = h_phi_1;
            let h_phi_2 = h_phi_1 / hh - 1.0;

            if self.this_order == 1 {
                let rho_c = 0.5;
                (0..n)
                    .map(|i| {
                        let base = (sigma_t / sigma_s0) * f64::from(last_x[i])
                            - alpha_t * h_phi_1 * f64::from(m0[i]);
                        let d1_t = f64::from(x0_cur[i]) - f64::from(m0[i]);
                        (base - alpha_t * b_h * (rho_c * d1_t)) as f32
                    })
                    .collect()
            } else {
                let m1 = self.model_outputs[0].as_ref().unwrap();
                let sigma_s1 = self.sigmas[self.step_index - 2];
                let rk = (Self::lambda(sigma_s1) - Self::lambda(sigma_s0)) / h;
                // Solve 2x2 R * rhos_c = b where R = [[1, 1], [rk, 1]]
                let b0 = h_phi_2 / b_h;
                let h_phi_3 = h_phi_2 / hh - 0.5;
                let b1 = (h_phi_3 * 2.0) / b_h;
                let det = 1.0 - rk;
                let rho0 = (b0 - b1) / det;
                let rho1 = (b1 - rk * b0) / det;
                (0..n)
                    .map(|i| {
                        let base = (sigma_t / sigma_s0) * f64::from(last_x[i])
                            - alpha_t * h_phi_1 * f64::from(m0[i]);
                        let d1_0 = (f64::from(m1[i]) - f64::from(m0[i])) / rk;
                        let d1_t = f64::from(x0_cur[i]) - f64::from(m0[i]);
                        (base - alpha_t * b_h * (rho0 * d1_0 + rho1 * d1_t)) as f32
                    })
                    .collect()
            }
        } else {
            sample.to_vec()
        };

        self.model_outputs[0] = self.model_outputs[1].take();
        self.model_outputs[1] = Some(x0_cur);

        let steps = self.sigmas.len() - 1;
        let order_cap = 2.min(steps - self.step_index);
        self.this_order = order_cap.min(self.lower_order_nums + 1);
        self.last_sample = Some(corrected.clone());

        let sigma_next = self.sigmas[self.step_index + 1];
        let m0 = self.model_outputs[1].as_ref().unwrap();
        let next_sample = if sigma_next == 0.0 {
            m0.clone()
        } else {
            let alpha_t = 1.0 - sigma_next;
            let h = Self::lambda(sigma_next) - Self::lambda(s_cur);
            let hh = -h;
            let h_phi_1 = hh.exp_m1();
            let b_h = h_phi_1;
            if self.this_order == 1 {
                (0..n)
                    .map(|i| {
                        ((sigma_next / s_cur) * f64::from(corrected[i])
                            - alpha_t * h_phi_1 * f64::from(m0[i])) as f32
                    })
                    .collect()
            } else {
                let m1 = self.model_outputs[0].as_ref().unwrap();
                let sigma_prev = self.sigmas[self.step_index - 1];
                let rk = (Self::lambda(sigma_prev) - Self::lambda(s_cur)) / h;
                (0..n)
                    .map(|i| {
                        let base = (sigma_next / s_cur) * f64::from(corrected[i])
                            - alpha_t * h_phi_1 * f64::from(m0[i]);
                        let d1 = (f64::from(m1[i]) - f64::from(m0[i])) / rk;
                        (base - alpha_t * b_h * (0.5 * d1)) as f32
                    })
                    .collect()
            }
        };

        if self.lower_order_nums < 2 {
            self.lower_order_nums += 1;
        }
        self.step_index += 1;
        next_sample
    }
}

/// Trilinear 3D interpolation (`align_corners=true`) over `[C, t0, h0, w0]` -> `[C, t1, h1, w1]`.
fn trilinear_upsample(src: &[f32], s: [usize; 4], dst_grid: [usize; 3]) -> Vec<f32> {
    let [c, t0, h0, w0] = s;
    let [t1, h1, w1] = dst_grid;
    let axis_map = |src_len: usize, dst_len: usize| -> Vec<(usize, usize, f32)> {
        (0..dst_len)
            .map(|i| {
                if dst_len <= 1 || src_len <= 1 {
                    (0, 0, 0.0)
                } else {
                    let pos = (i as f64) * ((src_len - 1) as f64) / ((dst_len - 1) as f64);
                    let lo = (pos.floor() as usize).min(src_len - 1);
                    let hi = (lo + 1).min(src_len - 1);
                    (lo, hi, (pos - lo as f64) as f32)
                }
            })
            .collect()
    };
    let tm = axis_map(t0, t1);
    let hm = axis_map(h0, h1);
    let wm = axis_map(w0, w1);
    let mut out = vec![0.0f32; c * t1 * h1 * w1];
    for ch in 0..c {
        let s_ch = ch * t0 * h0 * w0;
        let d_ch = ch * t1 * h1 * w1;
        for (ti, &(tl, th, tw)) in tm.iter().enumerate() {
            for (hi, &(hl, hh, hw)) in hm.iter().enumerate() {
                for (wi, &(wl, wh, ww)) in wm.iter().enumerate() {
                    let at =
                        |tt: usize, hh_: usize, ww_: usize| src[s_ch + (tt * h0 + hh_) * w0 + ww_];
                    let c000 = at(tl, hl, wl);
                    let c001 = at(tl, hl, wh);
                    let c010 = at(tl, hh, wl);
                    let c011 = at(tl, hh, wh);
                    let c100 = at(th, hl, wl);
                    let c101 = at(th, hl, wh);
                    let c110 = at(th, hh, wl);
                    let c111 = at(th, hh, wh);
                    let c00 = c000 + (c001 - c000) * ww;
                    let c01 = c010 + (c011 - c010) * ww;
                    let c10 = c100 + (c101 - c100) * ww;
                    let c11 = c110 + (c111 - c110) * ww;
                    let c0 = c00 + (c01 - c00) * hw;
                    let c1 = c10 + (c11 - c10) * hw;
                    out[d_ch + (ti * h1 + hi) * w1 + wi] = c0 + (c1 - c0) * tw;
                }
            }
        }
    }
    out
}

fn deterministic_gaussian(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = (((next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64));
        let u2 = ((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < n {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

fn cthw_to_thwc(data: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
    let spatial = t * h * w;
    let mut out = vec![0.0f32; 48 * spatial];
    for ch in 0..48 {
        for idx in 0..spatial {
            out[idx * 48 + ch] = data[ch * spatial + idx];
        }
    }
    out
}

fn thwc_to_cthw(data: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
    let spatial = t * h * w;
    let mut out = vec![0.0f32; 48 * spatial];
    for idx in 0..spatial {
        for ch in 0..48 {
            out[ch * spatial + idx] = data[idx * 48 + ch];
        }
    }
    out
}

pub struct RefineOptions<'a> {
    pub model_dir: &'a Path,
    pub input_latents: &'a Path,
    pub text_features: &'a Path,
    pub target_grid: [usize; 3],
    pub steps: usize,
    pub cfg_scale: f32,
    pub seed: u64,
    pub batch: usize,
    pub tile: i32,
}

pub fn refine(opts: &RefineOptions<'_>, out: &mut impl std::io::Write) -> Result<()> {
    ensure!(
        (1..=REFINER_TRAIN_STEPS).contains(&opts.steps),
        "Refiner steps must be in 1..={REFINER_TRAIN_STEPS}"
    );
    ensure!(
        opts.cfg_scale.is_finite(),
        "Refiner guidance must be finite"
    );
    ensure!(
        opts.batch > 0 && opts.tile >= 256,
        "Refiner batch must be positive and tile must be at least 256"
    );
    let [t1, h1, w1] = opts.target_grid;
    validate_grid(opts.target_grid)?;
    let texts = Shard::open(opts.text_features)?;
    let pos_text = read_text(&texts, "pos")?;
    let neg_text = if opts.cfg_scale != 1. {
        Some(read_text(&texts, "neg")?)
    } else {
        None
    };
    let src = Shard::open(opts.input_latents)?;
    let &[48, t0, h0, w0] = src.shape("video")? else {
        anyhow::bail!("expected input video latent [48, T, H, W]");
    };
    let &[a_toks, 64] = src.shape("audio")? else {
        anyhow::bail!("expected input audio latent [A, 64]");
    };
    validate_grid([t0, h0, w0])?;
    let src_video = src.floats("video", 0..48)?;
    let src_audio = src.floats("audio", 0..a_toks)?;

    let clean = trilinear_upsample(&src_video, [48, t0, h0, w0], [t1, h1, w1]);
    let noise = deterministic_gaussian(clean.len(), opts.seed);
    let noise_scale = (1.0 - REFINER_STRENGTH * REFINER_STRENGTH).sqrt();
    let mut sample: Vec<f32> = clean
        .iter()
        .zip(&noise)
        .map(|(&c, &z)| c * REFINER_STRENGTH + z * noise_scale)
        .collect();

    let prev_cache = memory::set_cache_limit(4 * 1024 * 1024 * 1024)?;
    let run_res = (|| -> Result<()> {
        let weights = load_weights(opts.model_dir)?;
        let bands = &weights["pre_adapter.rope.bands"];
        let pos_grid = Grid::new(
            [t1 as i32, h1 as i32, w1 as i32],
            pos_text.shape()[0],
            bands,
            opts.batch,
        )?;
        let neg_grid = if let Some(neg) = &neg_text {
            Some(Grid::new(
                [t1 as i32, h1 as i32, w1 as i32],
                neg.shape()[0],
                bands,
                opts.batch,
            )?)
        } else {
            None
        };

        let mut scheduler = FlowUniPC::new(opts.steps, REFINER_SHIFT);
        for step in 0..opts.steps {
            let t_step = Instant::now();
            let thwc = cthw_to_thwc(&sample, t1, h1, w1);
            let vid_arr = Array::from_slice(&thwc, &[t1 as i32, h1 as i32, w1 as i32, 48]);
            let pos_label = format!("{}/{} (pos)", step + 1, opts.steps);
            let pos_flow = predict_flow(
                &weights, &pos_grid, &vid_arr, &pos_text, opts.tile, &pos_label,
            )?;
            let flow_cthw = if let (Some(neg), Some(ng)) = (&neg_text, &neg_grid) {
                let neg_label = format!("{}/{} (neg)", step + 1, opts.steps);
                let neg_flow = predict_flow(&weights, ng, &vid_arr, neg, opts.tile, &neg_label)?;
                let guided = neg_flow.add(
                    pos_flow
                        .subtract(&neg_flow)?
                        .multiply(Array::from_f32(opts.cfg_scale))?,
                )?;
                guided.eval()?;
                thwc_to_cthw(guided.try_as_slice::<f32>()?, t1, h1, w1)
            } else {
                thwc_to_cthw(pos_flow.try_as_slice::<f32>()?, t1, h1, w1)
            };
            sample = scheduler.step(&flow_cthw, &sample);
            ensure!(
                sample.iter().all(|v| v.is_finite()),
                "non-finite Refiner latent at step {}",
                step + 1
            );
            eprintln!(
                "refine {}/{}  {:.1}s  MLX peak {:.2} GiB",
                step + 1,
                opts.steps,
                t_step.elapsed().as_secs_f32(),
                memory::peak_memory()? as f64 / (1u64 << 30) as f64
            );
        }

        shard::write_tensors(
            out,
            &[
                ("video", &[48, t1, h1, w1], &sample),
                ("audio", &[a_toks, 64], &src_audio),
            ],
        )
    })();
    memory::clear_cache()?;
    memory::set_cache_limit(prev_cache)?;
    run_res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_time_grid_includes_both_endpoints() -> Result<()> {
        for (n, expected) in [(1, 1), (2, 3), (17, 33), (33, 65)] {
            assert_eq!(temporal_size(n)?, expected);
        }
        assert!(temporal_size(0).is_err());
        assert!(temporal_size(usize::MAX).is_err());
        assert!(validate_grid([33, 45, 80]).is_ok());
        assert!(validate_grid([47, 45, 80]).is_err());
        Ok(())
    }

    #[test]
    fn unipc_matches_the_preview_sigma_grid_and_trajectory() {
        for steps in [1, 3, 4, 5, 6, 10, 1000] {
            let sched = FlowUniPC::new(steps, 5.);
            assert_eq!(sched.sigmas.len(), steps + 1);
            assert_eq!(*sched.sigmas.last().unwrap(), 0.);
            assert!(sched.sigmas.windows(2).all(|p| p[0] > p[1]));
        }
        let mut sched = FlowUniPC::new(6, 5.);
        let expected = [
            0.999_799_85_f32,
            0.961_316_4,
            0.908_842_8,
            0.833_055_4,
            0.713_979_4,
            0.499_699_9,
            0.,
        ];
        for (&sigma, want) in sched.sigmas.iter().zip(expected) {
            assert_eq!(sigma, f64::from(want));
        }
        let mut x = vec![0.125, -1.4, 0., 5.];
        for i in 0..6 {
            let f = i as f32;
            let flow = [
                0.2 + 0.13 * f,
                if i % 2 == 0 { 0.1 } else { -0.1 },
                1. - 0.19 * f,
                0.5 + 0.05 * f * f,
            ];
            x = sched.step(&flow, &x);
        }
        for (got, want) in x
            .iter()
            .zip([-0.623_403_55, -1.388_521_6, -0.198_228_52, 3.546_585_3])
        {
            assert!((got - want).abs() < 2e-5, "got {got}, expected {want}");
        }
    }

    #[test]
    fn flow_unipc_integrates_constant_velocity_exactly() {
        let mut sched = FlowUniPC::new(5, 5.0);
        let init = vec![0.5f32, -1.25, 2.0, 0.0];
        let flow = vec![1.0f32; 4];
        let s0 = sched.sigmas[0] as f32;
        let mut x = init.clone();
        for _ in 0..5 {
            x = sched.step(&flow, &x);
        }
        for (got, start) in x.iter().zip(&init) {
            let err = (got - (start - s0)).abs();
            assert!(err < 2e-5, "constant flow error {err}");
        }
    }

    #[test]
    fn trilinear_upsample_preserves_constant_and_corners() {
        let src = vec![0.0f32, 1.0, 2.0, 3.0]; // [1, 1, 2, 2]
        let up = trilinear_upsample(&src, [1, 1, 2, 2], [1, 3, 3]);
        assert_eq!(up.len(), 9);
        assert!((up[0] - 0.0).abs() < 1e-6);
        assert!((up[2] - 1.0).abs() < 1e-6);
        assert!((up[6] - 2.0).abs() < 1e-6);
        assert!((up[8] - 3.0).abs() < 1e-6);
        assert!((up[4] - 1.5).abs() < 1e-6);
    }
}
