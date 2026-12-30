use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc::sync_channel,
    },
};

use anyhow::Result;
use mlx_rs::{
    Array, Dtype, fast,
    ops::{self, indexing::IndexOp},
};

use super::{
    cache::LayerCache,
    int4::{RawSlotPool, Weights},
    io_plan::plan_readers,
    kernels::{
        fast_convrot, fused_attn_gate_transpose, fused_convrot_blk256_i8, fused_merge_streams,
        fused_qkv_norm_rope, fused_qkv_norm_rope_i8, fused_sinkhorn, fused_swiglu_convrot,
        fused_swiglu_convrot_blk256_i8, fused_update_streams, fused_v_head_f16,
        mpp_attn_i8qk_gqa8_gated,
    },
    moe::PrefetchStream,
    row_blocks,
};
use crate::{clip::Plan, model::Architecture};

pub struct Sequence {
    pub sizes: [i32; 3],
    sine: Array,
    cosine: Array,
}

impl Sequence {
    pub fn new(plan: &Plan, text: i32, arch: Architecture) -> Result<Self> {
        let n = arch.hidden / arch.query_heads / 8;
        let bands: Vec<_> = (0..n)
            .map(|i| 10000f32.powf(-(i as f32) / n as f32))
            .collect();
        let positions = plan.positions(text as usize);
        let values = Array::from_slice(
            bytemuck::cast_slice::<[f32; 4], f32>(&positions),
            &[positions.len() as i32, 4, 1],
        );
        let angles = values
            .multiply(Array::from_slice(&bands, &[n as i32]))?
            .reshape(&[-1, 1, 4 * n as i32])?;
        let sine = angles.sin()?;
        let cosine = angles.cos()?;
        sine.eval()?;
        cosine.eval()?;
        Ok(Self {
            sizes: [plan.video_tokens as i32, plan.audio_tokens as i32, text],
            sine,
            cosine,
        })
    }

    fn rope_fallback(&self, x: &Array) -> Result<Array> {
        let h = self.sine.shape()[2];
        row_blocks(x.shape()[0], |range| {
            let rows = x.index(range.clone());
            let sine = self.sine.index(range.clone());
            let cosine = self.cosine.index(range);
            let a = rows.index((.., .., ..h));
            let b = rows.index((.., .., h..2 * h));
            let first = a.multiply(&cosine)?.subtract(b.multiply(&sine)?)?;
            let second = b.multiply(&cosine)?.add(a.multiply(&sine)?)?;
            let mut parts = vec![first, second];
            if 2 * h < x.shape()[2] {
                parts.push(rows.index((.., .., 2 * h..)));
            }
            Ok(ops::concatenate(&parts, -1)?.as_dtype(Dtype::Bfloat16)?)
        })
    }

    fn grouped(
        &self,
        x: &Array,
        groups: usize,
        mut op: impl FnMut(Array, usize) -> Result<Array>,
    ) -> Result<Array> {
        if groups == 1 {
            return op(x.clone(), 0);
        }
        let mut start = 0;
        let mut parts = Vec::new();
        for (i, &rows) in self.sizes.iter().enumerate() {
            let part = op(x.index(start..start + rows), i)?;
            parts.push(part);
            start += rows;
        }
        Ok(ops::concatenate(&parts, 0)?)
    }
}

pub struct Layer<'a> {
    pub weights: Weights<'a>,
    pub seq: &'a Sequence,
    pub arch: Architecture,
    pub routed: bool,
    pub batch: usize,
    pub cache: &'a mut LayerCache,
}

impl Layer<'_> {
    fn groups(&self) -> usize {
        if self.routed { 1 } else { 3 }
    }

    fn normalise(&mut self, key: &str, x: &Array, dtype: Dtype) -> Result<Array> {
        let d = *x.shape().last().unwrap();
        let weights = self.cache.bf16(&self.weights, key)?.reshape(&[-1, d])?;
        self.seq.grouped(x, weights.shape()[0] as usize, |part, i| {
            let weight = weights.index(i as i32);
            let y = fast::rms_norm(&part, Some(&weight), 1e-6)?;
            if dtype == Dtype::Bfloat16 {
                Ok(y)
            } else {
                Ok(y.as_dtype(dtype)?)
            }
        })
    }

    fn bf16_linear(&mut self, key: &str, x: &Array, norm: bool) -> Result<Array> {
        let w = self.cache.bf16(&self.weights, key)?;
        let w = w.reshape(&[self.groups() as i32, -1, w.shape()[1]])?;
        self.seq.grouped(x, self.groups(), |part, i| {
            let matrix = w.index(i as i32).transpose()?;
            let inp = if norm {
                fast::rms_norm(&part, None, 1e-6)?
            } else {
                part
            };
            Ok(inp.matmul(&matrix)?.as_type::<f32>()?)
        })
    }

    fn linear(&mut self, key: &str, x: &Array, groups: usize, out: usize) -> Result<Array> {
        let mut mats = Vec::with_capacity(groups);
        for i in 0..groups {
            mats.push(
                self.cache
                    .dense_matrix(&self.weights, key, i * out..(i + 1) * out)?,
            );
        }
        self.seq
            .grouped(x, groups, |part, i| mats[i].forward_unrotated(&part))
    }

    fn project(&mut self, key: &str, x: &Array) -> Result<Array> {
        let rows = self
            .weights
            .shard
            .shape(&format!("{}{key}.weight", self.weights.prefix))?[0];
        let w = self.cache.dense_matrix(&self.weights, key, 0..rows)?;
        w.forward_unrotated(x)
    }

    fn attention(&mut self, input: &Array) -> Result<Array> {
        let a = self.arch;
        let x = self.normalise("attention.pre_norm.weight", input, Dtype::Bfloat16)?;
        let gate = ops::sigmoid(self.bf16_linear("attention.linear_g.weight", &x, false)?)?;
        let d = a.head_dim as i32;
        let q = (a.query_heads * a.head_dim) as i32;
        let kv = (a.kv_heads * a.head_dim) as i32;
        let values = self.linear(
            "attention.linear_qkv",
            &x,
            self.groups(),
            (q + 2 * kv) as usize,
        )?;
        let t_len = values.shape()[0];
        let out = if d == 128
            && a.query_heads == a.kv_heads * 8
            && self.seq.sine.shape()[2] == 48
            && t_len >= 64
        {
            let (s0, s1) = if self.groups() == 1 {
                (t_len, t_len)
            } else {
                (self.seq.sizes[0], self.seq.sizes[0] + self.seq.sizes[1])
            };
            let qw = self
                .cache
                .float(&self.weights, "attention.q_norm.weight")?
                .reshape(&[-1, d])?;
            let kw = self
                .cache
                .float(&self.weights, "attention.k_norm.weight")?
                .reshape(&[-1, d])?;
            let (q8, qs) = fused_qkv_norm_rope_i8(
                &values,
                &qw,
                &self.seq.sine,
                &self.seq.cosine,
                0,
                a.query_heads as i32,
                s0,
                s1,
            )?;
            let (k8, ks) = fused_qkv_norm_rope_i8(
                &values,
                &kw,
                &self.seq.sine,
                &self.seq.cosine,
                q,
                a.kv_heads as i32,
                s0,
                s1,
            )?;
            let v_f16 = fused_v_head_f16(&values, q + kv, a.kv_heads as i32)?;
            let sinks = self.cache.float(&self.weights, "attention.sinks")?;
            mpp_attn_i8qk_gqa8_gated(&q8, &k8, &v_f16, &qs, &ks, &sinks, &gate)?
        } else {
            let (query, key, val) = if d == 128 && self.seq.sine.shape()[2] == 48 {
                let (s0, s1) = if self.groups() == 1 {
                    (t_len, t_len)
                } else {
                    (self.seq.sizes[0], self.seq.sizes[0] + self.seq.sizes[1])
                };
                let qw = self
                    .cache
                    .float(&self.weights, "attention.q_norm.weight")?
                    .reshape(&[-1, d])?;
                let kw = self
                    .cache
                    .float(&self.weights, "attention.k_norm.weight")?
                    .reshape(&[-1, d])?;
                let query = fused_qkv_norm_rope(
                    &values,
                    &qw,
                    &self.seq.sine,
                    &self.seq.cosine,
                    0,
                    a.query_heads as i32,
                    s0,
                    s1,
                )?;
                let key = fused_qkv_norm_rope(
                    &values,
                    &kw,
                    &self.seq.sine,
                    &self.seq.cosine,
                    q,
                    a.kv_heads as i32,
                    s0,
                    s1,
                )?;
                let val = values
                    .index((.., q + kv..))
                    .reshape(&[-1, a.kv_heads as i32, d])?
                    .transpose_axes(&[1, 0, 2])?
                    .expand_dims(0)?;
                (query, key, val)
            } else {
                let geometry = |data: Array, heads: usize| data.reshape(&[-1, heads as i32, d]);
                let layout = |t: Array| t.transpose_axes(&[1, 0, 2])?.expand_dims(0);
                let qv = geometry(values.index((.., ..q)), a.query_heads)?;
                let kv_k = geometry(values.index((.., q..q + kv)), a.kv_heads)?;
                let kv_v = geometry(values.index((.., q + kv..)), a.kv_heads)?;
                let query = self.seq.rope_fallback(&self.normalise(
                    "attention.q_norm.weight",
                    &qv,
                    Dtype::Float32,
                )?)?;
                let key = self.seq.rope_fallback(&self.normalise(
                    "attention.k_norm.weight",
                    &kv_k,
                    Dtype::Float32,
                )?)?;
                (layout(query)?, layout(key)?, layout(kv_v)?)
            };
            let sinks = self.cache.bf16(&self.weights, "attention.sinks")?;
            let mixed = fast::scaled_dot_product_attention(
                query,
                key,
                val,
                (d as f32).sqrt().recip(),
                None,
                &sinks,
            )?;
            fused_attn_gate_transpose(&mixed, &gate)?
        };
        self.linear("attention.linear_proj", &out, self.groups(), a.hidden)
    }

    fn feed_forward_rot(
        &mut self,
        prefix: &str,
        x_rot: &Array,
        groups: usize,
        inner: usize,
    ) -> Result<Array> {
        let width = self.arch.hidden;
        let up_key = format!("mlp.{prefix}gate_up_proj");
        let down_key = format!("mlp.{prefix}down_proj");
        let mut ups = Vec::with_capacity(groups);
        let mut downs = Vec::with_capacity(groups);
        for i in 0..groups {
            ups.push(self.cache.dense_matrix(
                &self.weights,
                &up_key,
                2 * i * inner..2 * (i + 1) * inner,
            )?);
            downs.push(self.cache.dense_matrix(
                &self.weights,
                &down_key,
                i * width..(i + 1) * width,
            )?);
        }
        self.seq.grouped(x_rot, groups, |part, i| {
            let pair = ups[i].forward(&part)?;
            let hidden = fused_swiglu_convrot(&pair)?;
            downs[i].forward(&hidden)
        })
    }

    fn feed_forward_i8(
        &mut self,
        prefix: &str,
        x_i8: &Array,
        x_sc: &Array,
        x_raw: &Array,
        groups: usize,
        inner: usize,
    ) -> Result<Array> {
        let width = self.arch.hidden;
        let up_key = format!("mlp.{prefix}gate_up_proj");
        let down_key = format!("mlp.{prefix}down_proj");
        let mut ups = Vec::with_capacity(groups);
        let mut downs = Vec::with_capacity(groups);
        for i in 0..groups {
            ups.push(self.cache.dense_matrix(
                &self.weights,
                &up_key,
                2 * i * inner..2 * (i + 1) * inner,
            )?);
            downs.push(self.cache.dense_matrix(
                &self.weights,
                &down_key,
                i * width..(i + 1) * width,
            )?);
        }
        if groups == 1 {
            let rows = x_i8.shape()[0];
            let pair = if ups[0].can_w4a8(rows) {
                ups[0].forward_i8(x_i8, x_sc)?
            } else {
                ups[0].forward(&fast_convrot(x_raw)?)?
            };
            if downs[0].can_w4a8(rows) {
                let (h_i8, h_sc) = fused_swiglu_convrot_blk256_i8(&pair)?;
                return downs[0].forward_i8(&h_i8, &h_sc);
            }
            let hidden = fused_swiglu_convrot(&pair)?;
            return downs[0].forward(&hidden);
        }
        let mut start = 0;
        let mut parts = Vec::with_capacity(groups);
        for (i, &rows) in self.seq.sizes.iter().enumerate() {
            let pair = if ups[i].can_w4a8(rows) {
                ups[i].forward_i8(
                    &x_i8.index(start..start + rows),
                    &x_sc.index(start..start + rows),
                )?
            } else {
                ups[i].forward(&fast_convrot(&x_raw.index(start..start + rows))?)?
            };
            let out = if downs[i].can_w4a8(rows) {
                let (h_i8, h_sc) = fused_swiglu_convrot_blk256_i8(&pair)?;
                downs[i].forward_i8(&h_i8, &h_sc)?
            } else {
                let hidden = fused_swiglu_convrot(&pair)?;
                downs[i].forward(&hidden)?
            };
            parts.push(out);
            start += rows;
        }
        Ok(ops::concatenate(&parts, 0)?)
    }

    fn mlp(&mut self, input: &Array, prefetch: Option<PrefetchStream<'_>>) -> Result<Array> {
        let x = self.normalise("mlp.pre_norm.weight", input, Dtype::Bfloat16)?;
        if !self.routed {
            if x.shape()[1] % 256 == 0 && self.arch.dense.is_multiple_of(256) {
                let (x_i8, x_sc) = fused_convrot_blk256_i8(&x)?;
                return self.feed_forward_i8("", &x_i8, &x_sc, &x, 3, self.arch.dense);
            }
            let x_rot = fast_convrot(&x)?;
            return self.feed_forward_rot("", &x_rot, 3, self.arch.dense);
        }
        let rows = self
            .weights
            .shard
            .shape(&format!("{}mlp.split_linear.weight", self.weights.prefix))?[0];
        let split_mat = self
            .cache
            .dense_matrix(&self.weights, "mlp.split_linear", 0..rows)?;
        if split_mat.can_w4a8(x.shape()[0]) {
            let (x_i8, x_sc) = fused_convrot_blk256_i8(&x)?;
            let split = split_mat.forward_i8(&x_i8, &x_sc)?;
            let routed = {
                let mut experts = super::moe::Experts {
                    arch: self.arch,
                    batch: self.batch,
                    weights: &self.weights,
                    cache: self.cache,
                };
                experts.run_with_prefetch(&split, prefetch)?
            };
            let merged = self.project("mlp.merge_linear", &routed)?;
            let shared =
                self.feed_forward_i8("shared_", &x_i8, &x_sc, &x, 1, self.arch.expert_hidden)?;
            let specific =
                self.feed_forward_i8("modality_", &x_i8, &x_sc, &x, 3, self.arch.expert_hidden)?;
            Ok(merged.add(shared.add(specific)?)?)
        } else {
            let x_rot = fast_convrot(&x)?;
            let split = split_mat.forward(&x_rot)?;
            let routed = {
                let mut experts = super::moe::Experts {
                    arch: self.arch,
                    batch: self.batch,
                    weights: &self.weights,
                    cache: self.cache,
                };
                experts.run_with_prefetch(&split, prefetch)?
            };
            let merged = self.project("mlp.merge_linear", &routed)?;
            let shared = self.feed_forward_rot("shared_", &x_rot, 1, self.arch.expert_hidden)?;
            let specific =
                self.feed_forward_rot("modality_", &x_rot, 3, self.arch.expert_hidden)?;
            Ok(merged.add(shared.add(specific)?)?)
        }
    }

    fn residual_attn(&mut self, input: &Array) -> Result<Array> {
        let stream = input.reshape(&[-1, 4, self.arch.hidden as i32])?;
        let bias = self.cache.float(&self.weights, "mhc_attn.bias")?;
        let h = self
            .bf16_linear("mhc_attn.proj.weight", input, true)?
            .add(&bias)?;
        let (pre, post, matrix) = fused_sinkhorn(&h)?;
        let rows = fused_merge_streams(&stream, &pre)?;
        let branch = self.attention(&rows)?;
        drop(rows);
        let out = fused_update_streams(&stream, &matrix, &branch, &post)?;
        let out = out.reshape(&[-1, input.shape()[1]])?;
        out.eval()?;
        Ok(out)
    }

    fn residual_mlp(
        &mut self,
        input: &Array,
        prefetch: Option<PrefetchStream<'_>>,
    ) -> Result<Array> {
        let stream = input.reshape(&[-1, 4, self.arch.hidden as i32])?;
        let bias = self.cache.float(&self.weights, "mhc_mlp.bias")?;
        let h = self
            .bf16_linear("mhc_mlp.proj.weight", input, true)?
            .add(&bias)?;
        let (pre, post, matrix) = fused_sinkhorn(&h)?;
        let rows = fused_merge_streams(&stream, &pre)?;
        let branch = self.mlp(&rows, prefetch)?;
        drop(rows);
        let out = fused_update_streams(&stream, &matrix, &branch, &post)?;
        let out = out.reshape(&[-1, input.shape()[1]])?;
        out.eval()?;
        Ok(out)
    }

    pub fn run(&mut self, input: Array, pool: Option<&RawSlotPool>) -> Result<Array> {
        let a = self.arch;
        if let Some(pool) = pool
            && self.routed
            && pool.batch() == self.batch
            && !self.cache.raw_moe_ready(a.heads)
            && !self.cache.pin_moe
        {
            let windows_per_head = a.experts.div_ceil(self.batch);
            let total_windows = a.heads * windows_per_head;
            let n_slots = pool.len();
            let slot_ptrs: Arc<Vec<_>> = Arc::new((0..n_slots).map(|s| pool.ptrs(s)).collect());
            let worker_weights = Weights {
                shard: self.weights.shard,
                prefix: self.weights.prefix.clone(),
            };
            let batch = self.batch;
            let mut workers = plan_readers(8, total_windows);
            let in_flight = 4usize.min(n_slots.saturating_sub(2).max(1));

            return std::thread::scope(|scope| -> Result<Array> {
                let (free_tx, free_rx) = sync_channel::<usize>(n_slots);
                for slot in 0..n_slots {
                    free_tx.send(slot).expect("seed slot pool");
                }
                let free_rx = Arc::new(Mutex::new(free_rx));
                let next_win = Arc::new(AtomicUsize::new(0));
                let (res_tx, res_rx) = sync_channel::<(usize, Result<usize>)>(n_slots);
                let (ready_tx, ready_rx) = sync_channel::<Result<usize>>(n_slots);

                if let Some(ref mut rpool) = workers {
                    while let Some(_slot) = rpool.take_slot() {
                        let next_win = Arc::clone(&next_win);
                        let free_rx = Arc::clone(&free_rx);
                        let slot_ptrs = Arc::clone(&slot_ptrs);
                        let res_tx = res_tx.clone();
                        let ww = Weights {
                            shard: worker_weights.shard,
                            prefix: worker_weights.prefix.clone(),
                        };
                        std::thread::Builder::new().spawn_scoped(scope, move || {
                            loop {
                                // Acquire a buffer slot BEFORE claiming a window index so the
                                // worker holding `next` always owns a slot (prevents reorder
                                // deadlock across all OS thread interleavings).
                                let Ok(slot) = free_rx.lock().unwrap().recv() else {
                                    break;
                                };
                                let idx = next_win.fetch_add(1, Ordering::Relaxed);
                                if idx >= total_windows {
                                    break;
                                }
                                let head = idx / windows_per_head;
                                let w = idx % windows_per_head;
                                let s = w * batch;
                                let e = (s + batch).min(a.experts);
                                let base = head * a.experts;
                                let res = ww
                                    .read_raw_into_slot(base + s..base + e, slot_ptrs[slot])
                                    .map(|()| slot);
                                if res_tx.send((idx, res)).is_err() {
                                    break;
                                }
                            }
                        })?;
                    }
                }
                drop(res_tx);

                std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut pending = BTreeMap::new();
                    let mut next = 0usize;
                    for (idx, item) in res_rx {
                        pending.insert(idx, item);
                        while let Some(ready) = pending.remove(&next) {
                            let failed = ready.is_err();
                            if ready_tx.send(ready).is_err() || failed {
                                return;
                            }
                            next += 1;
                        }
                    }
                })?;

                // GPU runs attention + dense projections while NVMe threads fill the MTLBuffer pool!
                let h = self.residual_attn(&input);
                drop(input);
                let out = h.and_then(|h| {
                    let stream = PrefetchStream {
                        pool,
                        ready_rx: &ready_rx,
                        free_tx: &free_tx,
                        in_flight,
                    };
                    self.residual_mlp(&h, Some(stream))
                });
                drop(ready_rx);
                drop(free_tx);
                out
            });
        }

        let h = self.residual_attn(&input)?;
        drop(input);
        self.residual_mlp(&h, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::BLOCK_ROWS;

    #[test]
    #[ignore = "uses the local Metal device"]
    fn fused_streams_match_the_reduction_and_batched_product() -> Result<()> {
        let sample = |shape: &[i32], offset: i32| {
            let data: Vec<_> = (0..shape.iter().product::<i32>())
                .map(|idx| (((idx * 53 + offset) % 101) - 50) as f32 / 31.)
                .collect();
            Array::from_slice(&data, shape).as_dtype(Dtype::Bfloat16)
        };
        for rows in [9, 1, 37] {
            let x = sample(&[rows, 4, 256], 13)?;
            let pre = sample(&[rows, 4], 21)?;
            let post = sample(&[rows, 4], 45)?;
            let matrix = sample(&[rows, 4, 4], 7)?;
            let branch = sample(&[rows, 256], 67)?;
            let xf = x.as_type::<f32>()?;
            let merged = xf
                .multiply(pre.as_type::<f32>()?.expand_dims(-1)?)?
                .sum_axis(1, false)?
                .as_dtype(Dtype::Bfloat16)?;
            let spread = post
                .as_type::<f32>()?
                .expand_dims(-1)?
                .multiply(branch.as_type::<f32>()?.expand_dims(1)?)?;
            let out = matrix
                .as_type::<f32>()?
                .matmul(&xf)?
                .add(spread)?
                .as_dtype(Dtype::Bfloat16)?;
            for (expected, actual) in [
                (merged, fused_merge_streams(&x, &pre)?),
                (out, fused_update_streams(&x, &matrix, &branch, &post)?),
            ] {
                assert_eq!(expected.shape(), actual.shape());
                assert_eq!(actual.dtype(), Dtype::Bfloat16);
                assert!(actual.eq(expected)?.all(false)?.item_exact::<bool>());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn rotary_positions_continue_into_the_last_partial_block() -> Result<()> {
        let n = BLOCK_ROWS + 3;
        let boundary = BLOCK_ROWS as usize;
        let mut sine = vec![0f32; n as usize];
        let mut cosine = vec![1f32; n as usize];
        sine[boundary..].fill(1.);
        cosine[boundary..].fill(0.);
        let seq = Sequence {
            sizes: [n - 2, 1, 1],
            sine: Array::from_slice(&sine, &[n, 1, 1]),
            cosine: Array::from_slice(&cosine, &[n, 1, 1]),
        };
        let rows = [2f32, 3., 4., 5.].repeat(n as usize);
        let x = Array::from_slice(&rows, &[n, 1, 4]);
        let rotated = seq.rope_fallback(&x)?.as_type::<f32>()?;
        let result = rotated.try_as_slice::<f32>()?;
        assert_eq!(&result[..boundary * 4], &rows[..boundary * 4]);
        assert_eq!(&result[boundary * 4..], [-3., 2., 4., 5.].repeat(3));
        Ok(())
    }
}
