use std::{
    collections::{BTreeMap, VecDeque},
    ops::Range,
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, SyncSender, sync_channel},
    },
};

use anyhow::Result;
use mlx_rs::{
    Array,
    ops::{self, indexing::IndexOp},
};

use super::{
    cache::LayerCache,
    int4::{Int4, Packed, RawInt4, RawShape, RawSlotPool, Weights, mpp_w4a8_eligible},
    io_plan::{bucket_rows, plan_readers},
    kernels::{
        fast_convrot, fused_convrot_blk256_i8, fused_convrot_blk256_i8_active,
        fused_moe_restore_mix, fused_swiglu_convrot, mpp_w4a8_blk_moe_down,
        mpp_w4a8_blk_moe_gate_up_swiglu,
    },
    routes::{Dispatch, dispatch, dispatch_windows},
    tiles::{pack_tile_words, plan_tiles},
};
use crate::model::Architecture;

/// Pre-started zero-copy NVMe -> MTLBuffer stream for one routed layer.
pub(crate) struct PrefetchStream<'a> {
    pub pool: &'a RawSlotPool,
    pub ready_rx: &'a Receiver<Result<usize>>,
    pub free_tx: &'a SyncSender<usize>,
    pub in_flight: usize,
}

/// Ensures every in-flight GPU batch finishes reading its pooled MTLBuffer before drop.
struct InFlightGuard(VecDeque<(usize, Array)>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        for (_, arr) in self.0.drain(..) {
            let _ = arr.eval();
        }
    }
}

/// Fallback tile limit for MLX `gather_qmm` on small synthetic shapes.
const MAX_ROUTES: usize = 4096;
/// Row tile height for 64-thread Metal 4 MPP grouped MoE kernels.
const MPP_TILE_ROWS: usize = 64;

#[derive(Default)]
struct RawSlab {
    up_w: Vec<u32>,
    up_s: Vec<f32>,
    dn_w: Vec<u32>,
    dn_s: Vec<f32>,
}

struct LoadedRaw {
    slab: RawSlab,
    up_shape: RawShape,
    dn_shape: RawShape,
}

fn route_batched(x: &Array, router_bf16: &Array, bias: &Array, k: i32) -> Result<(Array, Array)> {
    let logits = x
        .matmul(router_bf16.transpose_axes(&[0, 2, 1])?)?
        .as_type::<f32>()?;
    let raw = ops::sigmoid(&logits)?;
    // Expert bias only selects the winners. Mixing probabilities use the unbiased scores.
    let ids = ops::argpartition_axis(raw.add(bias)?.negative()?, k - 1, -1)?
        .index((.., .., ..k))
        .contiguous()?;
    let selected = raw.take_along_axis(&ids, -1)?;
    let norm = ops::maximum(selected.sum_axis(-1, true)?, Array::from_f32(1e-12))?;
    Ok((ids, selected.divide(norm)?.multiply(Array::from_f32(5.16))?))
}

fn expert_ranges(plans: &[Dispatch], per_head: usize) -> impl Iterator<Item = Range<usize>> {
    plans.iter().enumerate().flat_map(move |(head, plan)| {
        let base = head * per_head;
        plan.groups
            .iter()
            .map(move |g| base + g.experts.start..base + g.experts.end)
    })
}

pub struct Experts<'a> {
    pub weights: &'a Weights<'a>,
    pub arch: Architecture,
    pub batch: usize,
    pub cache: &'a mut LayerCache,
}

impl Experts<'_> {
    fn use_mpp_w4a8(&self) -> bool {
        mpp_w4a8_eligible(self.arch)
    }

    fn run_mpp_zero_copy(
        &self,
        xh: &Array,
        all_probs: &Array,
        plans: &[Dispatch],
        prefetch: PrefetchStream<'_>,
    ) -> Result<Vec<Array>> {
        let a = self.arch;
        let k = a.top_k;
        let windows_per_head = a.experts.div_ceil(self.batch);
        let mut outputs: Vec<Array> = Vec::with_capacity(a.heads);
        let mut in_flight = InFlightGuard(VecDeque::with_capacity(prefetch.in_flight + 1));

        for (head_idx, plan) in plans.iter().enumerate() {
            let rows = xh.index(head_idx as i32);
            let probs = all_probs.index(head_idx as i32);
            let (x_i8, x_scale) = fused_convrot_blk256_i8(&rows)?;
            let mut chunks: Vec<Array> = Vec::with_capacity(plan.groups.len());
            let mut group_idx = 0usize;

            for w in 0..windows_per_head {
                let slot = prefetch.ready_rx.recv()??;
                let win_start = w * self.batch;
                let Some(group) = plan
                    .groups
                    .get(group_idx)
                    .filter(|g| g.experts.start == win_start)
                else {
                    let _ = prefetch.free_tx.send(slot);
                    continue;
                };
                group_idx += 1;
                let raw = prefetch.pool.get(slot);
                let output = Self::run_group_mpp(
                    &x_i8,
                    &x_scale,
                    &group.tokens,
                    &group.local,
                    group.experts.len(),
                    &raw.up,
                    &raw.dn,
                )?;
                mlx_rs::transforms::async_eval([&output])?;
                chunks.push(output.clone());
                in_flight.0.push_back((slot, output));
                if in_flight.0.len() >= prefetch.in_flight {
                    let (done_slot, done_out) = in_flight.0.pop_front().unwrap();
                    done_out.eval()?;
                    let _ = prefetch.free_tx.send(done_slot);
                }
            }

            let restore = Array::from_slice(&plan.restore, &[rows.shape()[0], k as i32]);
            let flat_chunks = if chunks.len() == 1 {
                chunks.pop().unwrap()
            } else {
                ops::concatenate(&chunks, 0)?
            };
            let mixed = fused_moe_restore_mix(&flat_chunks, &restore, &probs)?;
            mlx_rs::transforms::async_eval([&mixed])?;
            outputs.push(mixed);
        }

        // Drain remaining in-flight GPU batches before returning slots / exiting scope.
        while let Some((done_slot, done_out)) = in_flight.0.pop_front() {
            done_out.eval()?;
            let _ = prefetch.free_tx.send(done_slot);
        }
        for o in &outputs {
            o.eval()?;
        }
        Ok(outputs)
    }

    fn run_group_mpp(
        x_i8: &Array,
        x_scale: &Array,
        tokens: &[u32],
        local: &[u32],
        experts: usize,
        up: &RawInt4,
        down: &RawInt4,
    ) -> Result<Array> {
        const BUCKET: usize = 2048;
        let n = tokens.len();
        // Bucket activation buffer heights to multiples of 2048 (proved non-truncating in io_plan.rs)
        // so MLX's MTLBuffer cache hits 100% across all 40 layers.
        let rows = if n >= BUCKET {
            let padded = bucket_rows(n, BUCKET);
            if padded > n {
                let mut buf = Vec::with_capacity(padded);
                buf.extend_from_slice(tokens);
                buf.resize(padded, 0);
                Array::from_slice(&buf, &[padded as i32])
            } else {
                Array::from_slice(tokens, &[n as i32])
            }
        } else {
            Array::from_slice(tokens, &[n as i32])
        };
        let a_i8 = x_i8.take_axis(&rows, 0)?;
        let a_scale = x_scale.take_axis(&rows, 0)?;
        let verified_tiles = plan_tiles(local, experts, MPP_TILE_ROWS);
        let tile_words = pack_tile_words(&verified_tiles);
        let tiles = Array::from_slice(&tile_words, &[verified_tiles.len() as i32, 3]);
        let act = mpp_w4a8_blk_moe_gate_up_swiglu(&a_i8, &a_scale, &up.codes, &up.scales, &tiles)?;
        let (h_i8, h_scale) = fused_convrot_blk256_i8_active(&act, n as i32)?;
        let out = mpp_w4a8_blk_moe_down(&h_i8, &h_scale, &down.codes, &down.scales, &tiles)?;
        if out.shape()[0] as usize > n {
            Ok(out.index(..n as i32))
        } else {
            Ok(out)
        }
    }

    fn run_head_raw_resident(
        &self,
        x: &Array,
        probabilities: &Array,
        plan: &Dispatch,
        head_up: &RawInt4,
        head_down: &RawInt4,
    ) -> Result<Array> {
        let k = self.arch.top_k;
        let (x_i8, x_scale) = fused_convrot_blk256_i8(x)?;
        let mut chunks: Vec<Array> = Vec::with_capacity(plan.groups.len());
        for group in &plan.groups {
            let incoming = head_up.slice(group.experts.clone())?;
            let outgoing = head_down.slice(group.experts.clone())?;
            let output = Self::run_group_mpp(
                &x_i8,
                &x_scale,
                &group.tokens,
                &group.local,
                group.experts.len(),
                &incoming,
                &outgoing,
            )?;
            mlx_rs::transforms::async_eval([&output])?;
            if chunks.len() >= 4 {
                chunks[chunks.len() - 4].eval()?;
            }
            chunks.push(output);
        }
        let restore = Array::from_slice(&plan.restore, &[x.shape()[0], k as i32]);
        let flat_chunks = if chunks.len() == 1 {
            chunks.pop().unwrap()
        } else {
            ops::concatenate(&chunks, 0)?
        };
        let mixed = fused_moe_restore_mix(&flat_chunks, &restore, probabilities)?;
        mlx_rs::transforms::async_eval([&mixed])?;
        Ok(mixed)
    }

    fn run_head_raw_stream(
        &self,
        x: &Array,
        probabilities: &Array,
        plan: &Dispatch,
        receive: &Receiver<Result<LoadedRaw>>,
        recycle: &SyncSender<RawSlab>,
    ) -> Result<Array> {
        let k = self.arch.top_k;
        let (x_i8, x_scale) = fused_convrot_blk256_i8(x)?;
        let mut chunks: Vec<Array> = Vec::with_capacity(plan.groups.len());
        for group in &plan.groups {
            let loaded = receive.recv()??;
            let incoming =
                RawInt4::upload_from(&loaded.slab.up_w, &loaded.slab.up_s, &loaded.up_shape);
            let outgoing =
                RawInt4::upload_from(&loaded.slab.dn_w, &loaded.slab.dn_s, &loaded.dn_shape);
            // Return host Vec slabs immediately so reader threads reuse pages without zero-filling.
            let _ = recycle.try_send(loaded.slab);
            let output = Self::run_group_mpp(
                &x_i8,
                &x_scale,
                &group.tokens,
                &group.local,
                group.experts.len(),
                &incoming,
                &outgoing,
            )?;
            mlx_rs::transforms::async_eval([&output])?;
            if chunks.len() >= 4 {
                chunks[chunks.len() - 4].eval()?;
            }
            chunks.push(output);
        }
        let restore = Array::from_slice(&plan.restore, &[x.shape()[0], k as i32]);
        let flat_chunks = if chunks.len() == 1 {
            chunks.pop().unwrap()
        } else {
            ops::concatenate(&chunks, 0)?
        };
        let mixed = fused_moe_restore_mix(&flat_chunks, &restore, probabilities)?;
        mlx_rs::transforms::async_eval([&mixed])?;
        Ok(mixed)
    }

    fn run_head_resident(
        &self,
        x: &Array,
        probabilities: &Array,
        plan: &Dispatch,
        head_up: &Int4,
        head_down: &Int4,
    ) -> Result<Array> {
        let k = self.arch.top_k;
        let dim = self.arch.expert_dim as i32;
        let rotated = fast_convrot(x)?;
        let mut chunks: Vec<Array> = Vec::new();
        for group in &plan.groups {
            let incoming = head_up.slice(group.experts.clone())?;
            let outgoing = head_down.slice(group.experts.clone())?;
            for (tokens, expert) in group
                .tokens
                .chunks(MAX_ROUTES)
                .zip(group.local.chunks(MAX_ROUTES))
            {
                let shape = [tokens.len() as i32];
                let rows = Array::from_slice(tokens, &shape);
                let ids = Array::from_slice(expert, &shape);
                let input = rotated.take_axis(rows, 0)?.expand_dims(1)?;
                let pair = incoming.forward(&input, Some(&ids))?;
                let hidden = fused_swiglu_convrot(&pair)?;
                let output = outgoing.forward(&hidden, Some(&ids))?.reshape(&[-1, dim])?;
                mlx_rs::transforms::async_eval([&output])?;
                if chunks.len() >= 6 {
                    chunks[chunks.len() - 6].eval()?;
                }
                chunks.push(output);
            }
        }
        let restore = Array::from_slice(&plan.restore, &[x.shape()[0], k as i32]);
        let flat_chunks = if chunks.len() == 1 {
            chunks.pop().unwrap()
        } else {
            ops::concatenate(&chunks, 0)?
        };
        let mixed = fused_moe_restore_mix(&flat_chunks, &restore, probabilities)?;
        mlx_rs::transforms::async_eval([&mixed])?;
        Ok(mixed)
    }

    fn run_head_stream(
        &self,
        x: &Array,
        probabilities: &Array,
        plan: &Dispatch,
        receive: &Receiver<Result<(Packed, Packed)>>,
    ) -> Result<Array> {
        let k = self.arch.top_k;
        let dim = self.arch.expert_dim as i32;
        let rotated = fast_convrot(x)?;
        let mut chunks: Vec<Array> = Vec::new();
        for group in &plan.groups {
            let (up, down) = receive.recv()??;
            let incoming = up.upload()?;
            let outgoing = down.upload()?;
            for (tokens, expert) in group
                .tokens
                .chunks(MAX_ROUTES)
                .zip(group.local.chunks(MAX_ROUTES))
            {
                let shape = [tokens.len() as i32];
                let rows = Array::from_slice(tokens, &shape);
                let ids = Array::from_slice(expert, &shape);
                let input = rotated.take_axis(rows, 0)?.expand_dims(1)?;
                let pair = incoming.forward(&input, Some(&ids))?;
                let hidden = fused_swiglu_convrot(&pair)?;
                let output = outgoing.forward(&hidden, Some(&ids))?.reshape(&[-1, dim])?;
                mlx_rs::transforms::async_eval([&output])?;
                if chunks.len() >= 4 {
                    chunks[chunks.len() - 4].eval()?;
                }
                chunks.push(output);
            }
        }
        let restore = Array::from_slice(&plan.restore, &[x.shape()[0], k as i32]);
        let flat_chunks = if chunks.len() == 1 {
            chunks.pop().unwrap()
        } else {
            ops::concatenate(&chunks, 0)?
        };
        let mixed = fused_moe_restore_mix(&flat_chunks, &restore, probabilities)?;
        mlx_rs::transforms::async_eval([&mixed])?;
        Ok(mixed)
    }

    fn run_mpp(&mut self, xh: &Array, all_probs: &Array, plans: &[Dispatch]) -> Result<Vec<Array>> {
        let a = self.arch;
        let mut outputs: Vec<Array> = Vec::with_capacity(a.heads);

        if self.cache.raw_moe_ready(a.heads) {
            for (head_idx, plan) in plans.iter().enumerate() {
                let (head_up, head_down) = self.cache.get_head_raw_moe(head_idx).unwrap();
                let rows = xh.index(head_idx as i32);
                let probs = all_probs.index(head_idx as i32);
                let mixed = self.run_head_raw_resident(&rows, &probs, plan, head_up, head_down)?;
                if outputs.len() >= 2 {
                    outputs[outputs.len() - 2].eval()?;
                }
                outputs.push(mixed);
            }
            return Ok(outputs);
        }

        if self.cache.pin_moe {
            let weights = self.weights;
            let mut workers = plan_readers(4, a.heads);
            let worker_count = workers.as_ref().map_or(1, |w| w.count());
            std::thread::scope(|scope| -> Result<()> {
                let (send, receive) = sync_channel(2);
                let (work_tx, work_rx) = sync_channel::<usize>(4);
                let work_rx = Arc::new(Mutex::new(work_rx));
                let (res_tx, res_rx) = sync_channel::<(usize, Result<LoadedRaw>)>(4);
                let (rec_tx, rec_rx) = sync_channel::<RawSlab>(worker_count + 2);
                let rec_rx = Arc::new(Mutex::new(rec_rx));

                std::thread::Builder::new().spawn_scoped(scope, move || {
                    for h in 0..a.heads {
                        if work_tx.send(h).is_err() {
                            break;
                        }
                    }
                })?;
                if let Some(ref mut pool) = workers {
                    while let Some(_slot) = pool.take_slot() {
                        let work_rx = Arc::clone(&work_rx);
                        let res_tx = res_tx.clone();
                        let rec_rx = Arc::clone(&rec_rx);
                        std::thread::Builder::new().spawn_scoped(scope, move || {
                            while let Ok(h) = work_rx.lock().unwrap().recv() {
                                let mut slab =
                                    rec_rx.lock().unwrap().try_recv().unwrap_or_default();
                                let range = h * a.experts..(h + 1) * a.experts;
                                let bank = (|| -> Result<LoadedRaw> {
                                    let up_shape = weights.read_raw_into(
                                        "mlp.moe_mlp.W_gate_up",
                                        range.clone(),
                                        a.experts,
                                        &mut slab.up_w,
                                        &mut slab.up_s,
                                    )?;
                                    let dn_shape = weights.read_raw_into(
                                        "mlp.moe_mlp.W_down",
                                        range,
                                        a.experts,
                                        &mut slab.dn_w,
                                        &mut slab.dn_s,
                                    )?;
                                    Ok(LoadedRaw {
                                        slab,
                                        up_shape,
                                        dn_shape,
                                    })
                                })();
                                if res_tx.send((h, bank)).is_err() {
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
                    for (idx, bank) in res_rx {
                        pending.insert(idx, bank);
                        while let Some(item) = pending.remove(&next) {
                            let failed = item.is_err();
                            if send.send(item).is_err() || failed {
                                return;
                            }
                            next += 1;
                        }
                    }
                })?;

                for (head_idx, plan) in plans.iter().enumerate() {
                    let loaded = receive.recv()??;
                    let head_up = RawInt4::upload_from(
                        &loaded.slab.up_w,
                        &loaded.slab.up_s,
                        &loaded.up_shape,
                    );
                    let head_down = RawInt4::upload_from(
                        &loaded.slab.dn_w,
                        &loaded.slab.dn_s,
                        &loaded.dn_shape,
                    );
                    let _ = rec_tx.try_send(loaded.slab);
                    let rows = xh.index(head_idx as i32);
                    let probs = all_probs.index(head_idx as i32);
                    let mixed =
                        self.run_head_raw_resident(&rows, &probs, plan, &head_up, &head_down)?;
                    self.cache
                        .set_head_raw_moe(a.heads, head_idx, head_up, head_down);
                    if outputs.len() >= 2 {
                        outputs[outputs.len() - 2].eval()?;
                    }
                    outputs.push(mixed);
                }
                Ok(())
            })?;
            return Ok(outputs);
        }

        // Streaming fixed-size fallback when no persistent RawSlotPool is supplied.
        let weights = self.weights;
        let pad_batch = self.batch;
        let ranges: Vec<Range<usize>> = expert_ranges(plans, a.experts).collect();
        let mut workers = plan_readers(6, ranges.len());
        let slab_cap = workers.as_ref().map_or(2, |w| w.count() + 8);
        std::thread::scope(|scope| -> Result<()> {
            let (send, receive) = sync_channel::<Result<LoadedRaw>>(8);
            let (work_tx, work_rx) = sync_channel::<(usize, Range<usize>)>(8);
            let work_rx = Arc::new(Mutex::new(work_rx));
            let (res_tx, res_rx) = sync_channel::<(usize, Result<LoadedRaw>)>(8);
            let (rec_tx, rec_rx) = sync_channel::<RawSlab>(slab_cap);
            let rec_rx = Arc::new(Mutex::new(rec_rx));

            std::thread::Builder::new().spawn_scoped(scope, move || {
                for (idx, range) in ranges.into_iter().enumerate() {
                    if work_tx.send((idx, range)).is_err() {
                        break;
                    }
                }
            })?;
            if let Some(ref mut pool) = workers {
                while let Some(_slot) = pool.take_slot() {
                    let work_rx = Arc::clone(&work_rx);
                    let res_tx = res_tx.clone();
                    let rec_rx = Arc::clone(&rec_rx);
                    std::thread::Builder::new().spawn_scoped(scope, move || {
                        while let Ok((idx, range)) = work_rx.lock().unwrap().recv() {
                            let mut slab = rec_rx.lock().unwrap().try_recv().unwrap_or_default();
                            let bank = (|| -> Result<LoadedRaw> {
                                let up_shape = weights.read_raw_into(
                                    "mlp.moe_mlp.W_gate_up",
                                    range.clone(),
                                    pad_batch,
                                    &mut slab.up_w,
                                    &mut slab.up_s,
                                )?;
                                let dn_shape = weights.read_raw_into(
                                    "mlp.moe_mlp.W_down",
                                    range,
                                    pad_batch,
                                    &mut slab.dn_w,
                                    &mut slab.dn_s,
                                )?;
                                Ok(LoadedRaw {
                                    slab,
                                    up_shape,
                                    dn_shape,
                                })
                            })();
                            if res_tx.send((idx, bank)).is_err() {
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
                for (idx, bank) in res_rx {
                    pending.insert(idx, bank);
                    while let Some(item) = pending.remove(&next) {
                        let failed = item.is_err();
                        if send.send(item).is_err() || failed {
                            return;
                        }
                        next += 1;
                    }
                }
            })?;

            for (head_idx, plan) in plans.iter().enumerate() {
                let rows = xh.index(head_idx as i32);
                let probs = all_probs.index(head_idx as i32);
                let mixed = self.run_head_raw_stream(&rows, &probs, plan, &receive, &rec_tx)?;
                if outputs.len() >= 2 {
                    outputs[outputs.len() - 2].eval()?;
                }
                outputs.push(mixed);
            }
            for o in &outputs {
                o.eval()?;
            }
            Ok(())
        })?;
        Ok(outputs)
    }

    pub(crate) fn run_with_prefetch(
        &mut self,
        x: &Array,
        prefetch: Option<PrefetchStream<'_>>,
    ) -> Result<Array> {
        let a = self.arch;
        let (heads, experts, d) = (a.heads as i32, a.experts as i32, a.expert_dim as i32);
        let router = self
            .cache
            .bf16(self.weights, "mlp.moe_mlp.router.weight")?
            .reshape(&[heads, experts, d])?;
        let bias = self
            .cache
            .float(self.weights, "mlp.moe_mlp.router.expert_bias")?
            .reshape(&[heads, 1, experts])?;
        let xh = x
            .reshape(&[-1, heads, d])?
            .transpose_axes(&[1, 0, 2])?
            .contiguous()?;
        let (all_ids, all_probs) = route_batched(&xh, &router, &bias, a.top_k as i32)?;
        all_ids.eval()?;
        let ids_slice = all_ids.try_as_slice::<u32>()?;
        let per_head_ids = ids_slice.len() / a.heads;
        let use_windows = prefetch.is_some();

        let mut plans: Vec<Option<Dispatch>> = (0..a.heads).map(|_| None).collect();
        std::thread::scope(|scope| -> Result<()> {
            let chunk_heads = a.heads.div_ceil(4);
            let mut handles = Vec::new();
            for (chunk_idx, slot_chunk) in plans.chunks_mut(chunk_heads).enumerate() {
                let start_h = chunk_idx * chunk_heads;
                let batch = self.batch;
                handles.push(scope.spawn(move || -> Result<()> {
                    for (local_i, slot) in slot_chunk.iter_mut().enumerate() {
                        let h = start_h + local_i;
                        let slice = &ids_slice[h * per_head_ids..(h + 1) * per_head_ids];
                        let plan = if use_windows {
                            dispatch_windows(slice, a.experts, a.top_k, batch)?
                        } else {
                            dispatch(slice, a.experts, a.top_k, batch)?
                        };
                        *slot = Some(plan);
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().unwrap()?;
            }
            Ok(())
        })?;
        let plans: Vec<Dispatch> = plans.into_iter().map(Option::unwrap).collect();

        if let Some(stream) = prefetch {
            let outputs = self.run_mpp_zero_copy(&xh, &all_probs, &plans, stream)?;
            return Ok(ops::concatenate(&outputs, 1)?);
        }

        if self.use_mpp_w4a8() {
            let outputs = self.run_mpp(&xh, &all_probs, &plans)?;
            return Ok(ops::concatenate(&outputs, 1)?);
        }

        let mut outputs: Vec<Array> = Vec::with_capacity(a.heads);
        if self.cache.moe_ready(a.heads) {
            for (head_idx, plan) in plans.iter().enumerate() {
                let (head_up, head_down) = self.cache.get_head_moe(head_idx).unwrap();
                let rows = xh.index(head_idx as i32);
                let probs = all_probs.index(head_idx as i32);
                let mixed = self.run_head_resident(&rows, &probs, plan, head_up, head_down)?;
                if outputs.len() >= 2 {
                    outputs[outputs.len() - 2].eval()?;
                }
                outputs.push(mixed);
            }
        } else if self.cache.pin_moe {
            let weights = self.weights;
            let read_head = |h: usize| -> Result<_> {
                let range = h * a.experts..(h + 1) * a.experts;
                let up = weights.read_matrix("mlp.moe_mlp.W_gate_up", range.clone())?;
                let down = weights.read_matrix("mlp.moe_mlp.W_down", range)?;
                Ok((up, down))
            };
            std::thread::scope(|scope| -> Result<()> {
                let (send, receive) = sync_channel(2);
                let (work_tx, work_rx) = sync_channel::<usize>(4);
                let work_rx = Arc::new(Mutex::new(work_rx));
                let (res_tx, res_rx) = sync_channel::<(usize, Result<(Packed, Packed)>)>(4);

                std::thread::Builder::new().spawn_scoped(scope, move || {
                    for h in 0..a.heads {
                        if work_tx.send(h).is_err() {
                            break;
                        }
                    }
                })?;
                for _ in 0..4usize {
                    let work_rx = Arc::clone(&work_rx);
                    let res_tx = res_tx.clone();
                    std::thread::Builder::new().spawn_scoped(scope, move || {
                        while let Ok(h) = work_rx.lock().unwrap().recv() {
                            let bank = read_head(h);
                            if res_tx.send((h, bank)).is_err() {
                                break;
                            }
                        }
                    })?;
                }
                drop(res_tx);
                std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut pending = BTreeMap::new();
                    let mut next = 0usize;
                    for (idx, bank) in res_rx {
                        pending.insert(idx, bank);
                        while let Some(item) = pending.remove(&next) {
                            let failed = item.is_err();
                            if send.send(item).is_err() || failed {
                                return;
                            }
                            next += 1;
                        }
                    }
                })?;

                for (head_idx, plan) in plans.iter().enumerate() {
                    let (up_p, down_p) = receive.recv()??;
                    let head_up = up_p.upload()?;
                    let head_down = down_p.upload()?;
                    let rows = xh.index(head_idx as i32);
                    let probs = all_probs.index(head_idx as i32);
                    let mixed =
                        self.run_head_resident(&rows, &probs, plan, &head_up, &head_down)?;
                    self.cache
                        .set_head_moe(a.heads, head_idx, head_up, head_down);
                    if outputs.len() >= 2 {
                        outputs[outputs.len() - 2].eval()?;
                    }
                    outputs.push(mixed);
                }
                Ok(())
            })?;
        } else {
            let weights = self.weights;
            let read = |range: Range<usize>| -> Result<_> {
                let up = weights.read_matrix("mlp.moe_mlp.W_gate_up", range.clone())?;
                let down = weights.read_matrix("mlp.moe_mlp.W_down", range)?;
                Ok((up, down))
            };
            let ranges: Vec<Range<usize>> = expert_ranges(&plans, a.experts).collect();
            std::thread::scope(|scope| -> Result<()> {
                let (send, receive) = sync_channel(6);
                let (work_tx, work_rx) = sync_channel::<(usize, Range<usize>)>(6);
                let work_rx = Arc::new(Mutex::new(work_rx));
                let (res_tx, res_rx) = sync_channel::<(usize, Result<(Packed, Packed)>)>(6);

                std::thread::Builder::new().spawn_scoped(scope, move || {
                    for (idx, range) in ranges.into_iter().enumerate() {
                        if work_tx.send((idx, range)).is_err() {
                            break;
                        }
                    }
                })?;
                for _ in 0..4usize {
                    let work_rx = Arc::clone(&work_rx);
                    let res_tx = res_tx.clone();
                    std::thread::Builder::new().spawn_scoped(scope, move || {
                        while let Ok((idx, range)) = work_rx.lock().unwrap().recv() {
                            let bank = read(range);
                            if res_tx.send((idx, bank)).is_err() {
                                break;
                            }
                        }
                    })?;
                }
                drop(res_tx);
                std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut pending = BTreeMap::new();
                    let mut next = 0usize;
                    for (idx, bank) in res_rx {
                        pending.insert(idx, bank);
                        while let Some(item) = pending.remove(&next) {
                            let failed = item.is_err();
                            if send.send(item).is_err() || failed {
                                return;
                            }
                            next += 1;
                        }
                    }
                })?;

                for (head_idx, plan) in plans.iter().enumerate() {
                    let rows = xh.index(head_idx as i32);
                    let probs = all_probs.index(head_idx as i32);
                    let mixed = self.run_head_stream(&rows, &probs, plan, &receive)?;
                    if outputs.len() >= 2 {
                        outputs[outputs.len() - 2].eval()?;
                    }
                    outputs.push(mixed);
                }
                Ok(())
            })?;
        }
        Ok(ops::concatenate(&outputs, 1)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_groups_keep_their_head_offsets_in_the_reader_queue() -> Result<()> {
        let plans = [
            dispatch(&[7, 3, 0, 1], 8, 2, 2)?,
            dispatch(&[6, 1, 2, 6], 8, 2, 2)?,
        ];
        assert_eq!(
            expert_ranges(&plans, 8).collect::<Vec<_>>(),
            [0..2, 3..4, 7..8, 9..11, 14..15]
        );
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn routing_bias_does_not_change_mixture_weights() -> Result<()> {
        let x = Array::from_slice(&[1f32], &[1, 1, 1]).as_dtype(mlx_rs::Dtype::Bfloat16)?;
        let router = Array::from_slice(&[0., 3f32.ln(), 9f32.ln()], &[1, 3, 1])
            .as_dtype(mlx_rs::Dtype::Bfloat16)?;
        let bias = Array::from_slice(&[2f32, 0., -1.], &[1, 1, 3]);
        let (ids, p) = route_batched(&x, &router, &bias, 2)?;
        let mut pairs: Vec<_> = ids
            .try_as_slice::<u32>()?
            .iter()
            .zip(p.try_as_slice::<f32>()?)
            .collect();
        pairs.sort_by_key(|x| x.0);
        assert_eq!((*pairs[0].0, *pairs[1].0), (0, 1));
        assert!((*pairs[0].1 - 2.064).abs() < 2e-2);
        assert!((*pairs[1].1 - 3.096).abs() < 2e-2);
        Ok(())
    }
}
