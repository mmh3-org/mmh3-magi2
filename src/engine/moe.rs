use std::{
    collections::VecDeque,
    ops::Range,
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, SyncSender, sync_channel},
    },
};

use anyhow::Result;
use mlx_rs::{
    Array, Dtype,
    ops::{self, indexing::IndexOp},
};

use super::{
    cache::LayerCache,
    int4::{Int4, Packed, Precision, RawInt4, RawSlot, RawSlotPool, Rotation, Weights, swiglu},
    io_plan::{MAX_ROUTES, bucket_rows, vector_tail_rows},
    kernels::{
        CONVROT_TILE_ROWS, W4A8_TILE_ROWS, fused_convrot_blk256_i8, fused_convrot_blk256_i8_active,
        fused_moe_restore_mix, mpp_w4a8_blk_moe_down, mpp_w4a8_blk_moe_gate_up_swiglu,
    },
    routes::{Dispatch, Group, dispatch, dispatch_windows},
    tiles::{pack_tile_words, plan_tiles},
};
use crate::model::Architecture;

pub(crate) struct PrefetchStream<'a> {
    pub pool: &'a RawSlotPool,
    pub ready_rx: Option<&'a Receiver<Result<usize>>>,
    pub free_tx: Option<&'a SyncSender<usize>>,
    pub in_flight: usize,
}

impl PrefetchStream<'_> {
    fn acquire(&self, window: usize) -> Result<usize> {
        match self.ready_rx {
            Some(ready) => ready.recv()?,
            None => Ok(window),
        }
    }
    fn release(&self, slot: usize) {
        if let Some(free) = self.free_tx {
            let _ = free.send(slot);
        }
    }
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

enum Product {
    Matrix(Vec<u32>),
    Vector,
}

struct Part {
    rows: Range<usize>,
    product: Product,
}

type Window = Vec<Part>;

// The affine path groups consecutive active experts. A storage window may cut
// through its final vector chunk. Only the original group sizes matter here.
fn vector_ranges(ids: &[u32], experts: usize, batch: usize) -> VecDeque<Range<usize>> {
    let mut counts = vec![0usize; experts];
    for &id in ids {
        counts[id as usize] += 1;
    }
    let mut end = 0;
    let mut tails = VecDeque::new();
    for run in counts.split(|&count| count == 0) {
        for group in run.chunks(batch) {
            let rows = group.iter().sum();
            end += rows;
            let n = vector_tail_rows(rows, group.len());
            if n != 0 {
                tails.push_back(end - n..end);
            }
        }
    }
    tails
}

fn plan_windows(
    groups: &[Group],
    mut tails: VecDeque<Range<usize>>,
    tile_rows: usize,
) -> Vec<Window> {
    let mut base = 0;
    let mut windows = Vec::with_capacity(groups.len());
    for group in groups {
        let mut parts = Vec::new();
        let limit = base + group.tokens.len();
        let mut at = base;
        while at < limit {
            let (end, vector) = match tails.front() {
                Some(r) if r.start <= at => (r.end.min(limit), true),
                Some(r) => (r.start.min(limit), false),
                None => (limit, false),
            };
            let rows = at - base..end - base;
            let product = if vector {
                if end == tails[0].end {
                    tails.pop_front();
                }
                Product::Vector
            } else {
                let selected = &group.local[rows.clone()];
                Product::Matrix(pack_tile_words(&plan_tiles(
                    selected,
                    group.experts.len(),
                    tile_rows,
                )))
            };
            parts.push(Part { rows, product });
            at = end;
        }
        windows.push(parts);
        base = limit;
    }
    debug_assert!(tails.is_empty());
    windows
}

fn route_batched(
    x: &Array,
    router: &Array,
    bias: &Array,
    k: i32,
    streamed: bool,
) -> Result<(Array, Array)> {
    let matrix = router.transpose_axes(&[0, 2, 1])?;
    let logits = if streamed
        && matches!(x.shape(),[16,t,512] if *t>1)
        && matrix.shape() == [16, 512, 256]
        && x.dtype() == Dtype::Bfloat16
        && matrix.dtype() == Dtype::Float32
    {
        super::kernels::projections::router(x, &matrix)?
    } else {
        x.as_dtype(router.dtype())?
            .matmul(&matrix)?
            .as_type::<f32>()?
    };
    let (ids, selected) = if streamed && k == 8 && logits.shape()[2] == 256 {
        super::kernels::route_top_eight(&logits, bias)?
    } else {
        let raw = ops::sigmoid(&logits)?;
        // Expert bias only selects the winners. Mixing probabilities use the unbiased scores.
        let ids = ops::argpartition_axis(raw.add(bias)?.negative()?, k - 1, -1)?
            .index((.., .., ..k))
            .contiguous()?;
        let selected = raw.take_along_axis(&ids, -1)?;
        (ids, selected)
    };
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

enum Activations<'a> {
    Bf16(&'a Rotation, Array),
    I8(Array, Array),
}

pub struct Experts<'a> {
    pub weights: &'a Weights<'a>,
    pub arch: Architecture,
    pub batch: usize,
    pub cache: &'a mut LayerCache,
    pub precision: &'a Precision,
}

impl Experts<'_> {
    fn run_prefetched(
        &self,
        xh: &Array,
        all_probs: &Array,
        plans: &[Dispatch],
        head_tiles: &[Vec<Window>],
        prefetch: PrefetchStream<'_>,
    ) -> Result<Vec<Array>> {
        let tables = if prefetch.pool.is_codebook() {
            Some(self.weights.experts().expert_tables()?)
        } else {
            None
        };
        let a = self.arch;
        let k = a.top_k;
        let windows_per_head = a.experts.div_ceil(self.batch);
        let mut outputs: Vec<Array> = Vec::with_capacity(a.heads);
        let mut in_flight = InFlightGuard(VecDeque::with_capacity(prefetch.in_flight + 1));

        for (head_idx, plan) in plans.iter().enumerate() {
            let rows = xh.index(head_idx as i32);
            let probs = all_probs.index(head_idx as i32);
            let activations = match self.precision {
                Precision::W4A8 => {
                    let (q, scale) = fused_convrot_blk256_i8(&rows)?;
                    Activations::I8(q, scale)
                }
                Precision::Reference(rot) => Activations::Bf16(rot, rot.apply(&rows)?),
            };
            let mut chunks: Vec<Array> = Vec::with_capacity(plan.groups.len());
            let mut group_idx = 0usize;

            for w in 0..windows_per_head {
                let slot = prefetch.acquire(head_idx * windows_per_head + w)?;
                let win_start = w * self.batch;
                let Some(group) = plan
                    .groups
                    .get(group_idx)
                    .filter(|g| g.experts.start == win_start)
                else {
                    prefetch.release(slot);
                    continue;
                };
                let raw = prefetch.pool.get(slot);
                let window = &head_tiles[head_idx][group_idx];
                let mut parts = Vec::with_capacity(window.len());
                for part in window {
                    let tokens = &group.tokens[part.rows.clone()];
                    let output = match (&activations, &part.product) {
                        (Activations::I8(q, scale), Product::Matrix(tiles)) => {
                            Self::run_group_mpp(q, scale, tokens, tiles, &raw.up, &raw.dn)?
                        }
                        (Activations::Bf16(rot, input), Product::Matrix(tiles)) => {
                            Self::convrot_group(
                                rot,
                                input,
                                tokens,
                                tiles,
                                raw,
                                tables.as_ref(),
                                group.experts.len(),
                            )?
                        }
                        (Activations::Bf16(rot, input), Product::Vector) => Self::convrot_vectors(
                            rot,
                            input,
                            tokens,
                            &group.local[part.rows.clone()],
                            &raw.up,
                            &raw.dn,
                        )?,
                        (Activations::I8(..), Product::Vector) => unreachable!(),
                    };
                    parts.push(output);
                }
                let output = if parts.len() == 1 {
                    parts.pop().unwrap()
                } else {
                    ops::concatenate(&parts, 0)?
                };
                group_idx += 1;
                mlx_rs::transforms::async_eval([&output])?;
                chunks.push(output.clone());
                in_flight.0.push_back((slot, output));
                if in_flight.0.len() >= prefetch.in_flight {
                    let (done_slot, done_out) = in_flight.0.pop_front().unwrap();
                    done_out.eval()?;
                    prefetch.release(done_slot);
                }
            }

            let restore = Array::from_slice(&plan.restore, &[rows.shape()[0], k as i32]);
            let mixed = if !self.precision.is_w4a8()
                && chunks.len() == 16
                && a.expert_dim == 512
                && k == 8
            {
                super::kernels::mix_sixteen(&chunks, &restore, &probs)?
            } else {
                let flat_chunks = if chunks.len() == 1 {
                    chunks.pop().unwrap()
                } else {
                    ops::concatenate(&chunks, 0)?
                };

                fused_moe_restore_mix(&flat_chunks, &restore, &probs, !self.precision.is_w4a8())?
            };
            mlx_rs::transforms::async_eval([&mixed])?;
            outputs.push(mixed);
        }

        // Drain remaining in-flight GPU batches before returning slots / exiting scope.
        while let Some((done_slot, done_out)) = in_flight.0.pop_front() {
            done_out.eval()?;
            prefetch.release(done_slot);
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
        tile_words: &[u32],
        up: &RawInt4,
        down: &RawInt4,
    ) -> Result<Array> {
        const BUCKET: usize = 2048;
        let n = tokens.len();
        // Bucket activation buffer heights to multiples of 2048 (proved non-truncating in io_plan.rs)
        // while fusing token gather directly into the Gate+Up MPP kernel (zero take_axis).
        let out_rows = if n >= BUCKET {
            bucket_rows(n, BUCKET)
        } else {
            n
        };
        let rows = Array::from_slice(tokens, &[n as i32]);
        let tiles = Array::from_slice(tile_words, &[(tile_words.len() / 3) as i32, 3]);
        let act = mpp_w4a8_blk_moe_gate_up_swiglu(
            x_i8,
            x_scale,
            &up.codes,
            &up.scales,
            &tiles,
            &rows,
            out_rows as i32,
        )?;
        let (h_i8, h_scale) = fused_convrot_blk256_i8_active(&act, n as i32)?;
        let out = mpp_w4a8_blk_moe_down(&h_i8, &h_scale, &down.codes, &down.scales, &tiles)?;
        if out_rows > n {
            Ok(out.index(..n as i32))
        } else {
            Ok(out)
        }
    }

    fn mix(&self, flat: &Array, restore: &Array, probabilities: &Array) -> Result<Array> {
        if self.precision.is_w4a8() {
            return fused_moe_restore_mix(flat, restore, probabilities, false);
        }
        let aligned = flat.take_axis(restore, 0)?;
        super::layer::mix_rows(&aligned, probabilities)
    }

    fn convrot_group(
        rotation: &Rotation,
        rotated: &Array,
        tokens: &[u32],
        tile_words: &[u32],
        slot: &RawSlot,
        tables: Option<&[Array; 2]>,
        experts: usize,
    ) -> Result<Array> {
        use super::kernels::convrot_expert;
        let rows = Array::from_slice(tokens, &[tokens.len() as i32]);
        let tiles = Array::from_slice(tile_words, &[(tile_words.len() / 3) as i32, 3]);
        let active = convrot_expert(
            rotated,
            slot.codebook(tables, experts, true)?,
            &slot.up,
            &tiles,
            &rows,
            true,
        )?;
        let hidden = rotation.apply(&active)?;
        convrot_expert(
            &hidden,
            slot.codebook(tables, experts, false)?,
            &slot.dn,
            &tiles,
            &rows,
            false,
        )
    }

    fn convrot_vectors(
        rotation: &Rotation,
        rotated: &Array,
        tokens: &[u32],
        local: &[u32],
        up: &RawInt4,
        down: &RawInt4,
    ) -> Result<Array> {
        let first = local[0];
        let experts = first as usize..*local.last().unwrap() as usize + 1;
        let index: Vec<_> = local.iter().map(|&i| i - first).collect();
        let shape = [tokens.len() as i32];
        let rows = Array::from_slice(tokens, &shape);
        let ids = Array::from_slice(&index, &shape);
        let input = rotated.take_axis(&rows, 0)?.expand_dims(1)?;
        // Compacting a tail changes the batch-to-expert ratio. Disable sorted
        // batching explicitly so MLX keeps its original vector reduction.
        let pair = up.vector_product(&input, &ids, experts.clone())?;
        let hidden = rotation.apply(&swiglu(&pair)?)?;
        Ok(down
            .vector_product(&hidden, &ids, experts)?
            .reshape(&[-1, rotated.shape()[1]])?)
    }

    fn reference_group(
        rotation: &Rotation,
        rotated: &Array,
        group: &Group,
        up: &Int4,
        down: &Int4,
    ) -> Result<Array> {
        let mut parts = Vec::new();
        for (tokens, local) in group
            .tokens
            .chunks(MAX_ROUTES)
            .zip(group.local.chunks(MAX_ROUTES))
        {
            let shape = [tokens.len() as i32];
            let rows = Array::from_slice(tokens, &shape);
            let ids = Array::from_slice(local, &shape);
            let input = rotated.take_axis(rows, 0)?.expand_dims(1)?;
            let pair = up.forward(&input, Some(&ids))?;
            let hidden = rotation.apply(&swiglu(&pair)?)?;
            let output = down
                .forward(&hidden, Some(&ids))?
                .reshape(&[-1, rotated.shape()[1]])?;
            parts.push(output);
        }
        if parts.len() == 1 {
            Ok(parts.pop().unwrap())
        } else {
            Ok(ops::concatenate(&parts, 0)?)
        }
    }

    fn run_head_affine(
        &self,
        x: &Array,
        probabilities: &Array,
        plan: &Dispatch,
        mut matrices: impl FnMut(Range<usize>) -> Result<(Int4, Int4)>,
    ) -> Result<Array> {
        let rotation = match self.precision {
            Precision::Reference(rot) => rot,
            Precision::W4A8 => &Rotation::new()?,
        };
        let rotated = rotation.apply(x)?;
        let mut chunks: Vec<Array> = Vec::new();
        for group in &plan.groups {
            let (up, down) = matrices(group.experts.clone())?;
            let output = Self::reference_group(rotation, &rotated, group, &up, &down)?;
            mlx_rs::transforms::async_eval([&output])?;
            if chunks.len() >= 2 {
                chunks[chunks.len() - 2].eval()?;
            }
            chunks.push(output);
        }
        let restore = Array::from_slice(&plan.restore, &[x.shape()[0], self.arch.top_k as i32]);
        let flat = ops::concatenate(&chunks, 0)?;
        let mixed = self.mix(&flat, &restore, probabilities)?;
        mlx_rs::transforms::async_eval([&mixed])?;
        Ok(mixed)
    }

    pub(crate) fn run_with_prefetch(
        &mut self,
        x: &Array,
        prefetch: Option<PrefetchStream<'_>>,
    ) -> Result<Array> {
        let a = self.arch;
        let (heads, experts, d) = (a.heads as i32, a.experts as i32, a.expert_dim as i32);
        let router = if self.precision.is_w4a8() {
            self.cache.bf16(self.weights, "mlp.moe_mlp.router.weight")?
        } else {
            self.cache
                .float(self.weights, "mlp.moe_mlp.router.weight")?
        }
        .reshape(&[heads, experts, d])?;
        let bias = self
            .cache
            .float(self.weights, "mlp.moe_mlp.router.expert_bias")?
            .reshape(&[heads, 1, experts])?;
        let xh = x
            .reshape(&[-1, heads, d])?
            .transpose_axes(&[1, 0, 2])?
            .contiguous()?;
        let (all_ids, all_probs) =
            route_batched(&xh, &router, &bias, a.top_k as i32, prefetch.is_some())?;
        all_ids.eval()?;
        let ids_slice = all_ids.try_as_slice::<u32>()?;
        let per_head_ids = ids_slice.len() / a.heads;
        let use_windows = prefetch.is_some();
        // Only the signed affine reference switches to quantised GEMV at short tails.
        let preserve_vectors =
            !self.precision.is_w4a8() && !prefetch.as_ref().is_some_and(|p| p.pool.is_codebook());
        let tile_rows = if !self.precision.is_w4a8() {
            CONVROT_TILE_ROWS
        } else {
            W4A8_TILE_ROWS
        };

        let mut plans: Vec<Option<(Dispatch, Vec<Window>)>> = (0..a.heads).map(|_| None).collect();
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
                        let tiles = if use_windows {
                            let tails = if preserve_vectors {
                                vector_ranges(slice, a.experts, batch)
                            } else {
                                VecDeque::new()
                            };
                            plan_windows(&plan.groups, tails, tile_rows)
                        } else {
                            Vec::new()
                        };
                        *slot = Some((plan, tiles));
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().unwrap()?;
            }
            Ok(())
        })?;
        let (plans, head_tiles): (Vec<Dispatch>, Vec<Vec<Window>>) =
            plans.into_iter().map(Option::unwrap).unzip();

        if let Some(stream) = prefetch {
            let outputs = self.run_prefetched(&xh, &all_probs, &plans, &head_tiles, stream)?;
            return Ok(ops::concatenate(&outputs, 1)?);
        }

        let mut outputs: Vec<Array> = Vec::with_capacity(a.heads);
        let weights = self.weights;
        let read = |range: Range<usize>| -> Result<_> {
            let up = weights.read_matrix("mlp.moe_mlp.W_gate_up", range.clone())?;
            let down = weights.read_matrix("mlp.moe_mlp.W_down", range)?;
            Ok((up, down))
        };
        std::thread::scope(|scope| -> Result<()> {
            const PREFETCH: usize = 6;
            type Job = (Range<usize>, SyncSender<Result<(Packed, Packed)>>);
            let (work_tx, work_rx) = sync_channel::<Job>(PREFETCH);
            let work_rx = Arc::new(Mutex::new(work_rx));
            for _ in 0..4 {
                let work_rx = Arc::clone(&work_rx);
                std::thread::Builder::new().spawn_scoped(scope, move || {
                    loop {
                        let Ok((range, result)) = work_rx.lock().unwrap().recv() else {
                            break;
                        };
                        if result.send(read(range)).is_err() {
                            break;
                        }
                    }
                })?;
            }
            drop(work_rx);

            // Only consuming the oldest bank admits another read. A slow first
            // bank must not let later readers buffer the entire layer.
            let mut jobs = expert_ranges(&plans, a.experts).map(|range| -> Result<_> {
                let (tx, rx) = sync_channel(1);
                work_tx.send((range, tx))?;
                Ok(rx)
            });
            let mut pending = jobs
                .by_ref()
                .take(PREFETCH)
                .collect::<Result<VecDeque<_>>>()?;

            for (head_idx, plan) in plans.iter().enumerate() {
                let rows = xh.index(head_idx as i32);
                let probs = all_probs.index(head_idx as i32);
                let mixed = self.run_head_affine(&rows, &probs, plan, |_| {
                    let next = pending
                        .pop_front()
                        .ok_or_else(|| anyhow::anyhow!("missing expert read"))?;
                    let (up, down) = next.recv()??;
                    if let Some(job) = jobs.next() {
                        pending.push_back(job?);
                    }
                    Ok((up.upload()?, down.upload()?))
                })?;
                if outputs.len() >= 2 {
                    outputs[outputs.len() - 2].eval()?;
                }
                outputs.push(mixed);
            }
            Ok(())
        })?;
        Ok(ops::concatenate(&outputs, 1)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_ranges_match_reference_chunks_for_sparse_experts() -> Result<()> {
        for counts in [
            [3, 0, 1, 14, 0, 11, 1, 0, 16],
            [0, 0, MAX_ROUTES, 1, 2, 3, 4, 5, 6],
            [7, MAX_ROUTES - 1, 0, MAX_ROUTES * 2, 3, 4, 3, 77, 0],
        ] {
            let mut ids: Vec<_> = counts
                .iter()
                .enumerate()
                .flat_map(|(id, &n)| std::iter::repeat_n(id as u32, n))
                .collect();
            ids.reverse();
            for batch in 1..=counts.len() + 1 {
                let mut end = 0;
                let plan = dispatch(&ids, counts.len(), 1, batch)?;
                let mut expected = VecDeque::new();
                for group in plan.groups {
                    let n = vector_tail_rows(group.tokens.len(), group.experts.len());
                    end += group.tokens.len();
                    if n > 0 {
                        expected.push_back(end - n..end);
                    }
                }
                assert_eq!(vector_ranges(&ids, counts.len(), batch), expected);
            }
        }
        Ok(())
    }

    #[test]
    fn vector_tails_keep_their_sorted_offsets_across_windows() -> Result<()> {
        // The old first group ends at expert 4. Its last five vector products
        // cross the streaming boundary between experts 3 and 4.
        let mut ids = vec![1u32; MAX_ROUTES];
        ids.extend([2, 3, 3, 4, 4]);
        ids.extend([6; 16]);
        ids.extend([8; 9]);
        ids.rotate_right(37);
        let canonical = dispatch(&ids, 12, 1, 4)?;
        let windows = dispatch_windows(&ids, 12, 1, 4)?;
        assert_eq!(canonical.restore, windows.restore);
        let parts = plan_windows(
            &windows.groups,
            vector_ranges(&ids, 12, 4),
            CONVROT_TILE_ROWS,
        );
        let mut is_vector = Vec::new();
        for (group, pieces) in windows.groups.iter().zip(parts) {
            let mut at = 0;
            for part in pieces {
                assert_eq!(part.rows.start, at);
                assert!(!part.rows.is_empty());
                let len = part.rows.len();
                if let Product::Matrix(ref tiles) = part.product {
                    assert_eq!(tiles[1], 0);
                    assert_eq!(*tiles.last().unwrap() as usize, len);
                    for tile in tiles.as_chunks::<3>().0 {
                        assert!(tile[1] < tile[2]);
                        assert!((tile[2] - tile[1]) as usize <= CONVROT_TILE_ROWS);
                        assert!(
                            group.local[at + tile[1] as usize..at + tile[2] as usize]
                                .iter()
                                .all(|&e| e == tile[0])
                        );
                    }
                }
                is_vector.extend(std::iter::repeat_n(
                    matches!(part.product, Product::Vector),
                    len,
                ));
                at = part.rows.end;
            }
            assert_eq!(at, group.tokens.len());
        }
        assert_eq!(is_vector.len(), ids.len());
        for (i, &vector) in is_vector.iter().enumerate() {
            assert_eq!(
                vector,
                (MAX_ROUTES..MAX_ROUTES + 5).contains(&i) || i >= MAX_ROUTES + 21
            );
        }
        Ok(())
    }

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
    fn top_eight_preserves_mlx_ties_saturation_and_probability_order() -> Result<()> {
        let input: Vec<_> = (0..26).map(|i| (i - 7) as f32).collect();
        let x = Array::from_slice(&input, &[2, 13, 1]);
        let w: Vec<_> = (0..512).map(|i| (i % 23 - 11) as f32 / 4.).collect();
        let router = Array::from_slice(&w, &[2, 256, 1]);
        let offsets: Vec<_> = (0..512)
            .map(|i| {
                if i < 256 {
                    0.
                } else {
                    (i % 13 - 6) as f32 * 0.25
                }
            })
            .collect();
        let bias = Array::from_slice(&offsets, &[2, 1, 256]);
        let reference = route_batched(&x, &router, &bias, 8, false)?;
        let candidate = route_batched(&x, &router, &bias, 8, true)?;
        assert_eq!(
            candidate.0.try_as_slice::<u32>()?,
            reference.0.try_as_slice::<u32>()?
        );
        assert_eq!(
            candidate.1.try_as_slice::<f32>()?,
            reference.1.try_as_slice::<f32>()?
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
        let (ids, p) = route_batched(&x, &router, &bias, 2, false)?;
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
