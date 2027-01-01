#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_verify)]
pub const PAGE_BYTES: usize = 16384;

// The page offset must match in the file and the Metal buffer before splitting the read.
#[cfg_attr(verus_keep_ghost, verus_spec(skip =>
    ensures
        skip < PAGE_BYTES,
        (address as int) % (PAGE_BYTES as int) + (skip as int)
            == (offset as int) % (PAGE_BYTES as int)
        || (address as int) % (PAGE_BYTES as int) + (skip as int)
            == (offset as int) % (PAGE_BYTES as int) + (PAGE_BYTES as int),
))]
pub(crate) const fn page_shift(offset: usize, address: usize) -> usize {
    let src = offset % PAGE_BYTES;
    let dst = address % PAGE_BYTES;
    if src >= dst {
        src - dst
    } else {
        PAGE_BYTES - (dst - src)
    }
}

// Metal views start on word boundaries. When the file offset falls between
// words, leave the view alone and let the reader use its unaligned path.
#[cfg_attr(verus_keep_ghost, verus_spec(words =>
    ensures
        (words as int) * 4 < PAGE_BYTES,
        (offset as int) % 4 != (address as int) % 4 ==> words == 0,
        (offset as int) % 4 == (address as int) % 4 ==>
            ((address as int) % (PAGE_BYTES as int) + 4 * (words as int)) % (PAGE_BYTES as int)
                == (offset as int) % (PAGE_BYTES as int),
))]
pub(crate) fn page_word_shift(offset: usize, address: usize) -> usize {
    if offset % 4 != address % 4 {
        return 0;
    }
    page_shift(offset, address) / 4
}

// Reserve the largest possible whole-element prefix before the allocator
// chooses an address. Vec also limits the allocation in bytes to isize::MAX.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures
        match out {
            Some(total) => (width == 1 || width == 4)
                && total as int == count as int + (PAGE_BYTES as int) / (width as int) - 1
                && (total as int) * (width as int) <= isize::MAX as int,
            None => (width != 1 && width != 4)
                || (count as int) * (width as int) + PAGE_BYTES as int - width as int > isize::MAX as int,
        },
))]
pub(crate) const fn packed_capacity(count: usize, width: usize) -> Option<usize> {
    if width != 1 && width != 4 {
        return None;
    }
    let spare = PAGE_BYTES / width - 1;
    if count > isize::MAX as usize / width - spare {
        None
    } else {
        Some(count + spare)
    }
}

#[cfg_attr(verus_keep_ghost, verus_spec(parts =>
    ensures
        parts.0 < PAGE_BYTES,
        parts.0 as int + parts.1 as int <= len,
        len as int - parts.0 as int - (parts.1 as int) < PAGE_BYTES,
        (parts.1 as int) % (PAGE_BYTES as int) == 0,
        parts.0 < len ==> ((offset as int) % (PAGE_BYTES as int) + (parts.0 as int)) % (PAGE_BYTES as int) == 0,
))]
pub(crate) fn page_parts(offset: usize, len: usize) -> (usize, usize) {
    let head = page_shift(0, offset);
    if head >= len {
        return (len, 0);
    }
    let rest = len - head;
    #[cfg(verus_keep_ghost)]
    proof! {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(rest as int, PAGE_BYTES as int);
    }
    (head, rest - rest % PAGE_BYTES)
}

/// Permission to spawn parallel shard reader threads (inspired by ccusage's `ReadWorkers`).
#[derive(Debug)]
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) struct ReadWorkers(usize);

/// Consumed when spawning one reader thread.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) struct ReadSlot(());

#[cfg(verus_keep_ghost)]
verus! {
    impl ReadWorkers {
        pub closed spec fn width(self) -> usize { self.0 }
    }
}

impl ReadWorkers {
    #[cfg(test)]
    pub(crate) const fn count(&self) -> usize {
        self.0
    }

    #[cfg_attr(verus_keep_ghost, verus_spec(slot =>
        ensures
            slot.is_some() == (old(self).width() > 0),
            final(self).width() + (if slot.is_some() { 1int } else { 0int }) == old(self).width(),
    ))]
    pub(crate) const fn take_slot(&mut self) -> Option<ReadSlot> {
        if self.0 == 0 {
            return None;
        }
        self.0 -= 1;
        Some(ReadSlot(()))
    }
}

/// Choose parallel shard reader count bounded by both `max_workers` and `tasks`.
#[cfg_attr(verus_keep_ghost, verus_spec(pool =>
    ensures
        pool.is_some() == (max_workers > 0 && tasks > 0),
        pool.is_some() ==> {
            let n = pool.unwrap().width();
            &&& 0 < n <= max_workers
            &&& n <= tasks
            &&& (n == max_workers || n == tasks)
        },
))]
pub(crate) const fn plan_readers(max_workers: usize, tasks: usize) -> Option<ReadWorkers> {
    if max_workers == 0 || tasks == 0 {
        return None;
    }
    if tasks < max_workers {
        Some(ReadWorkers(tasks))
    } else {
        Some(ReadWorkers(max_workers))
    }
}

/// Checked RAM budget check for pinned MoE layers + resident non-MoE cache (inspired by ccusage's `fits_count`).
#[cfg_attr(verus_keep_ghost, verus_spec(fits =>
    ensures
        fits <==> (layer_bytes > 0
            && (pinned_layers as int) * (layer_bytes as int) + (resident_bytes as int) <= (budget_bytes as int)),
))]
#[allow(dead_code)]
pub(crate) const fn fits_ram_budget(
    pinned_layers: usize,
    layer_bytes: usize,
    resident_bytes: usize,
    budget_bytes: usize,
) -> bool {
    if layer_bytes == 0 {
        return false;
    }
    let Some(moe_bytes) = pinned_layers.checked_mul(layer_bytes) else {
        return false;
    };
    let Some(total) = moe_bytes.checked_add(resident_bytes) else {
        return false;
    };
    total <= budget_bytes
}

/// Pure decision rule for adaptive First-Block Residual Step Caching.
/// Boundary steps (`0`, `1`, `total_steps - 2`, `total_steps - 1`) and `threshold_milli == 0`
/// are formally guaranteed NEVER to skip routed layers.
#[cfg_attr(verus_keep_ghost, verus_spec(skip =>
    ensures
        (threshold_milli == 0 || total_steps < 5 || step < 2 || step + 2 >= total_steps) ==> !skip,
        skip ==> (threshold_milli > 0 && 2 <= step && step + 2 < total_steps && next_acc_milli <= threshold_milli),
        skip <==> (threshold_milli > 0 && total_steps >= 5 && 2 <= step && step + 2 < total_steps && next_acc_milli <= threshold_milli),
))]
pub(crate) const fn can_skip_step(
    step: u16,
    total_steps: u16,
    threshold_milli: u32,
    next_acc_milli: u32,
) -> bool {
    if threshold_milli == 0 || total_steps < 5 {
        return false;
    }
    if step < 2 || step >= total_steps - 2 {
        return false;
    }
    next_acc_milli <= threshold_milli
}

/// Lifecycle state of one persistent zero-copy `MTLBuffer` slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[allow(dead_code)]
pub(crate) enum SlotState {
    Free,
    WorkerWriting,
    ReadyForGpu,
    GpuReading,
}

#[cfg(verus_keep_ghost)]
verus! {
    spec fn can_transition(from: SlotState, to: SlotState) -> bool {
        match (from, to) {
            (SlotState::Free, SlotState::WorkerWriting) => true,
            (SlotState::WorkerWriting, SlotState::ReadyForGpu) => true,
            (SlotState::ReadyForGpu, SlotState::GpuReading) => true,
            // Empty window shortcut: ready slot returned without GPU dispatch.
            (SlotState::ReadyForGpu, SlotState::Free) => true,
            (SlotState::GpuReading, SlotState::Free) => true,
            _ => false,
        }
    }

    spec fn worker_may_write(s: SlotState) -> bool {
        s == SlotState::WorkerWriting
    }

    spec fn gpu_may_read(s: SlotState) -> bool {
        s == SlotState::GpuReading
    }

    proof fn slot_exclusivity(s: SlotState)
        ensures !(worker_may_write(s) && gpu_may_read(s)),
    {}

    proof fn gpu_must_release_before_worker_rewrite(a: SlotState, b: SlotState)
        requires
            gpu_may_read(a),
            can_transition(a, b),
        ensures
            !worker_may_write(b),
            b == SlotState::Free,
    {}
}

/// Checked sizing for a persistent zero-copy `MTLBuffer` ring pool.
/// Guarantees enough slots for all concurrent NVMe workers + in-flight GPU dispatches + headroom.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures
        match out {
            Some(total) => workers > 0 && in_flight > 0
                && (total as int) == (workers as int) + (in_flight as int) + (headroom as int)
                && total >= workers
                && total > in_flight,
            None => workers == 0 || in_flight == 0
                || (workers as int) + (in_flight as int) + (headroom as int) > usize::MAX as int,
        },
))]
pub(crate) const fn pool_capacity(
    workers: usize,
    in_flight: usize,
    headroom: usize,
) -> Option<usize> {
    if workers == 0 || in_flight == 0 {
        return None;
    }
    let Some(active) = workers.checked_add(in_flight) else {
        return None;
    };
    active.checked_add(headroom)
}

/// Round an activation row count up to a fixed `bucket` multiple so MLX's `MTLBuffer` free-list
/// reuses a small bounded set of buffer sizes across all layers and steps.
/// Proved overflow-free and non-truncating: `n <= out < n + bucket` and `out % bucket == 0`.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires
        bucket > 0,
        (n as int) + (bucket as int) - 1 <= usize::MAX as int,
    ensures
        n <= out,
        (out as int) - (n as int) < (bucket as int),
        (out as int) % (bucket as int) == 0,
))]
pub(crate) fn bucket_rows(n: usize, bucket: usize) -> usize {
    let rem = n % bucket;
    if rem == 0 {
        n
    } else {
        let out = n + (bucket - rem);
        #[cfg(verus_keep_ghost)]
        proof! {
            let q = (n as int) / (bucket as int);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, bucket as int);
            assert((n as int) == (bucket as int) * q + (rem as int));
            assert((out as int) == (q + 1) * (bucket as int)) by (nonlinear_arith)
                requires
                    (n as int) == (bucket as int) * q + (rem as int),
                    (out as int) == (n as int) + ((bucket as int) - (rem as int));
            vstd::arithmetic::div_mod::lemma_mod_multiples_basic(q + 1, bucket as int);
        }
        out
    }
}

#[cfg_attr(verus_keep_ghost, verus_verify)]
pub const CONVROT_BUCKET: i32 = 512;

/// Small windows keep their original height. Narrowing a padded MLX dimension must be lossless.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires n > 0,
    ensures
        n <= out,
        (out as int) - (n as int) < CONVROT_BUCKET as int,
        n < CONVROT_BUCKET ==> out == n,
        n >= CONVROT_BUCKET && n <= i32::MAX - (CONVROT_BUCKET - 1) ==>
            (out as int) % (CONVROT_BUCKET as int) == 0,
))]
pub(crate) fn convrot_rows(n: i32) -> i32 {
    if n < CONVROT_BUCKET {
        return n;
    }
    let padded = bucket_rows(n as usize, CONVROT_BUCKET as usize);
    if padded > i32::MAX as usize {
        n
    } else {
        padded as i32
    }
}

#[cfg(verus_keep_ghost)]
verus! {
    // Every extra bfloat4 has exactly one writer in the last grid row.
    proof fn convrot_padding(gate: bool, rows: int, padded: int, cell: int, lane: int, turn: int)
        requires
            0 < rows < padded <= i32::MAX as int,
            padded - rows < CONVROT_BUCKET as int,
            padded % (CONVROT_BUCKET as int) == 0,
            rows * (if gate { 512int } else { 128int }) <= cell
                < padded * (if gate { 512int } else { 128int }),
            0 <= lane < 512,
            0 <= turn,
        ensures ({
            let stride = 512int;
            let width = if gate { 512int } else { 128int };
            let offset = cell - rows * width;
            &&& padded == ((rows + 511) / 512) * 512
            &&& 0 <= offset % stride < stride
            &&& 0 <= offset / stride < width
            &&& rows * width + offset % stride + (offset / stride) * stride == cell
            &&& (rows * width + lane + turn * stride == cell
                ==> lane == offset % stride && turn == offset / stride)
            &&& cell + stride < u64::MAX as int
        }),
    {
        if gate {
            assert(0 <= cell - rows * 512 < 512 * 512);
        } else {
            assert(0 <= cell - rows * 128 < 512 * 128);
        }
    }
}

/// Maximum route rows per original contiguous group chunk.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub const MAX_ROUTES: usize = 8192;

#[cfg(verus_keep_ghost)]
verus! {
    /// For sorted IDs and a single row per input, MLX 0.34.0 takes the matrix path when
    /// `B >= 16 && B / E >= 4`, and vector otherwise (zero experts never divides).
    spec fn mlx_matrix_path(rows: usize, experts: usize) -> bool {
        rows >= 16 && experts > 0 && (rows as int) / (experts as int) >= 4
    }

    proof fn full_chunk_takes_matrix(experts: usize)
        requires
            1 <= experts <= 256,
        ensures
            mlx_matrix_path(MAX_ROUTES, experts),
    {
        let max = MAX_ROUTES as int;
        assert(max == 8192);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(max, experts as int);
        let q = max / (experts as int);
        let r = max % (experts as int);
        if q < 4 {
            assert(false) by (nonlinear_arith)
                requires
                    experts >= 1,
                    experts <= 256,
                    max == 8192,
                    max == q * (experts as int) + r,
                    0 <= r < (experts as int),
                    0 <= q < 4;
        }
        assert(mlx_matrix_path(MAX_ROUTES, experts));
    }
}

/// Rows in the final incomplete `MAX_ROUTES` chunk that MLX routes to the vector path.
/// Returns `0` when there is no incomplete chunk, when experts is zero, or when the
/// final chunk selects MLX's matrix path (`B >= 16 && B / E >= 4`).
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures
        out <= rows,
        out < MAX_ROUTES,
        out == if (rows as int) % (MAX_ROUTES as int) != 0
            && experts > 0
            && !mlx_matrix_path(((rows as int) % (MAX_ROUTES as int)) as usize, experts)
        {
            ((rows as int) % (MAX_ROUTES as int)) as usize
        } else {
            0
        },
))]
#[allow(dead_code)]
pub(crate) fn vector_tail_rows(rows: usize, experts: usize) -> usize {
    let tail = rows % MAX_ROUTES;
    #[cfg(verus_keep_ghost)]
    proof! {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(rows as int, MAX_ROUTES as int);
        assert(0 <= (rows as int) % (MAX_ROUTES as int) < (MAX_ROUTES as int));
        assert(((rows as int) % (MAX_ROUTES as int)) <= (rows as int));
    }
    if tail == 0 || experts == 0 {
        return 0;
    }
    if tail >= 16 && tail / experts >= 4 {
        0
    } else {
        tail
    }
}

#[cfg(all(test, not(verus_keep_ghost)))]
mod tests {
    use super::{
        MAX_ROUTES, PAGE_BYTES, bucket_rows, can_skip_step, fits_ram_budget, packed_capacity,
        page_parts, page_shift, page_word_shift, plan_readers, pool_capacity, vector_tail_rows,
    };

    #[test]
    fn packed_capacity_counts_the_prefix_in_the_allocation_limit() {
        for width in [1, 4] {
            let limit = isize::MAX as usize / width;
            let count = limit - (PAGE_BYTES / width - 1);
            assert_eq!(packed_capacity(count, width), Some(limit));
            assert_eq!(packed_capacity(count + 1, width), None);
            assert_eq!(packed_capacity(usize::MAX, width), None);
        }
        assert_eq!(packed_capacity(32, 0), None);
        assert_eq!(packed_capacity(32, 2), None);
    }

    #[test]
    fn page_splits_cover_streamed_ranges_at_both_header_offsets() {
        for file in [0, 1, 14664, 14704, PAGE_BYTES - 1, usize::MAX] {
            for addr in [0, 1, 16, 14664, 14704, PAGE_BYTES - 4, usize::MAX] {
                let skip = page_shift(file, addr);
                let words = page_word_shift(file, addr);
                if file % 4 == addr % 4 {
                    assert_eq!(4 * words, skip);
                } else {
                    assert_eq!(words, 0);
                }
                assert!(skip < PAGE_BYTES);
                assert_eq!((addr % PAGE_BYTES + skip) % PAGE_BYTES, file % PAGE_BYTES);
            }
            for len in [
                0,
                1,
                PAGE_BYTES - 1,
                PAGE_BYTES,
                PAGE_BYTES + 7,
                16 << 20,
                usize::MAX,
            ] {
                let (head, body) = page_parts(file, len);
                assert!(head < PAGE_BYTES && head <= len);
                assert!(body.is_multiple_of(PAGE_BYTES));
                assert!(len - head - body < PAGE_BYTES);
                if body != 0 {
                    assert!((file % PAGE_BYTES + head).is_multiple_of(PAGE_BYTES));
                }
            }
        }
    }

    #[test]
    fn reader_slots_drain_exact_width() {
        let mut pool = plan_readers(4, 16).unwrap();
        assert_eq!(pool.count(), 4);
        for _ in 0..4 {
            assert!(pool.take_slot().is_some());
        }
        assert!(pool.take_slot().is_none());
        assert!(plan_readers(0, 16).is_none());
        assert_eq!(plan_readers(4, 2).unwrap().count(), 2);
    }

    #[test]
    fn ram_budget_rejects_overflow_and_excess() {
        assert!(fits_ram_budget(
            0,
            6_400_000_000,
            10_000_000_000,
            24_000_000_000
        ));
        assert!(!fits_ram_budget(
            3,
            6_400_000_000,
            10_000_000_000,
            24_000_000_000
        ));
        assert!(!fits_ram_budget(usize::MAX, 2, 0, usize::MAX));
    }

    #[test]
    fn step_cache_never_skips_boundary_steps() {
        assert!(!can_skip_step(0, 10, 220, 0));
        assert!(!can_skip_step(1, 10, 220, 0));
        assert!(can_skip_step(2, 10, 220, 127));
        assert!(!can_skip_step(2, 10, 220, 221));
        assert!(!can_skip_step(8, 10, 220, 0));
        assert!(!can_skip_step(9, 10, 220, 0));
        assert!(!can_skip_step(2, 10, 0, 0));
    }

    #[test]
    fn convrot_padding_respects_mlx_heights() {
        for (n, want) in [
            (1, 1),
            (511, 511),
            (512, 512),
            (513, 1024),
            (1023, 1024),
            (1024, 1024),
            (8193, 8704),
            (i32::MAX - 512, i32::MAX - 511),
            (i32::MAX - 511, i32::MAX - 511),
            (i32::MAX, i32::MAX),
        ] {
            assert_eq!(super::convrot_rows(n), want);
        }
    }

    #[test]
    fn slot_pool_capacity_and_bucket_rows_enforce_bounds() {
        assert_eq!(pool_capacity(8, 4, 4), Some(16));
        assert_eq!(pool_capacity(0, 4, 4), None);
        assert_eq!(pool_capacity(8, 0, 4), None);
        assert_eq!(pool_capacity(usize::MAX, 1, 0), None);
        assert_eq!(bucket_rows(0, 2048), 0);
        assert_eq!(bucket_rows(2048, 2048), 2048);
        assert_eq!(bucket_rows(2049, 2048), 4096);
        assert_eq!(bucket_rows(19_823, 2048), 20_480);
    }

    #[test]
    fn vector_tail_rows_matches_mlx_thresholds() {
        assert_eq!(vector_tail_rows(15, 1), 15);
        assert_eq!(vector_tail_rows(16, 1), 0);
        assert_eq!(vector_tail_rows(16, 4), 0);
        assert_eq!(vector_tail_rows(16, 5), 16);
        assert_eq!(vector_tail_rows(19, 5), 19);
        assert_eq!(vector_tail_rows(20, 5), 0);
        assert_eq!(vector_tail_rows(23, 5), 0);
        assert_eq!(vector_tail_rows(24, 6), 0);
        assert_eq!(vector_tail_rows(25, 6), 0);
        assert_eq!(vector_tail_rows(24, 7), 24);
        assert_eq!(vector_tail_rows(16, usize::MAX), 16);
    }

    #[test]
    fn vector_tail_rows_only_returns_incomplete_vector_chunk() {
        assert_eq!(vector_tail_rows(0, 1), 0);
        assert_eq!(vector_tail_rows(0, 256), 0);
        assert_eq!(vector_tail_rows(MAX_ROUTES, 1), 0);
        assert_eq!(vector_tail_rows(MAX_ROUTES, 256), 0);
        assert_eq!(vector_tail_rows(MAX_ROUTES * 2, 256), 0);
        assert_eq!(vector_tail_rows(MAX_ROUTES + 5, 4), 5);
        assert_eq!(vector_tail_rows(MAX_ROUTES + 15, 1), 15);
        assert_eq!(vector_tail_rows(MAX_ROUTES + 16, 1), 0);
        assert_eq!(vector_tail_rows(MAX_ROUTES + 16, 5), 16);
        assert_eq!(vector_tail_rows(MAX_ROUTES * 2 - 1, 256), 0);
        assert_eq!(vector_tail_rows(MAX_ROUTES * 3 + 12, 256), 12);
    }

    #[test]
    fn vector_tail_rows_handles_zero_experts() {
        assert_eq!(vector_tail_rows(0, 0), 0);
        assert_eq!(vector_tail_rows(1, 0), 0);
        assert_eq!(vector_tail_rows(15, 0), 0);
        assert_eq!(vector_tail_rows(16, 0), 0);
        assert_eq!(vector_tail_rows(MAX_ROUTES, 0), 0);
        assert_eq!(vector_tail_rows(MAX_ROUTES + 5, 0), 0);
    }

    #[test]
    fn every_full_chunk_takes_matrix_for_magi2_experts() {
        for experts in 1..=256 {
            assert_eq!(vector_tail_rows(MAX_ROUTES, experts), 0);
            assert_eq!(vector_tail_rows(MAX_ROUTES * 2, experts), 0);
            assert_eq!(vector_tail_rows(MAX_ROUTES + 15, experts), 15);
        }
    }

    #[test]
    fn vector_tail_rows_handles_large_rows_without_overflow() {
        let max_tail = MAX_ROUTES - 1;
        assert_eq!(usize::MAX % MAX_ROUTES, max_tail);
        assert_eq!(vector_tail_rows(usize::MAX, 1), 0);
        assert_eq!(vector_tail_rows(usize::MAX, 256), 0);
        assert_eq!(vector_tail_rows(usize::MAX, usize::MAX), max_tail);
        assert_eq!(vector_tail_rows(usize::MAX - 8186, 1), 5);
        assert_eq!(vector_tail_rows(usize::MAX - 8186, 256), 5);
        assert_eq!(vector_tail_rows(usize::MAX, 2047), 0);
        assert_eq!(vector_tail_rows(usize::MAX, 2048), max_tail);
        assert_eq!(vector_tail_rows(16, usize::MAX), 16);
    }
}
