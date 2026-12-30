#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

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

#[cfg(all(test, not(verus_keep_ghost)))]
mod tests {
    use super::{bucket_rows, can_skip_step, fits_ram_budget, plan_readers, pool_capacity};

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
}
