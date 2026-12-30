#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

use std::ops::Range;

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
include!("routes/partition.rs");
#[cfg(verus_keep_ghost)]
include!("routes/packing.rs");
#[cfg(verus_keep_ghost)]
include!("routes/round_trip.rs");

#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) struct Group {
    pub experts: Range<usize>,
    pub tokens: Vec<u32>,
    pub local: Vec<u32>,
}

#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) struct Dispatch {
    pub groups: Vec<Group>,
    pub restore: Vec<u32>,
}

#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug)]
pub(crate) enum RouteError {
    Shape,
    Expert(u32),
}

impl std::fmt::Display for RouteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Expert(id) => write!(f, "invalid router index {id}"),
            Self::Shape => f.write_str("invalid expert routing dimensions"),
        }
    }
}

impl std::error::Error for RouteError {}

#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures
        match out {
            Ok(b) => b.len() == experts && partition(ids@, b@, ids.len() as int),
            Err(RouteError::Expert(id)) => id >= experts && ids@.contains(id),
            Err(RouteError::Shape) => false,
        },
))]
fn buckets(ids: &[u32], experts: usize) -> Result<Vec<Vec<usize>>, RouteError> {
    let mut bins = vec![Vec::new(); experts];
    let mut i = 0;
    #[cfg(verus_keep_ghost)]
    proof! { empty_size(bins@, experts as int); }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            bins.len() == experts,
            partition(ids@, bins@, i as int),
        decreases ids.len() - i,
    ))]
    while i < ids.len() {
        let expert = ids[i] as usize;
        if expert >= experts {
            return Err(RouteError::Expert(ids[i]));
        }
        #[cfg(verus_keep_ghost)]
        let before: Ghost<Seq<Vec<usize>>> = verus_exec_expr!(Ghost(bins@));
        bins[expert].push(i);
        #[cfg(verus_keep_ghost)]
        proof! { append_route(ids@, before@, bins@, i as int, expert as int); }
        i += 1;
    }
    Ok(bins)
}

#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures
        match out {
            Ok(d) => valid(ids@, count as int, top_k as int, batch as int)
                && bounded(d.groups@, count as int, batch as int)
                && lossless(ids@, top_k as int, d),
            Err(_) => !valid(ids@, count as int, top_k as int, batch as int),
        },
))]
pub(crate) fn dispatch(
    ids: &[u32],
    count: usize,
    top_k: usize,
    batch: usize,
) -> Result<Dispatch, RouteError> {
    if top_k == 0 || batch == 0 || ids.len() > u32::MAX as usize || count > u32::MAX as usize {
        return Err(RouteError::Shape);
    }
    let bins = buckets(ids, count)?;
    let mut restore = vec![0u32; ids.len()];
    let mut groups = vec![];
    let mut i = 0;
    let mut sorted = 0usize;
    #[cfg(verus_keep_ghost)]
    proof! { start_empty(bins@, top_k as int, batch as int); }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            inputs(ids@, bins@, count, top_k, batch),
            i <= count,
            sorted == size(bins@, i as int),
            placed(bins@, restore@, i as int, 0),
            complete(bins@, groups@, top_k as int, batch as int, i as int),
        decreases count - i,
    ))]
    while i < count {
        if bins[i].is_empty() {
            i += 1;
            continue;
        }
        let start = i;
        let mut tokens = vec![];
        let mut local = vec![];
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                inputs(ids@, bins@, count, top_k, batch),
                start <= i <= count,
                start < count, bins[start as int]@.len() > 0, i - start <= batch,
                sorted == size(bins@, i as int),
                placed(bins@, restore@, i as int, 0),
                encoded(bins@, tokens@, local@, top_k as int, start as int, i as int, 0),
            decreases count - i,
        ))]
        while i < count && i - start < batch && !bins[i].is_empty() {
            let mut j = 0;
            #[cfg_attr(verus_keep_ghost, verus_spec(
                invariant
                    inputs(ids@, bins@, count, top_k, batch),
                    start <= i < count,
                    0 < bins[i as int]@.len(), j <= bins[i as int]@.len(),
                    sorted == size(bins@, i as int) + j,
                    placed(bins@, restore@, i as int, j as int),
                    encoded(bins@, tokens@, local@, top_k as int, start as int, i as int, j as int),
                decreases bins[i as int].len() - j,
            ))]
            while j < bins[i].len() {
                let route = bins[i][j];
                #[cfg(verus_keep_ghost)]
                proof! { row_bounds(bins@, i as int, j as int); }
                restore[route] = sorted as u32;
                sorted += 1;
                tokens.push((route / top_k) as u32);
                local.push((i - start) as u32);
                j += 1;
            }
            i += 1;
        }
        let group = Group {
            experts: start..i,
            tokens,
            local,
        };
        #[cfg(verus_keep_ghost)]
        proof! { close_group(bins@, groups@, top_k as int, batch as int, group); }
        groups.push(group);
    }
    let plan = Dispatch { groups, restore };
    #[cfg(verus_keep_ghost)]
    proof! {
        group_bounds(bins@, plan.groups@, top_k as int, batch as int);
        routing_is_lossless(ids@, bins@, top_k as int, batch as int, plan);
    }
    Ok(plan)
}

/// Pack routes into fixed aligned windows `[w * batch .. min((w + 1) * batch, count))`,
/// skipping only completely empty windows. Proved lossless, stable-ordered, and window-aligned:
/// every emitted group matches a static file offset known before routing runs.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures
        match out {
            Ok(d) => valid(ids@, count as int, top_k as int, batch as int)
                && bounded(d.groups@, count as int, batch as int)
                && window_aligned(d.groups@, count as int, batch as int)
                && lossless(ids@, top_k as int, d),
            Err(_) => !valid(ids@, count as int, top_k as int, batch as int),
        },
))]
pub(crate) fn dispatch_windows(
    ids: &[u32],
    count: usize,
    top_k: usize,
    batch: usize,
) -> Result<Dispatch, RouteError> {
    if top_k == 0 || batch == 0 || ids.len() > u32::MAX as usize || count > u32::MAX as usize {
        return Err(RouteError::Shape);
    }
    let bins = buckets(ids, count)?;
    let mut restore = vec![0u32; ids.len()];
    let mut groups: Vec<Group> = vec![];
    let mut start = 0usize;
    let mut sorted = 0usize;
    #[cfg(verus_keep_ghost)]
    proof! { start_empty(bins@, top_k as int, batch as int); }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            inputs(ids@, bins@, count, top_k, batch),
            start <= count,
            start < count ==> (start as int) % (batch as int) == 0,
            sorted == size(bins@, start as int),
            placed(bins@, restore@, start as int, 0),
            complete(bins@, groups@, top_k as int, batch as int, start as int),
            window_aligned(groups@, count as int, batch as int),
        decreases count - start,
    ))]
    while start < count {
        let end = if count - start < batch {
            count
        } else {
            start + batch
        };
        let mut tokens = vec![];
        let mut local = vec![];
        let mut i = start;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                inputs(ids@, bins@, count, top_k, batch),
                start <= i <= end <= count,
                end as int == (if count - start < batch { count as int } else { start + batch }),
                end - start <= batch,
                start < end,
                (start as int) % (batch as int) == 0,
                sorted == size(bins@, i as int),
                placed(bins@, restore@, i as int, 0),
                encoded(bins@, tokens@, local@, top_k as int, start as int, i as int, 0),
            decreases end - i,
        ))]
        while i < end {
            let mut j = 0usize;
            #[cfg_attr(verus_keep_ghost, verus_spec(
                invariant
                    inputs(ids@, bins@, count, top_k, batch),
                    start <= i < end <= count,
                    j <= bins[i as int]@.len(),
                    sorted == size(bins@, i as int) + j,
                    placed(bins@, restore@, i as int, j as int),
                    encoded(bins@, tokens@, local@, top_k as int, start as int, i as int, j as int),
                decreases bins[i as int].len() - j,
            ))]
            while j < bins[i].len() {
                let route = bins[i][j];
                #[cfg(verus_keep_ghost)]
                proof! { row_bounds(bins@, i as int, j as int); }
                restore[route] = sorted as u32;
                sorted += 1;
                tokens.push((route / top_k) as u32);
                local.push((i - start) as u32);
                j += 1;
            }
            i += 1;
        }
        if !tokens.is_empty() {
            let group = Group {
                experts: start..end,
                tokens,
                local,
            };
            #[cfg(verus_keep_ghost)]
            proof! {
                close_group(bins@, groups@, top_k as int, batch as int, group);
            }
            groups.push(group);
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            if end < count {
                assert(end == start + batch);
                let q = (start as int) / (batch as int);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(start as int, batch as int);
                assert((start as int) == (batch as int) * q);
                assert((end as int) == (q + 1) * (batch as int)) by (nonlinear_arith)
                    requires (start as int) == (batch as int) * q, (end as int) == (start as int) + (batch as int);
                vstd::arithmetic::div_mod::lemma_mod_multiples_basic(q + 1, batch as int);
            }
        }
        start = end;
    }
    let plan = Dispatch { groups, restore };
    #[cfg(verus_keep_ghost)]
    proof! {
        group_bounds(bins@, plan.groups@, top_k as int, batch as int);
        routing_is_lossless(ids@, bins@, top_k as int, batch as int, plan);
    }
    Ok(plan)
}

#[cfg(test)]
mod tests;
