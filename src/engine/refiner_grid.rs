#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {
    spec fn is_valid_permutation(order: Seq<u32>, inv: Seq<u32>) -> bool {
        let n = order.len();
        &&& inv.len() == n
        &&& forall |i: int| 0 <= i < n ==> (#[trigger] order[i] as int) < n
        &&& forall |j: int| 0 <= j < n ==> (#[trigger] inv[j] as int) < n
        &&& forall |i: int| 0 <= i < n ==> inv[#[trigger] order[i] as int] as int == i
        &&& forall |j: int| 0 <= j < n ==> order[#[trigger] inv[j] as int] as int == j
    }
}

/// Invert a 3D windowed voxel ordering `order` for the MAGI-2 Preview Refiner.
/// Proved total bijection: whenever `Some(inv)` is returned, `order` and `inv` are exact
/// mutual inverses over `0..order.len()`, so reordering and restoring video tokens loses
/// or duplicates zero voxels.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires
        order.len() <= u32::MAX as usize,
    ensures
        out.is_some() ==> is_valid_permutation(order@, out.unwrap()@),
))]
pub(crate) fn invert_permutation(order: &[u32]) -> Option<Vec<u32>> {
    let n = order.len();
    let mut seen: Vec<bool> = vec![false; n];
    let mut inv: Vec<u32> = vec![0u32; n];
    let mut i: usize = 0;

    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            n == order@.len(),
            n <= u32::MAX as usize,
            seen@.len() == n,
            inv@.len() == n,
            0 <= i <= n,
            forall |k: int| 0 <= k < i ==> (#[trigger] order@[k] as int) < n,
            forall |k: int| 0 <= k < i ==> seen@[#[trigger] order@[k] as int],
            forall |k: int| 0 <= k < i ==> inv@[#[trigger] order@[k] as int] as int == k,
            forall |v: int| 0 <= v < n && #[trigger] seen@[v] ==>
                (inv@[v] as int) < i && order@[inv@[v] as int] as int == v,
        decreases n - i,
    ))]
    while i < n {
        let v = order[i] as usize;
        if v >= n {
            return None;
        }
        if seen[v] {
            return None;
        }
        seen[v] = true;
        inv[v] = i as u32;
        i += 1;
    }

    let mut j: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            n == order@.len(),
            n <= u32::MAX as usize,
            seen@.len() == n,
            inv@.len() == n,
            0 <= j <= n,
            forall |k: int| 0 <= k < n ==> (#[trigger] order@[k] as int) < n,
            forall |k: int| 0 <= k < n ==> seen@[#[trigger] order@[k] as int],
            forall |k: int| 0 <= k < n ==> inv@[#[trigger] order@[k] as int] as int == k,
            forall |v: int| 0 <= v < n && #[trigger] seen@[v] ==>
                (inv@[v] as int) < n && order@[inv@[v] as int] as int == v,
            forall |v: int| 0 <= v < j ==> #[trigger] seen@[v],
        decreases n - j,
    ))]
    while j < n {
        if !seen[j] {
            return None;
        }
        j += 1;
    }

    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall |v: int| 0 <= v < n implies (inv@[v] as int) < n && order@[inv@[v] as int] as int == v by {
            assert(seen@[v]);
        };
    }
    Some(inv)
}

/// Checked voxel count `t * h * w` bounded by `max_voxels` for the Refiner's 3D latent grid.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures
        match out {
            Some(total) => t > 0 && h > 0 && w > 0
                && (total as int) == (t as int) * (h as int) * (w as int)
                && total <= max_voxels,
            None => t == 0 || h == 0 || w == 0
                || (t as int) * (h as int) * (w as int) > max_voxels as int,
        },
))]
pub(crate) const fn refiner_voxel_count(
    t: usize,
    h: usize,
    w: usize,
    max_voxels: usize,
) -> Option<usize> {
    if t == 0 || h == 0 || w == 0 {
        return None;
    }
    let Some(th) = t.checked_mul(h) else {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert((t as int) * (h as int) * (w as int) > usize::MAX as int) by (nonlinear_arith)
                requires (t as int) * (h as int) > usize::MAX as int, w >= 1;
        }
        return None;
    };
    let Some(voxels) = th.checked_mul(w) else {
        return None;
    };
    if voxels <= max_voxels {
        Some(voxels)
    } else {
        None
    }
}

#[cfg(all(test, not(verus_keep_ghost)))]
mod tests {
    use super::{invert_permutation, refiner_voxel_count};

    #[test]
    fn inverts_valid_permutations_and_rejects_duplicates() {
        let order = [2u32, 0, 3, 1];
        let inv = invert_permutation(&order).unwrap();
        assert_eq!(inv, [1, 3, 0, 2]);
        for (i, &o) in order.iter().enumerate() {
            assert_eq!(inv[o as usize] as usize, i);
        }
        assert!(invert_permutation(&[0, 0, 1]).is_none());
        assert!(invert_permutation(&[0, 5]).is_none());
    }

    #[test]
    fn refiner_voxel_count_rejects_zero_and_overflow() {
        assert_eq!(refiner_voxel_count(17, 22, 40, 132_000), Some(14_960));
        assert_eq!(refiner_voxel_count(33, 44, 80, 132_000), Some(116_160));
        assert_eq!(refiner_voxel_count(0, 22, 40, 132_000), None);
        assert_eq!(refiner_voxel_count(usize::MAX, 2, 2, usize::MAX), None);
    }
}
