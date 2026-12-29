verus! {
    spec fn rows(gs: Seq<Group>, n: int) -> nat
        decreases n,
    {
        if n <= 0 || n > gs.len() { 0 }
        else { rows(gs, n - 1) + gs[n - 1].tokens@.len() }
    }

    spec fn boundary(gs: Seq<Group>, n: int) -> int {
        if n == 0 { 0 } else { gs[n - 1].experts.end as int }
    }

    spec fn carries(gs: Seq<Group>, i: int, slot: int, token: int, expert: int) -> bool {
        let g = gs[i];
        let p = slot - rows(gs, i);
        &&& 0 <= p < g.tokens@.len() == g.local@.len()
        &&& g.tokens@[p] == token
        &&& g.local@[p] + g.experts.start == expert < g.experts.end
    }

    proof fn row_count(b: Seq<Vec<usize>>, gs: Seq<Group>, k: int, batch: int, n: int)
        requires chain(b, gs, k, batch), 0 <= n <= gs.len(),
        ensures rows(gs, n) == size(b, boundary(gs, n)), 0 <= boundary(gs, n) <= b.len(),
        decreases n,
    {
        reveal(chain);
        if n > 0 {
            row_count(b, gs, k, batch, n - 1);
            let g = gs[n - 1];
            assert(size(b, boundary(gs, n-1)) == size(b, g.experts.start as int));
        }
    }

    proof fn locate_group(b: Seq<Vec<usize>>, gs: Seq<Group>, k: int, batch: int,
                          n: int, e: int, j: int)
        requires
            chain(b, gs, k, batch), 0 <= n <= gs.len(), k > 0, entry(b, e, j),
            size(b, e) + j < rows(gs, n),
        ensures exists |i: int| 0 <= i < n && #[trigger] carries(gs, i,
            size(b, e) + j, b[e]@[j] as int / k, e),
        decreases n,
    {
        reveal(chain);
        assert(n > 0);
        let s = size(b, e) + j;
        let g = gs[n - 1];
        row_count(b, gs, k, batch, n - 1);
        row_count(b, gs, k, batch, n);
        if s < rows(gs, n - 1) {
            locate_group(b, gs, k, batch, n - 1, e, j);
        } else {
            row_bounds(b, e, j);
            if e < g.experts.start {
                ordered(b, e + 1, g.experts.start as int);
            }
            if e >= g.experts.end {
                ordered(b, g.experts.end as int, e);
            }
            assert(g.experts.start <= e < g.experts.end);
            assert(carries(gs, n - 1, s, b[e]@[j] as int / k, e));
        }
    }

    proof fn locate_slot(b: Seq<Vec<usize>>, n: int, slot: int)
        requires 0 <= n <= b.len(), 0 <= slot < size(b, n),
        ensures exists |e: int, j: int| #[trigger] entry(b, e, j) && size(b, e) + j == slot,
        decreases n,
    {
        if slot < size(b, n - 1) {
            locate_slot(b, n - 1, slot);
        } else {
            assert(entry(b, n - 1, slot - size(b, n - 1)));
        }
    }

    proof fn source(ids: Seq<u32>, b: Seq<Vec<usize>>, restore: Seq<u32>, r: int)
        requires
            partition(ids, b, ids.len() as int), placed(b, restore, b.len() as int, 0),
            0 <= r < ids.len(),
        ensures
            restore[r] < ids.len(),
            exists |j: int| #[trigger] entry(b, ids[r] as int, j)
                && b[ids[r] as int]@[j] == r && size(b, ids[r] as int) + j == restore[r],
    {
        let e = ids[r] as int;
        let j = choose |j: int| 0 <= j < b[e]@.len() && b[e]@[j] == r;
        assert(entry(b, e, j));
        row_bounds(b, e, j);
    }

    spec fn occupied(r: Seq<u32>, slot: int) -> bool {
        exists |x: int| 0 <= x < r.len() && r[x] == slot
    }

    spec fn stable_order(ids: Seq<u32>, r: Seq<u32>) -> bool {
        forall |x: int, y: int| 0 <= x < y < ids.len() ==>
            if ids[x] <= ids[y] { r[x] < r[y] } else { r[y] < r[x] }
    }

    spec fn lossless(ids: Seq<u32>, top_k: int, d: Dispatch) -> bool {
        let gs = d.groups@;
        let restore = d.restore@;
        &&& rows(gs, gs.len() as int) == ids.len() == restore.len()
        &&& forall |r: int| 0 <= r < ids.len() ==> #[trigger] restore[r] < ids.len()
            && exists |i: int| 0 <= i < gs.len() && #[trigger] carries(gs, i,
                restore[r] as int, r / top_k, ids[r] as int)
        &&& stable_order(ids, restore)
        &&& forall |s: int| 0 <= s < ids.len() ==> occupied(restore, s)
    }

    proof fn routing_is_lossless(ids: Seq<u32>, b: Seq<Vec<usize>>, k: int, batch: int, d: Dispatch)
        requires
            k > 0,
            partition(ids, b, ids.len() as int),
            placed(b, d.restore@, b.len() as int, 0),
            complete(b, d.groups@, k, batch, b.len() as int),
        ensures lossless(ids, k, d),
    {
        let gs = d.groups@;
        let r = d.restore@;
        row_count(b, gs, k, batch, gs.len() as int);
        assert(rows(gs, gs.len() as int) == ids.len());
        assert forall |x: int| 0 <= x < ids.len() implies #[trigger] r[x] < ids.len()
            && exists |i: int| 0 <= i < gs.len() && #[trigger] carries(gs, i, r[x] as int, x / k, ids[x] as int) by {
            source(ids, b, r, x);
            let e = ids[x] as int;
            let j = choose |j: int| #[trigger] entry(b, e, j) && b[e]@[j] == x && size(b, e) + j == r[x];
            locate_group(b, gs, k, batch, gs.len() as int, e, j);
        }
        assert forall |x: int, y: int| 0 <= x < y < ids.len() implies
            (if ids[x] <= ids[y] { r[x] < r[y] } else { r[y] < r[x] }) by {
            source(ids, b, r, x);
            source(ids, b, r, y);
            let e = ids[x] as int;
            let f = ids[y] as int;
            let j = choose |j: int| #[trigger] entry(b, e, j) && b[e]@[j] == x && size(b, e) + j == r[x];
            let t = choose |t: int| #[trigger] entry(b, f, t) && b[f]@[t] == y && size(b, f) + t == r[y];
            if e < f {
                row_bounds(b, e, j);
                ordered(b, e + 1, f);
            } else if f < e {
                row_bounds(b, f, t);
                ordered(b, f + 1, e);
            } else {
                assert(j < t);
            }
        }
        assert forall |s: int| 0 <= s < ids.len() implies occupied(r, s) by {
            locate_slot(b, b.len() as int, s);
            let (e, j) = choose |a: int, t: int| #[trigger] entry(b, a, t) && size(b, a) + t == s;
            assert(r[b[e]@[j] as int] == s);
        }
    }
    proof fn same_prefix(ids: Seq<u32>, a: Seq<u32>, b: Seq<u32>, n: int)
        requires
            a.len() == ids.len() == b.len(),
            stable_order(ids, a), stable_order(ids, b),
            forall |s: int| 0 <= s < ids.len() ==> occupied(a, s) && occupied(b, s),
            0 <= n <= ids.len(),
        ensures forall |x: int| 0 <= x < ids.len() && (a[x] < n || b[x] < n) ==> a[x] == b[x],
        decreases n,
    {
        if n > 0 {
            same_prefix(ids, a, b, n - 1);
            assert(occupied(a, n - 1) && occupied(b, n - 1));
            let i = choose |x: int| 0 <= x < a.len() && a[x] == n - 1;
            let j = choose |x: int| 0 <= x < b.len() && b[x] == n - 1;
            assert(i == j);
            assert forall |x: int| 0 <= x < ids.len() && (a[x] < n || b[x] < n)
                implies a[x] == b[x] by {
                if a[x] == n - 1 || b[x] == n - 1 { assert(x == i); }
            }
        }
    }

    proof fn batch_size_preserves_restore(ids: Seq<u32>, top_k: int, a: Dispatch, b: Dispatch)
        requires lossless(ids, top_k, a), lossless(ids, top_k, b),
        ensures a.restore@ == b.restore@,
    {
        same_prefix(ids, a.restore@, b.restore@, ids.len() as int);
        assert(a.restore@ =~= b.restore@);
    }
}
