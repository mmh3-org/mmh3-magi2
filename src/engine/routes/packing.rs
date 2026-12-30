verus! {
    proof fn ordered(b: Seq<Vec<usize>>, p: int, q: int)
        requires 0 <= p <= q <= b.len(),
        ensures size(b, p) <= size(b, q),
        decreases q - p,
    {
        if p < q { ordered(b, p, q - 1); }
    }

    proof fn row_bounds(b: Seq<Vec<usize>>, e: int, k: int)
        requires 0 <= e < b.len(), 0 <= k < b[e]@.len(),
        ensures size(b, e) <= size(b, e) + k < size(b, e + 1) <= size(b, b.len() as int),
    {
        ordered(b, e + 1, b.len() as int);
    }

    spec fn placed(b: Seq<Vec<usize>>, r: Seq<u32>, e: int, j: int) -> bool {
        &&& r.len() == size(b, b.len() as int)
        &&& forall |a: int, k: int| #[trigger] entry(b, a, k) &&
            (a < e || (a == e && k < j))
            ==> r[b[a]@[k] as int] == size(b, a) + k
    }

    spec fn entry(b: Seq<Vec<usize>>, a: int, t: int) -> bool {
        0 <= a < b.len() && 0 <= t < b[a]@.len()
    }

    spec fn encoded(b: Seq<Vec<usize>>, tokens: Seq<u32>, local: Seq<u32>,
                    top_k: int, start: int, e: int, j: int) -> bool {
        &&& start <= e <= b.len()
        &&& tokens.len() == local.len()
        &&& tokens.len() + size(b, start) == size(b, e) + j
        &&& forall |a: int, t: int| start <= a && #[trigger] entry(b, a, t) &&
            (a < e || (a == e && t < j)) ==> {
                let p = size(b, a) + t - size(b, start);
                &&& 0 <= p < tokens.len()
                &&& tokens[p] == b[a]@[t] as int / top_k
                &&& local[p] == a - start
            }
    }

    spec fn window_aligned(gs: Seq<Group>, count: int, batch: int) -> bool {
        &&& batch > 0
        &&& forall |i: int| 0 <= i < gs.len() ==> {
            let g = #[trigger] gs[i];
            let s = g.experts.start as int;
            let e = g.experts.end as int;
            let expected_end = if s + batch <= count { s + batch } else { count };
            &&& s % batch == 0
            &&& e == expected_end
            &&& g.tokens@.len() > 0
            &&& (i > 0 ==> gs[i - 1].experts.end <= g.experts.start)
        }
    }

    spec fn last_end(gs: Seq<Group>) -> int {
        if gs.len() == 0 { 0 } else { gs.last().experts.end as int }
    }

    spec fn complete(b: Seq<Vec<usize>>, gs: Seq<Group>, top_k: int, batch: int, e: int) -> bool {
        &&& last_end(gs) <= e
        &&& size(b, e) == size(b, last_end(gs))
        &&& chain(b, gs, top_k, batch)
    }

    #[verifier::opaque]
    spec fn chain(b: Seq<Vec<usize>>, gs: Seq<Group>, top_k: int, batch: int) -> bool {
        forall |i: int| 0 <= i < gs.len() ==> {
            let g = #[trigger] gs[i];
            let start = g.experts.start as int;
            let end = g.experts.end as int;
            let prev = if i == 0 { 0int } else { gs[i - 1].experts.end as int };
            &&& prev <= start < end <= b.len()
            &&& end - start <= batch
            &&& size(b, prev) == size(b, start)
            &&& encoded(b, g.tokens@, g.local@, top_k, start, end, 0)
        }
    }

    spec fn bounded(gs: Seq<Group>, count: int, batch: int) -> bool {
        forall |i: int| 0 <= i < gs.len() ==> {
            let g = #[trigger] gs[i];
            &&& g.experts.start < g.experts.end <= count
            &&& g.experts.end - g.experts.start <= batch
            &&& g.tokens@.len() == g.local@.len()
        }
    }

    proof fn group_bounds(b: Seq<Vec<usize>>, gs: Seq<Group>, k: int, batch: int)
        requires chain(b, gs, k, batch),
        ensures bounded(gs, b.len() as int, batch),
    {
        reveal(chain);
    }

    spec fn inputs(ids: Seq<u32>, b: Seq<Vec<usize>>, count: usize, k: usize, batch: usize) -> bool {
        &&& count == b.len()
        &&& valid(ids, count as int, k as int, batch as int)
        &&& partition(ids, b, ids.len() as int)
    }

    spec fn valid(ids: Seq<u32>, count: int, k: int, batch: int) -> bool {
        &&& ids.len() <= u32::MAX
        &&& count <= u32::MAX
        &&& k > 0 && batch > 0
        &&& forall |i: int| 0 <= i < ids.len() ==> ids[i] < count
    }

    proof fn close_group(b: Seq<Vec<usize>>, gs: Seq<Group>, k: int, batch: int, g: Group)
        requires
            0 <= g.experts.start < g.experts.end <= b.len(),
            g.experts.end - g.experts.start <= batch,
            complete(b, gs, k, batch, g.experts.start as int),
            encoded(b, g.tokens@, g.local@, k, g.experts.start as int, g.experts.end as int, 0),
        ensures complete(b, gs.push(g), k, batch, g.experts.end as int),
    {
        reveal(chain);
        if gs.len() > 0 {
            assert(gs[gs.len() - 1].experts.end <= g.experts.start);
        }
    }

    proof fn start_empty(b: Seq<Vec<usize>>, k: int, batch: int)
        ensures chain(b, Seq::empty(), k, batch),
    {
        reveal(chain);
    }
}
