verus! {
    spec fn size(b: Seq<Vec<usize>>, n: int) -> nat
        decreases n,
    {
        if n <= 0 || n > b.len() { 0 }
        else { size(b, n - 1) + b[n - 1]@.len() }
    }

    spec fn partition(ids: Seq<u32>, b: Seq<Vec<usize>>, n: int) -> bool {
        &&& 0 <= n <= ids.len()
        &&& size(b, b.len() as int) == n
        &&& forall |e: int, k: int| 0 <= e < b.len() && 0 <= k < b[e]@.len() ==>
            #[trigger] b[e]@[k] < n && ids[b[e]@[k] as int] == e
        &&& forall |e: int, i: int, j: int| 0 <= e < b.len() && 0 <= i < j < b[e]@.len() ==>
            b[e]@[i] < b[e]@[j]
        &&& forall |i: int| 0 <= i < n ==> (#[trigger] ids[i] < b.len()
            && exists |k: int| 0 <= k < b[ids[i] as int]@.len() && b[ids[i] as int]@[k] == i)
    }

    proof fn empty_size(b: Seq<Vec<usize>>, n: int)
        requires
            0 <= n <= b.len(),
            forall |e: int| 0 <= e < b.len() ==> #[trigger] b[e]@.len() == 0,
        ensures size(b, n) == 0,
        decreases n,
    {
        if n > 0 { empty_size(b, n - 1); }
    }

    proof fn added_size(b: Seq<Vec<usize>>, c: Seq<Vec<usize>>, e: int, n: int)
        requires
            b.len() == c.len(),
            0 <= e < b.len(),
            0 <= n <= b.len(),
            c[e]@.len() == b[e]@.len() + 1,
            forall |j: int| 0 <= j < b.len() && j != e ==> #[trigger] c[j]@ == b[j]@,
        ensures size(c, n) == size(b, n) + (if e < n { 1int } else { 0int }),
        decreases n,
    {
        if n > 0 { added_size(b, c, e, n - 1); }
    }

    proof fn append_route(ids: Seq<u32>, b: Seq<Vec<usize>>, c: Seq<Vec<usize>>, i: int, e: int)
        requires
            partition(ids, b, i),
            i < ids.len() <= usize::MAX,
            b.len() == c.len(),
            e == ids[i] < b.len(),
            c[e]@ == b[e]@.push(i as usize),
            forall |j: int| 0 <= j < b.len() && j != e ==> #[trigger] c[j]@ == b[j]@,
        ensures partition(ids, c, i + 1),
    {
        added_size(b, c, e, c.len() as int);
        assert forall |r: int| 0 <= r < i+1 implies (#[trigger] ids[r] < c.len()
            && exists |k: int| 0 <= k < c[ids[r] as int]@.len() && c[ids[r] as int]@[k] == r) by {
            if r == i {
                assert(c[e]@[b[e]@.len() as int] == i);
            } else {
                let k = choose |k: int| 0 <= k < b[ids[r] as int]@.len() && b[ids[r] as int]@[k] == r;
                assert(c[ids[r] as int]@[k] == r);
            }
        }
    }
}
