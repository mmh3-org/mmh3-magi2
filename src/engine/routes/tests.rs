use super::{RouteError, dispatch, dispatch_windows};

#[test]
fn batches_skip_cold_experts_and_restore_original_order() -> Result<(), RouteError> {
    let ids = [5, 3, 1, 0, 4, 3, 0, 5];
    let d = dispatch(&ids, 6, 2, 2)?;
    let groups = d
        .groups
        .iter()
        .map(|g| g.experts.clone())
        .collect::<Vec<_>>();
    assert_eq!(groups, [0..2, 3..5, 5..6]);
    let actual: Vec<_> = d
        .groups
        .iter()
        .flat_map(|g| {
            g.local
                .iter()
                .zip(&g.tokens)
                .map(|(&e, &t)| (e + g.experts.start as u32, t))
        })
        .collect();
    for (i, pos) in d.restore.iter().enumerate() {
        assert_eq!(actual[*pos as usize], (ids[i], (i / 2) as u32));
    }
    assert!(dispatch(&[7], 6, 1, 2).is_err());
    Ok(())
}

#[test]
fn invalid_routes_and_zero_strides_are_rejected() {
    assert!(matches!(
        dispatch(&[0, 3], 3, 1, 2),
        Err(RouteError::Expert(3))
    ));
    assert!(matches!(dispatch(&[0], 1, 0, 1), Err(RouteError::Shape)));
    assert!(matches!(dispatch(&[0], 1, 1, 0), Err(RouteError::Shape)));
}

fn agrees_with_stable_sort(ids: &[u32], count: usize, k: usize, batch: usize) {
    let plan = dispatch(ids, count, k, batch).unwrap();
    let mut order: Vec<_> = (0..ids.len()).collect();
    order.sort_by_key(|&route| ids[route]);
    assert_eq!(plan.restore.len(), order.len());
    let mut row = 0;
    let mut end = 0;
    for group in &plan.groups {
        assert!(end <= group.experts.start);
        assert!((1..=batch).contains(&group.experts.len()));
        assert!(group.experts.end <= count);
        assert_eq!(group.tokens.len(), group.local.len());
        for expert in group.experts.clone() {
            assert!(ids.contains(&(expert as u32)));
        }
        for (&token, &local) in group.tokens.iter().zip(&group.local) {
            let route = order[row];
            assert_eq!(plan.restore[route] as usize, row);
            assert_eq!(token as usize, route / k);
            assert!((local as usize) < group.experts.len());
            assert_eq!(group.experts.start + local as usize, ids[route] as usize);
            row += 1;
        }
        end = group.experts.end;
    }
    assert_eq!(row, ids.len());
}

#[test]
fn all_short_assignments_match_a_stable_sort() {
    for n in 0..=6 {
        for bits in 0..4u32.pow(n) {
            let ids: Vec<_> = (0..n).map(|i| (bits >> (2 * i)) & 3).collect();
            for k in 1..=3 {
                for batch in 1..=4 {
                    agrees_with_stable_sort(&ids, 4, k, batch);
                }
            }
        }
    }
}

#[test]
fn repeated_experts_span_multiple_metal_tiles() {
    let mut ids = vec![4; 16_384];
    ids.extend([7, 1, 7, 2, 3, 7, 1, 4]);
    agrees_with_stable_sort(&ids, 256, 8, 16);
}

#[test]
fn window_dispatch_aligns_windows_and_preserves_stable_order() -> Result<(), RouteError> {
    let ids = [5, 0, 4, 0, 5];
    let plan = dispatch_windows(&ids, 6, 1, 2)?;
    let groups: Vec<_> = plan.groups.iter().map(|g| g.experts.clone()).collect();
    // Window 2..4 is empty and skipped; windows 0..2 and 4..6 stay aligned.
    assert_eq!(groups, [0..2, 4..6]);
    for n in 0..=6 {
        for bits in 0..4u32.pow(n) {
            let ids: Vec<_> = (0..n).map(|i| (bits >> (2 * i)) & 3).collect();
            for k in 1..=3 {
                for batch in 1..=4 {
                    let p = dispatch_windows(&ids, 4, k, batch)?;
                    let mut order: Vec<_> = (0..ids.len()).collect();
                    order.sort_by_key(|&route| ids[route]);
                    let mut row = 0;
                    for g in &p.groups {
                        assert_eq!(g.experts.start % batch, 0);
                        assert_eq!(g.experts.end, (g.experts.start + batch).min(4));
                        assert!(!g.tokens.is_empty());
                        for (&token, &local) in g.tokens.iter().zip(&g.local) {
                            let route = order[row];
                            assert_eq!(p.restore[route] as usize, row);
                            assert_eq!(token as usize, route / k);
                            assert_eq!(g.experts.start + local as usize, ids[route] as usize);
                            row += 1;
                        }
                    }
                    assert_eq!(row, ids.len());
                }
            }
        }
    }
    Ok(())
}
