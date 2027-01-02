#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// One contiguous same-expert row tile for grouped Metal 4 MPP MoE dispatch.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Tile {
    pub expert: u32,
    pub row_start: u32,
    pub row_end: u32,
}

#[cfg(verus_keep_ghost)]
verus! {
    spec fn sorted_experts(local: Seq<u32>, experts: int) -> bool {
        &&& local.len() <= u32::MAX
        &&& forall |i: int| 0 <= i < local.len() ==> local[i] < experts
        &&& forall |i: int, j: int| 0 <= i <= j < local.len() ==> local[i] <= local[j]
    }

    spec fn valid_tile_partition(
        tiles: Seq<Tile>,
        local: Seq<u32>,
        experts: int,
        tile_rows: int,
        covered: int,
    ) -> bool {
        &&& 0 <= covered <= local.len()
        &&& if tiles.len() == 0 {
            covered == 0
        } else {
            &&& tiles[0].row_start == 0
            &&& tiles[tiles.len() - 1].row_end == covered
        }
        &&& forall |t: int| 0 <= t < tiles.len() ==> {
            let tile = #[trigger] tiles[t];
            &&& tile.expert < experts
            &&& 0 <= tile.row_start < tile.row_end <= covered
            &&& tile.row_end - tile.row_start <= tile_rows
            &&& (t > 0 ==> tiles[t - 1].row_end == tile.row_start)
            &&& forall |r: int| tile.row_start <= r < tile.row_end ==> #[trigger] local[r] == tile.expert
        }
    }

    spec fn valid_swizzle_grid(row_tiles: u32, col_tiles: u32, band: u32) -> bool {
        &&& row_tiles > 0
        &&& col_tiles > 0
        &&& band > 0
        &&& (row_tiles as int) * (col_tiles as int) <= u32::MAX
        &&& (band as int) * (col_tiles as int) <= u32::MAX
    }
}

/// Partition sorted local expert IDs into contiguous same-expert tiles of height at most
/// `tile_rows`. Proved lossless: every route in `0..local.len()` belongs to exactly one tile
/// whose `expert` matches `local[r]`.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires
        tile_rows > 0,
        experts <= u32::MAX as usize,
        sorted_experts(local@, experts as int),
    ensures
        valid_tile_partition(out@, local@, experts as int, tile_rows as int, local@.len() as int),
))]
#[allow(unused_variables)]
pub(crate) fn plan_tiles(local: &[u32], experts: usize, tile_rows: usize) -> Vec<Tile> {
    let mut tiles: Vec<Tile> = Vec::new();
    let n = local.len();
    let mut i: usize = 0;

    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            tile_rows > 0,
            experts <= u32::MAX as usize,
            sorted_experts(local@, experts as int),
            n == local@.len(),
            0 <= i <= n,
            valid_tile_partition(tiles@, local@, experts as int, tile_rows as int, i as int),
        decreases n - i,
    ))]
    while i < n {
        let expert = local[i];
        let start = i;
        let max_end = if n - start < tile_rows {
            n
        } else {
            start + tile_rows
        };
        let mut end = start + 1;

        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                tile_rows > 0,
                experts <= u32::MAX as usize,
                sorted_experts(local@, experts as int),
                n == local@.len(),
                0 <= start < end <= max_end <= n,
                max_end - start <= tile_rows,
                expert == local@[start as int],
                expert < experts,
                forall |r: int| start <= r < end ==> #[trigger] local@[r] == expert,
            decreases max_end - end,
        ))]
        while end < max_end && local[end] == expert {
            end += 1;
        }

        let tile = Tile {
            expert,
            row_start: start as u32,
            row_end: end as u32,
        };
        tiles.push(tile);
        i = end;
    }
    tiles
}

// Banded threadgroup swizzle used by our Metal 4 MPP dense W4A8 kernel (`BAND = 8`).
// Maps linear threadgroup index `g` onto `(tg_row, tg_col)` in `[0, row_tiles) x [0, col_tiles)`.
#[cfg(verus_keep_ghost)]
verus! {
    spec fn band_swizzle_spec(g: int, row_tiles: int, col_tiles: int, band: int) -> (int, int) {
        let band_size = band * col_tiles;
        let b = g / band_size;
        let in_band = g % band_size;
        let rem_rows = row_tiles - b * band;
        let band_rows = if rem_rows < band { rem_rows } else { band };
        let tg_col = in_band / band_rows;
        let tg_row = b * band + (in_band % band_rows);
        (tg_row, tg_col)
    }

    spec fn band_unswizzle_spec(
        tg_row: int,
        tg_col: int,
        row_tiles: int,
        col_tiles: int,
        band: int,
    ) -> int {
        let b = tg_row / band;
        let r_in_band = tg_row % band;
        let rem_rows = row_tiles - b * band;
        let band_rows = if rem_rows < band { rem_rows } else { band };
        b * (band * col_tiles) + tg_col * band_rows + r_in_band
    }

    proof fn band_swizzle_is_bijection(
        g: int,
        row_tiles: int,
        col_tiles: int,
        band: int,
    )
        requires
            row_tiles > 0,
            col_tiles > 0,
            band > 0,
            0 <= g < row_tiles * col_tiles,
        ensures ({
            let (r, c) = band_swizzle_spec(g, row_tiles, col_tiles, band);
            &&& 0 <= r < row_tiles
            &&& 0 <= c < col_tiles
            &&& band_unswizzle_spec(r, c, row_tiles, col_tiles, band) == g
        }),
    {
        let band_size = band * col_tiles;
        let b = g / band_size;
        let in_band = g % band_size;
        let rem_rows = row_tiles - b * band;
        let band_rows = if rem_rows < band { rem_rows } else { band };
        assert(band_size > 0) by (nonlinear_arith) requires band > 0, col_tiles > 0, band_size == band * col_tiles;
        assert(b >= 0 && 0 <= in_band < band_size && b * band_size + in_band == g) by (nonlinear_arith)
            requires band_size > 0, g >= 0, b == g / band_size, in_band == g % band_size;
        assert(b * band < row_tiles) by (nonlinear_arith)
            requires b * band_size <= g, g < row_tiles * col_tiles, band_size == band * col_tiles, col_tiles > 0;
        assert(0 < band_rows <= band && band_rows <= rem_rows);
        assert(in_band < band_rows * col_tiles) by (nonlinear_arith)
            requires
                g == b * (band * col_tiles) + in_band,
                g < row_tiles * col_tiles,
                in_band < band * col_tiles,
                rem_rows == row_tiles - b * band,
                band_rows == (if rem_rows < band { rem_rows } else { band }),
                col_tiles > 0;
        let c = in_band / band_rows;
        let r_in_band = in_band % band_rows;
        let r = b * band + r_in_band;
        assert(0 <= c < col_tiles && 0 <= r_in_band < band_rows && c * band_rows + r_in_band == in_band) by (nonlinear_arith)
            requires band_rows > 0, 0 <= in_band < band_rows * col_tiles, c == in_band / band_rows, r_in_band == in_band % band_rows;
        assert(0 <= r < row_tiles);
        assert(r / band == b && r % band == r_in_band) by (nonlinear_arith)
            requires band > 0, b >= 0, 0 <= r_in_band < band_rows, band_rows <= band, r == b * band + r_in_band;
        assert(b * (band * col_tiles) + c * band_rows + r_in_band == g) by (nonlinear_arith)
            requires band_size == band * col_tiles, b * band_size + in_band == g, c * band_rows + r_in_band == in_band;
    }

    proof fn band_unswizzle_is_inverse(
        tg_row: int,
        tg_col: int,
        row_tiles: int,
        col_tiles: int,
        band: int,
    )
        requires
            row_tiles > 0,
            col_tiles > 0,
            band > 0,
            0 <= tg_row < row_tiles,
            0 <= tg_col < col_tiles,
        ensures ({
            let g = band_unswizzle_spec(tg_row, tg_col, row_tiles, col_tiles, band);
            &&& 0 <= g < row_tiles * col_tiles
            &&& band_swizzle_spec(g, row_tiles, col_tiles, band) == (tg_row, tg_col)
        }),
    {
        let band_size = band * col_tiles;
        let b = tg_row / band;
        let r_in_band = tg_row % band;
        let rem_rows = row_tiles - b * band;
        let band_rows = if rem_rows < band { rem_rows } else { band };
        let in_band = tg_col * band_rows + r_in_band;
        let g = b * band_size + in_band;
        assert(b >= 0 && 0 <= r_in_band < band && b * band + r_in_band == tg_row) by (nonlinear_arith)
            requires band > 0, tg_row >= 0, b == tg_row / band, r_in_band == tg_row % band;
        assert(0 <= r_in_band < band_rows && 0 < band_rows <= band);
        assert(0 <= in_band < band_rows * col_tiles && in_band < band_size) by (nonlinear_arith)
            requires
                0 <= tg_col < col_tiles,
                0 <= r_in_band < band_rows,
                band_rows <= band,
                in_band == tg_col * band_rows + r_in_band,
                band_size == band * col_tiles;
        assert(0 <= g < row_tiles * col_tiles) by (nonlinear_arith)
            requires
                col_tiles > 0,
                band > 0,
                b >= 0,
                band_rows > 0,
                b * band + band_rows <= row_tiles,
                0 <= in_band < band_rows * col_tiles,
                band_size == band * col_tiles,
                g == b * band_size + in_band;
        assert(g / band_size == b && g % band_size == in_band) by (nonlinear_arith)
            requires band_size > 0, b >= 0, 0 <= in_band < band_size, g == b * band_size + in_band;
        assert(in_band / band_rows == tg_col && in_band % band_rows == r_in_band) by (nonlinear_arith)
            requires band_rows > 0, tg_col >= 0, 0 <= r_in_band < band_rows, in_band == tg_col * band_rows + r_in_band;
    }
}

#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires
        valid_swizzle_grid(row_tiles, col_tiles, band),
        (g as int) < (row_tiles as int) * (col_tiles as int),
    ensures
        out.0 < row_tiles,
        out.1 < col_tiles,
        (out.0 as int, out.1 as int) == band_swizzle_spec(g as int, row_tiles as int, col_tiles as int, band as int),
))]
#[allow(dead_code)]
pub(crate) const fn band_swizzle(g: u32, row_tiles: u32, col_tiles: u32, band: u32) -> (u32, u32) {
    let band_size = band * col_tiles;
    #[cfg(verus_keep_ghost)]
    proof! {
        band_swizzle_is_bijection(g as int, row_tiles as int, col_tiles as int, band as int);
        assert((band_size as int) > 0) by (nonlinear_arith)
            requires band > 0, col_tiles > 0, band_size as int == (band as int) * (col_tiles as int);
    }
    let b = g / band_size;
    let in_band = g % band_size;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert((b as int) * (band as int) < (row_tiles as int)) by (nonlinear_arith)
            requires
                (band_size as int) > 0,
                (b as int) == (g as int) / (band_size as int),
                (g as int) < (row_tiles as int) * (col_tiles as int),
                (band_size as int) == (band as int) * (col_tiles as int),
                col_tiles > 0;
    }
    let rem_rows = row_tiles - b * band;
    let band_rows = if rem_rows < band { rem_rows } else { band };
    let tg_col = in_band / band_rows;
    let tg_row = b * band + (in_band % band_rows);
    (tg_row, tg_col)
}

#[cfg_attr(verus_keep_ghost, verus_spec(g =>
    requires
        valid_swizzle_grid(row_tiles, col_tiles, band),
        tg_row < row_tiles,
        tg_col < col_tiles,
    ensures
        (g as int) < (row_tiles as int) * (col_tiles as int),
        (g as int) == band_unswizzle_spec(tg_row as int, tg_col as int, row_tiles as int, col_tiles as int, band as int),
        band_swizzle_spec(g as int, row_tiles as int, col_tiles as int, band as int) == (tg_row as int, tg_col as int),
))]
#[allow(dead_code)]
pub(crate) const fn band_unswizzle(
    tg_row: u32,
    tg_col: u32,
    row_tiles: u32,
    col_tiles: u32,
    band: u32,
) -> u32 {
    let b = tg_row / band;
    let r_in_band = tg_row % band;
    #[cfg(verus_keep_ghost)]
    proof! {
        band_unswizzle_is_inverse(
            tg_row as int,
            tg_col as int,
            row_tiles as int,
            col_tiles as int,
            band as int,
        );
        assert((b as int) * (band as int) + (r_in_band as int) == (tg_row as int)) by (nonlinear_arith)
            requires
                band > 0,
                (b as int) == (tg_row as int) / (band as int),
                (r_in_band as int) == (tg_row as int) % (band as int);
    }
    let rem_rows = row_tiles - b * band;
    let band_rows = if rem_rows < band { rem_rows } else { band };
    let band_size = band * col_tiles;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert((tg_col as int) * (band_rows as int) + (r_in_band as int) < (band_rows as int) * (col_tiles as int)) by (nonlinear_arith)
            requires
                (tg_col as int) < (col_tiles as int),
                (r_in_band as int) < (band_rows as int);
        assert((b as int) * (band_size as int) + (tg_col as int) * (band_rows as int) + (r_in_band as int)
               < (row_tiles as int) * (col_tiles as int)) by (nonlinear_arith)
            requires
                col_tiles > 0,
                (b as int) * (band as int) + (band_rows as int) <= (row_tiles as int),
                (tg_col as int) * (band_rows as int) + (r_in_band as int) < (band_rows as int) * (col_tiles as int),
                (band_size as int) == (band as int) * (col_tiles as int);
    }
    b * band_size + tg_col * band_rows + r_in_band
}

/// Flatten verified tiles into `[num_tiles, 3]` u32 metadata for Metal kernel dispatch.
#[cfg(not(verus_keep_ghost))]
pub(crate) fn pack_tile_words(tiles: &[Tile]) -> Vec<u32> {
    let mut words = Vec::with_capacity(tiles.len() * 3);
    for t in tiles {
        words.push(t.expert);
        words.push(t.row_start);
        words.push(t.row_end);
    }
    words
}

#[cfg(all(test, not(verus_keep_ghost)))]
mod tests {
    use super::{Tile, band_swizzle, band_unswizzle, plan_tiles};

    #[test]
    fn partitions_sorted_experts_without_crossing_boundaries() {
        let local = [0, 0, 0, 1, 1, 1, 1, 1, 3];
        let tiles = plan_tiles(&local, 4, 3);
        assert_eq!(
            tiles,
            vec![
                Tile {
                    expert: 0,
                    row_start: 0,
                    row_end: 3
                },
                Tile {
                    expert: 1,
                    row_start: 3,
                    row_end: 6
                },
                Tile {
                    expert: 1,
                    row_start: 6,
                    row_end: 8
                },
                Tile {
                    expert: 3,
                    row_start: 8,
                    row_end: 9
                },
            ]
        );
    }

    #[test]
    fn swizzle_round_trips_non_multiple_band_grid() {
        let (rows, cols, band) = (157, 80, 8);
        for g in 0..(rows * cols) {
            let (r, c) = band_swizzle(g, rows, cols, band);
            assert_eq!(band_unswizzle(r, c, rows, cols, band), g);
        }
    }
}

// The Metal output index packs 64 heads of width 128 in a uint.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub const MAX_ATTENTION_ROWS: i32 = 524_287;
const _: () = assert!(MAX_ATTENTION_ROWS as u32 == u32::MAX / (64 * 128));

// At 6,144 output channels MLX splits the reduction if it sees only one row tile.
#[cfg_attr(verus_keep_ghost, verus_spec(eligible =>
    ensures eligible == (33 <= rows <= 262143),
))]
pub(crate) const fn attention_output_rows(rows: i32) -> bool {
    rows >= 33 && rows <= i32::MAX / 8192
}

#[cfg_attr(verus_keep_ghost, verus_spec(threads =>
    requires 33 <= rows <= 262143,
    ensures
        0 < threads <= 50331648,
        (threads as int) == ((rows as int + 31) / 32) * 48 * 128,
        threads % 128 == 0,
))]
pub(crate) const fn attention_output_threads(rows: i32) -> i32 {
    ((rows + 31) / 32) * 48 * 128
}

#[cfg(verus_keep_ghost)]
verus! {
    proof fn attention_output_partition(rows:int)
        requires 33 <= rows <= 262143,
        ensures
            512int / (((rows + 31) / 32) * (6144int / 32)) <= 1,
            rows * 8192 <= i32::MAX as int,
    {
        let tiles = ((rows + 31) / 32) * 192;
        assert(384 <= tiles);
        assert(512int / tiles <= 1) by (nonlinear_arith) requires tiles >= 384;
    }

    proof fn attention_output_offsets(
        rows:int, tile:int, head:int, sg:int, half:int, r:int, lane:int, tap:int,
    )
        requires
            33 <= rows <= 262143, 0 <= tile < (rows + 31) / 32,
            0 <= head < 48, 0 <= sg < 4, 0 <= half < 2,
            0 <= r < 32, 0 <= lane < 16, lane % 4 == 0, 0 <= tap < 8192,
        ensures ({
            let col = head * 128 + sg * 32 + half * 16 + lane;
            let row = tile * 32 + r;
            let src = if row < rows { row } else { rows - 1 };
            &&& tile * 32 < rows
            &&& 0 <= col && col + 3 < 6144
            &&& 0 <= src * 8192 + tap < rows * 8192
            &&& 0 <= (col + 3) * 8192 + tap < 6144 * 8192
            &&& row < rows ==> 0 <= row * 6144 + col <= rows * 6144 - 4
        }),
    {}
}

#[cfg(test)]
#[test]
fn attention_output_preserves_short_mlx_reductions() {
    for rows in 1..=4097 {
        let groups = ((rows + 31) / 32) * (6144 / 32);
        assert_eq!(attention_output_rows(rows), rows >= 13 && 512 / groups <= 1);
        if attention_output_rows(rows) {
            assert_eq!(
                attention_output_threads(rows) / 128,
                ((rows + 31) / 32) * 48
            );
        }
    }
    assert_eq!(attention_output_threads(262_143), 50_331_648);
    assert!(attention_output_rows(262_143));
    for rows in [i32::MIN, -1, 0, 262_144, i32::MAX] {
        assert!(!attention_output_rows(rows));
    }
}

// MLX v0.32.2 on M5 Max uses a vector reduction below 13 rows for K=6144 and N=10240.
#[cfg_attr(verus_keep_ghost, verus_spec(matrix =>
    ensures matrix == (13 <= rows <= MAX_ATTENTION_ROWS),
))]
pub(crate) const fn qkv_matrix_rows(rows: i32) -> bool {
    rows >= 13 && rows <= MAX_ATTENTION_ROWS
}

#[cfg_attr(verus_keep_ghost, verus_spec(threads =>
    requires 13 <= rows <= MAX_ATTENTION_ROWS,
    ensures
        0 < threads <= 167772160,
        (threads as int) == ((rows as int + 31) / 32) * 80 * 128,
        threads % 128 == 0,
))]
pub(crate) const fn qkv_grid_threads(rows: i32) -> i32 {
    ((rows + 31) / 32) * 80 * 128
}

#[cfg(verus_keep_ghost)]
verus! {
    // The MLX split-K dispatcher targets 512 threadgroups. One row tile already uses 320.
    proof fn qkv_single_partition(rows: int)
        requires 13 <= rows <= MAX_ATTENTION_ROWS as int,
        ensures 512int / (((rows + 31) / 32) * (10240int / 32)) <= 1,
    {
        let tiles = ((rows + 31) / 32) * 320;
        assert(320 <= tiles);
        assert(512int / tiles <= 1) by (nonlinear_arith) requires tiles >= 320;
    }

    #[verifier::bit_vector]
    proof fn qkv_tile_writer(tid: u32, part: u32, row: u32, col: u32)
        requires tid < 128u32, part < 8u32, row < 32u32, col < 32u32,
        ensures ({
            let lane = tid & 31u32;
            let y = ((lane & 16u32) >> 2u32) | ((lane >> 1u32) & 3u32);
            let x = (lane & 1u32) | ((lane >> 2u32) & 2u32);
            let r = y + (part >> 2u32) * 16u32 + ((part >> 1u32) & 1u32) * 8u32;
            let c = (tid >> 5u32) * 8u32 + (part & 1u32) * 4u32 + x;
            let owner = ((col >> 3u32) << 5u32) | ((row & 4u32) << 2u32)
                | ((col & 2u32) << 2u32) | ((row & 3u32) << 1u32) | (col & 1u32);
            let item = ((row >> 3u32) << 1u32) | ((col >> 2u32) & 1u32);
            &&& r < 32u32 && c < 32u32 && r * 32u32 + c < 1024u32
            &&& owner < 128u32 && item < 8u32
            &&& (r == row && c == col) <==> (tid == owner && part == item)
        }),
    {}

    #[verifier::bit_vector]
    proof fn qkv_packed_cell(row: u32, lane: u32, item: u32)
        requires row < 32u32, lane < 32u32, item < 4u32,
        ensures ({
            let slot = (lane & 1u32) | ((row & 3u32) << 1u32) | ((lane & 2u32) << 2u32) | ((row & 4u32) << 2u32);
            let pair = ((row >> 4u32) * 8u32 + (lane >> 2u32)) * 32u32 + slot;
            let dst = (pair * 2u32 + ((row >> 3u32) & 1u32)) * 4u32 + item;
            let col = (lane << 2u32) | item;
            let read_lane = ((row & 4u32) << 2u32) | (col & 8u32)
                | ((row & 3u32) << 1u32) | ((col >> 2u32) & 1u32);
            let expected = ((row >> 4u32) << 11u32) | ((col >> 4u32) << 8u32)
                | (read_lane << 3u32) | ((row & 8u32) >> 1u32) | (col & 3u32);
            &&& col == lane * 4u32 + item && col < 128u32
            &&& dst < 4096u32
            &&& slot < 32u32 && pair < 512u32
            &&& dst == expected
        }),
    {}

    proof fn qkv_head_offsets(head: int, rows: int, tile: int, r: int, lane: int)
        requires
            0 <= head < 80, 13 <= rows <= MAX_ATTENTION_ROWS as int,
            0 <= tile < (rows + 31) / 32, 0 <= r < 32, 0 <= lane < 32,
        ensures ({
            let t = tile * 32 + r;
            let padded = ((rows + 31) / 32) * 32;
            let half_tile = (head % 8) * (padded / 16) + t / 16;
            &&& 0 <= t < padded <= 524288
            &&& 0 <= (head * 128 + 127) * 6144 + 6143 < 10240 * 6144
            &&& 0 <= half_tile < padded / 2
            &&& half_tile == (head % 8) * (padded / 16) + tile * 2 + r / 16
            &&& head < 64 && t < rows ==> (head * rows + t) * 32 + lane < rows * 2048
        }),
    {
        let padded = ((rows + 31) / 32) * 32;
        assert(0 <= (head % 8) * (padded / 16) <= 7 * (padded / 16)) by (nonlinear_arith)
            requires 0 <= head % 8 < 8, 32 <= padded;
        assert(head < 64 ==> head * rows <= 63 * rows) by (nonlinear_arith)
            requires 0 <= head, 13 <= rows;
    }
}

#[cfg(test)]
#[test]
fn qkv_keeps_vector_reductions_and_bounds_the_launch() {
    for rows in [0, 1, 8, 9, 12, MAX_ATTENTION_ROWS + 1, i32::MAX] {
        assert!(!qkv_matrix_rows(rows));
    }
    for rows in [13, 31, 32, 33, 65, 30955, MAX_ATTENTION_ROWS] {
        assert!(qkv_matrix_rows(rows));
        let blocks = (rows as u32).div_ceil(32);
        assert_eq!(qkv_grid_threads(rows) as u32, blocks * 80 * 128);
        assert_eq!(attention_bank_elements(rows) as u32, blocks * 8 * 4096);
    }
}

#[cfg_attr(verus_keep_ghost, verus_spec(elements =>
    requires 1 <= rows <= MAX_ATTENTION_ROWS,
    ensures
        0 < elements <= 536870912,
        elements % 32768 == 0,
        (elements as int / 8) % 256 == 0,
        rows as int <= (elements as int) / 1024 < rows as int + 32,
))]
pub(crate) const fn attention_bank_elements(rows: i32) -> i32 {
    ((rows + 31) / 32) * 32768
}

#[cfg(verus_keep_ghost)]
verus! {
    spec fn score_distance(a: int, b: int) -> int {
        if a < b { b - a } else { a - b }
    }

    // Positive scaling preserves the winner. Use common fixed-point units for
    // exact and rounded scores, with a separate extreme rank for each infinity.
    proof fn attention_block_maximum(
        scaled: Seq<int>, rounded: Seq<int>, winner: int, floor: int, prior: int,
    )
        requires
            scaled.len() == 32, rounded.len() == 32, 0 <= winner < 32,
            forall|i: int| 0 <= i < 32 ==> {
                let x = #[trigger] scaled[i];
                let y = scaled[winner];
                let a = rounded[i];
                let b = rounded[winner];
                &&& x <= y
                &&& x == y ==> a == b
                &&& score_distance(x, a) <= score_distance(x, b)
                &&& score_distance(y, b) <= score_distance(y, a)
            },
        ensures ({
            let top = if rounded[winner] > floor { rounded[winner] } else { floor };
            let next = if top > prior { top } else { prior };
            &&& next >= prior && next >= floor
            &&& forall|i: int| 0 <= i < 32 ==> next >= rounded[i]
            &&& next == prior || next == floor || next == rounded[winner]
            &&& rounded[winner] < floor <= prior ==> next == prior
        }),
    {
        assert forall|i: int| 0 <= i < 32 implies rounded[i] <= rounded[winner] by {
            assert(scaled[i] <= scaled[winner]);
        }
    }

    proof fn attention_head_group(head: int, padded: int, start: int, cell: int)
        requires
            0 <= head < 64, 32 <= padded <= 524288,
            0 <= start <= padded - 32, 0 <= cell < 4096,
        ensures ({
            let offset = (head / 8) * padded * 128 + start * 128 + cell;
            &&& 0 <= head / 8 < 8
            &&& 0 <= offset < padded * 1024 <= 536870912
        }),
    {
        assert(0 <= head / 8 <= 7);
        assert(0 <= (head / 8) * padded <= 7 * padded) by (nonlinear_arith)
            requires 0 <= head / 8 <= 7, 32 <= padded;
    }

    proof fn attention_query_tile(rows: int, row: int, tile: int, group: int, local: int)
        requires
            1 <= rows <= MAX_ATTENTION_ROWS as int, 0 <= row < rows,
            0 <= tile < (rows + 63) / 64, 0 <= group < 4, 0 <= local < 16,
        ensures
            0 <= row / 64 < (rows + 63) / 64,
            0 <= row / 16 % 4 < 4,
            0 <= row % 16 < 16,
            row / 64 * 64 + row / 16 % 4 * 16 + row % 16 == row,
            (tile * 64 + group * 16 + local == row)
                <==> (tile == row / 64 && group == row / 16 % 4 && local == row % 16),
            tile * 64 + group * 16 + local < 524288,
            row * 8192 + 8191 <= u32::MAX as int,
    {}

    // Each packed uint4 has one writer among 128 threads, even in the masked block.
    proof fn attention_shared_fragment(
        half: int, d: int, lane: int, component: int, thread_id: int, pass: int,
    )
        requires
            0 <= half < 2, 0 <= d < 8, 0 <= lane < 32, 0 <= component < 8,
            0 <= thread_id < 128, 0 <= pass < 4,
        ensures ({
            let cell = half * 2048 + d * 256 + lane * 8 + component;
            let fragment = cell / 8;
            &&& 0 <= cell < 4096
            &&& fragment == half * 256 + d * 32 + lane
            &&& cell % 8 == component
            &&& 0 <= fragment < 512 <= 512 + fragment < 1024
            &&& 0 <= fragment / 128 < 4
            &&& 0 <= fragment % 128 < 128
            &&& fragment / 128 * 128 + fragment % 128 == fragment
            &&& ((pass * 128 + thread_id == fragment)
                <==> (pass == fragment / 128 && thread_id == fragment % 128))
        }),
    {}

    // A 16 by 16 fragment shares the upper two sign factors of the rotation.
    #[verifier::bit_vector]
    proof fn rotation_fragment_sign(k: u32, col: u32)
        requires k < 256u32, col < 256u32,
        ensures ({
            let m = k ^ col;
            let low = (k & 15u32) ^ (col & 15u32);
            let high = (k & 240u32) ^ (col & 240u32);
            let base = ((low & 3u32) == 3u32) != ((low & 12u32) == 12u32);
            let flip = ((high & 48u32) == 48u32) != ((high & 192u32) == 192u32);
            (base != flip) == (((((m & 3u32) == 3u32) != ((m & 12u32) == 12u32))
                != ((m & 48u32) == 48u32)) != ((m & 192u32) == 192u32))
        }),
    {}

    #[verifier::bit_vector]
    proof fn rotation_column_pair(k: u32, col: u32)
        requires k < 256u32, col < 256u32, col & 64u32 == 0u32,
        ensures ({
            let a = k ^ col;
            let b = k ^ (col | 64u32);
            let opposite = ((a & 192u32) == 192u32) != ((b & 192u32) == 192u32);
            &&& (a & 63u32) == (b & 63u32)
            &&& opposite == ((k >= 128u32) != (col >= 128u32))
        }),
    {}

    #[verifier::bit_vector]
    proof fn rotation_lane_sign(lane: u32, item: u32, d: u32, col: u32)
        requires
            lane < 32u32, item < 8u32,
            d < 256u32, col < 256u32,
            d & 15u32 == 0u32, col & 15u32 == 0u32,
        ensures ({
            let row = ((lane & 16u32) >> 2u32) | ((lane >> 1u32) & 3u32);
            let x = (lane & 1u32) * 4u32 + ((lane >> 3u32) & 1u32) * 8u32;
            let r = row + 8u32 * (item / 4u32);
            let c = x + item % 4u32;
            let low = (r as u32) ^ (c as u32);
            let tap = ((d + r) as u32) ^ ((col + c) as u32);
            let negative = ((low & 3u32) == 3u32) != ((low & 12u32) == 12u32);
            let flip = ((d ^ col) & 48u32) == 48u32;
            &&& r < 16u32 && c < 16u32
            &&& (lane * 8u32 + item) < 256u32
            &&& (negative != flip) == ((((tap & 3u32) == 3u32)
                != ((tap & 12u32) == 12u32)) != ((tap & 48u32) == 48u32))
        }),
    {}

    // Within each 64-term panel the low six bits select the same signs.
    #[verifier::bit_vector]
    proof fn rotation_panel_signs(k: u32, col: u32)
        requires k < 256u32, col < 256u32, col & 64u32 == 0u32,
        ensures ({
            let a = k ^ col;
            let b = k ^ (col | 64u32);
            let flip_a = ((a & 48u32) == 48u32) != ((a & 192u32) == 192u32);
            let flip_b = ((b & 48u32) == 48u32) != ((b & 192u32) == 192u32);
            let flip = (a & 48u32) == 48u32;
            let upper = col >= 128u32;
            let negative_a = if upper { k >= 64u32 && k < 128u32 } else { k >= 192u32 };
            let negative_b = if upper { k < 64u32 } else { k >= 128u32 && k < 192u32 };
            &&& (a & 63u32) == (b & 63u32)
            &&& flip_a == (flip != negative_a)
            &&& flip_b == (flip != negative_b)
        }),
    {}

    // Track the signs of the four panels. Floating-point rounding is checked on the device.
    proof fn rotation_accumulator_signs(a: int, b: int, c: int, d: int, upper: bool)
        ensures ({
            let first = if upper { -a } else { a };
            let prefix = if upper { -(first + b) } else { first + b };
            let left = if upper { prefix + c } else { -(prefix + c) };
            let right = if upper { -prefix + c } else { -(-prefix + c) };
            let sum_a = if upper { left + d } else { -(left + d) };
            let sum_b = right + d;
            &&& sum_a == (if upper { a - b + c + d } else { a + b + c - d })
            &&& sum_b == (if upper { -a + b + c + d } else { a + b - c + d })
        }),
    {
        if upper {} else {}
    }

    // A uint4 in either bank holds both groups of four BF16 values for one SIMD lane.
    #[verifier::bit_vector]
    proof fn rotation_tile_writer(index: u32)
        requires index < 8192u32,
        ensures ({
            let lane = (index >> 3u32) & 31u32;
            let page = (index >> 8u32) & 1u32;
            let part = index >> 9u32;
            let y = ((lane & 16u32) >> 2u32) | ((lane >> 1u32) & 3u32);
            let x = ((lane & 1u32) << 2u32) | (lane & 8u32);
            let row = (page << 4u32) | y | ((index & 4u32) << 1u32);
            let col = (part << 4u32) | x | (index & 3u32);
            let writer = ((row & 4u32) << 2u32) | (col & 8u32)
                | ((row & 3u32) << 1u32) | ((col >> 2u32) & 1u32);
            let offset = (((col >> 4u32) * 2u32 + (row >> 4u32)) * 32u32 + writer) * 8u32
                + ((row & 8u32) >> 1u32) + (col & 3u32);
            &&& row < 32u32
            &&& col < 256u32
            &&& (index >> 3u32) == (part * 2u32 + page) * 32u32 + lane
            &&& offset == index
        }),
    {}

    #[verifier::bit_vector]
    proof fn rotation_tile_reader(row: u32, col: u32)
        requires row < 32u32, col < 256u32,
        ensures ({
            let lane = ((row & 4u32) << 2u32) | (col & 8u32)
                | ((row & 3u32) << 1u32) | ((col >> 2u32) & 1u32);
            let index = ((col >> 4u32) << 9u32) | ((row >> 4u32) << 8u32)
                | (lane << 3u32) | ((row & 8u32) >> 1u32) | (col & 3u32);
            let thread = (index >> 3u32) & 31u32;
            let y = ((thread & 16u32) >> 2u32) | ((thread >> 1u32) & 3u32);
            let x = ((thread & 1u32) << 2u32) | (thread & 8u32);
            &&& index < 8192u32
            &&& (index >> 3u32) == ((col >> 4u32) * 2u32 + (row >> 4u32)) * 32u32 + lane
            &&& 16u32 * ((index >> 8u32) & 1u32) + y + ((index & 4u32) << 1u32) == row
            &&& 16u32 * (index >> 9u32) + x + (index & 3u32) == col
        }),
    {}

    proof fn expert_weight_planes(
        expert: int, group: int, band: int, x: int, y: int, first: int, slot: int, pair: int, half: int,
    )
        requires
            0 <= expert < 256, 0 <= group < 16, 0 <= band < 8,
            0 <= x < 16, x % 4 == 0, 0 <= y < 8,
            0 <= first < 16, 0 <= slot < 2, 0 <= pair < 2, 0 <= half < 2,
        ensures ({
            let k = 32 * first + 16 * slot;
            let up = expert * 4096 + band * 256 + group * 16 + y;
            let down = expert * 512 + group * 32 + y;
            let cold = band * 256 + k + x;
            let up_word = (up * 512 + k + x) / 4 + pair * 262144 + half * 1024;
            let down_word = (down * 2048 + cold) / 4 + pair * 8192 + half * 4096;
            &&& k / 16 == 2 * first + slot
            &&& k / 32 == first && k % 32 == 16 * slot
            &&& 0 <= k + x <= 508
            &&& 4 * up_word == (up + 2048 * pair + 8 * half) * 512 + k + x
            &&& up_word / 524288 == expert && 0 <= up_word < 134217728
            &&& first < 8 ==> cold / 256 == band && cold % 256 <= 252
            &&& first < 8 ==> 4 * down_word == (down + 16 * pair + 8 * half) * 2048 + cold
            &&& first < 8 ==> down_word / 262144 == expert && 0 <= down_word < 67108864
        }),
    {}

    proof fn expert_band_offsets(expert: int, group: int, band: int, step: int, lane: int)
        requires
            0 <= expert < 256, 0 <= group < 16, 0 <= band < 8,
            0 <= step < 16, 0 <= lane < 16,
        ensures ({
            let k = band * 256 + step * 16 + lane;
            let up = expert * 4096 + band * 256 + group * 16 + lane;
            let out = expert * 512 + group * 32 + lane;
            &&& 0 <= k < 2048
            &&& k / 16 == band * 16 + step
            &&& k % 16 == lane
            &&& up / 4096 == expert == (up + 2048) / 4096
            &&& out / 512 == expert == (out + 16) / 512
            &&& (up + 2048) * 512 + 511 < 536870912
            &&& (out + 16) * 2048 + k < 268435456
        }),
    {}

    #[verifier::bit_vector]
    proof fn expert_down_writer(tid: u32, item: u32, row: u32, col: u32, live: u32)
        requires
            tid < 512u32, item < 32u32, row < live, live <= 32u32, col < 512u32,
        ensures ({
            let lane = tid & 31u32;
            let y = ((lane & 16u32) >> 2u32) | ((lane >> 1u32) & 3u32);
            let x = ((lane & 1u32) << 2u32) | (lane & 8u32);
            let r = 16u32 * (item >> 4u32) + y + 8u32 * ((item >> 2u32) & 1u32);
            let c = 32u32 * (tid >> 5u32) + 16u32 * ((item >> 3u32) & 1u32) + x + (item & 3u32);
            let owner = (col & 480u32) | ((row & 4u32) << 2u32) | (col & 8u32)
                | ((row & 3u32) << 1u32) | ((col >> 2u32) & 1u32);
            let element = (row & 16u32) | ((col & 16u32) >> 1u32)
                | ((row & 8u32) >> 1u32) | (col & 3u32);
            &&& r < 32u32 && c < 512u32
            &&& owner < 512u32 && element < 32u32
            &&& (r < live && r == row && c == col) <==> (tid == owner && item == element)
        }),
    {}

    proof fn rotation_column_layout(group: int, part: int, y: int, x: int, row: int, col: int)
        requires
            0 <= group < 16, 0 <= part < 2, 0 <= y < 16, 0 <= x < 16,
            0 <= row < 32, 0 <= col < 256,
        ensures ({
            let block = group % 8;
            let r = group / 8 * 16 + y;
            let c = block / 4 * 128 + block % 4 * 16 + part * 64 + x;
            let owner = row / 16 * 8 + col / 128 * 4 + (col / 16) % 4;
            &&& 0 <= r < 32
            &&& 0 <= c < 256
            &&& (c / 64) % 2 == part
            &&& 0 <= owner < 16
            &&& (r == row && c == col) <==> (group == owner && part == (col / 64) % 2
                    && y == row % 16 && x == col % 16)
        }),
    {}

    #[verifier::bit_vector]
    proof fn attention_reads_the_written_cell(index: u32)
        requires index < 4096u32,
        ensures ({
            let pair = index >> 3u32;
            let lane = pair & 31u32;
            let y = ((lane & 16u32) >> 2u32) | ((lane >> 1u32) & 3u32);
            let x = ((lane & 1u32) << 2u32) | (lane & 8u32);
            let row = ((pair >> 8u32) << 4u32) | y | ((index & 4u32) << 1u32);
            let col = (((pair >> 5u32) & 7u32) << 4u32) | x | (index & 3u32);
            let read_lane = ((row & 4u32) << 2u32) | (col & 8u32)
                | ((row & 3u32) << 1u32) | ((col >> 2u32) & 1u32);
            let recovered = ((row >> 4u32) << 11u32) | ((col >> 4u32) << 8u32)
                | (read_lane << 3u32) | ((row & 8u32) >> 1u32) | (col & 3u32);
            &&& row < 32u32
            &&& col < 128u32
            &&& recovered == index
        }),
    {}

    #[verifier::bit_vector]
    proof fn attention_covers_the_block(row: u32, col: u32)
        requires row < 32u32, col < 128u32,
        ensures ({
            let lane = ((row & 4u32) << 2u32) | (col & 8u32)
                | ((row & 3u32) << 1u32) | ((col >> 2u32) & 1u32);
            let index = ((row >> 4u32) << 11u32) | ((col >> 4u32) << 8u32)
                | (lane << 3u32) | ((row & 8u32) >> 1u32) | (col & 3u32);
            let pair = index >> 3u32;
            let slot = pair & 31u32;
            let y = ((slot & 16u32) >> 2u32) | ((slot >> 1u32) & 3u32);
            let x = ((slot & 1u32) << 2u32) | (slot & 8u32);
            &&& index < 4096u32
            &&& ((pair >> 8u32) << 4u32) | y | ((index & 4u32) << 1u32) == row
            &&& (((pair >> 5u32) & 7u32) << 4u32) | x | (index & 3u32) == col
        }),
    {}
}

#[cfg_attr(verus_keep_ghost, verus_verify)]
pub const PROJECTION_ROWS: usize = 2048;

#[cfg_attr(verus_keep_ghost, verus_spec(matrix =>
    ensures
        matrix <= rows,
        matrix % 2048 != 1,
        rows % 2048 == 1 ==> matrix + 1 == rows,
        rows % 2048 != 1 ==> matrix == rows,
))]
pub(crate) const fn projection_matrix_rows(rows: usize) -> usize {
    if rows % PROJECTION_ROWS == 1 {
        rows - 1
    } else {
        rows
    }
}

#[cfg(verus_keep_ghost)]
verus! {
    // MLX selects split K with 16-wide blocks before using 32-wide
    // blocks to choose the number of partitions for an unbatched FP32 product.
    spec fn takes_split_k(m: int, n: int, k: int) -> bool {
        &&& 2 <= m && 2 <= n
        &&& ((m + 15) / 16) * ((n + 15) / 16) <= 1024
        &&& k / 16 >= 8
        &&& k >= m && k >= n
    }

    proof fn projection_dispatch(rows: int)
        requires
            2 <= rows <= PROJECTION_ROWS,
        ensures
            takes_split_k(rows, 24, 24576),
            takes_split_k(rows, 64, 6144),
            ((rows + 31) / 32) * ((64int + 31) / 32) == 2 * ((rows + 31) / 32),
            (6144int / 16) / (2 * ((rows + 31) / 32)) == 192int / ((rows + 31) / 32),
    {
        let groups = (rows + 15) / 16;
        assert(1 <= groups <= 128);
        assert((64int + 15) / 16 == 4);
        assert((24int + 15) / 16 == 2);
        assert(groups * 4 <= 1024);
        assert(groups * 2 <= 1024);
        assert(takes_split_k(rows, 64, 6144));
        assert(takes_split_k(rows, 24, 24576));
        let blocks = (rows + 31) / 32;
        assert(1 <= blocks <= 64);
        assert((6144int / 16) == 384);
        assert(384int / (2 * blocks) == 192int / blocks) by (nonlinear_arith)
            requires 1 <= blocks <= 64;
    }

    // The pinned non-TF32 split-K rule rounds this quotient up to a power of
    // two, capped at 32. Its single-row matrix-vector path is separate.
    proof fn stream_projection_splits(rows: int)
        requires
            2 <= rows <= PROJECTION_ROWS,
        ensures
            (24576int / 16) / (((rows + 31) / 32) * ((24int + 31) / 32)) > 16,
            32int * 768 == 24576,
    {
        let blocks = (rows + 31) / 32;
        assert(1 <= blocks <= 64);
        assert((24576int / 16) == 1536);
        assert(((24int + 31) / 32) == 1);
        assert((((rows + 31) / 32) * ((24int + 31) / 32)) == blocks);
        assert(1536int / blocks > 16) by (nonlinear_arith)
            requires 1 <= blocks <= 64;
    }
}

#[cfg_attr(verus_keep_ghost, verus_spec(parts =>
    ensures
        parts == 4 || parts == 8 || parts == 16 || parts == 32,
        2 <= rows <= 2048 ==> (parts == 32 || parts >= 192int / (((rows as int) + 31) / 32)),
        2 <= rows <= 2048 ==> (parts as int) / 2 < 192int / (((rows as int) + 31) / 32),
))]
pub(crate) const fn gate_partitions(rows: usize) -> usize {
    if rows == 0 || rows > PROJECTION_ROWS {
        return 4;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        let den = ((rows as int) + 31) / 32;
        assert(1 <= den <= 64);
        assert(192int / den >= 3) by (nonlinear_arith)
            requires 1 <= den <= 64;
    }
    let blocks = (rows - 1) / 32 + 1;
    let ratio = 192 / blocks;
    if ratio > 16 {
        32
    } else if ratio > 8 {
        16
    } else if ratio > 4 {
        8
    } else {
        4
    }
}

#[cfg(verus_keep_ghost)]
verus! {
    spec fn half(starts: Seq<int>, row: int, low: int, stride: int) -> int {
        if row >= starts[low + stride] { low + stride } else { low }
    }

    spec fn contains_row(starts: Seq<int>, row: int, low: int, span: int) -> bool {
        &&& 0 <= low
        &&& low + span <= 16
        &&& starts[low] <= row
        &&& low + span < 16 ==> row < starts[low + span]
    }

    proof fn narrow_bank(starts: Seq<int>, row: int, low: int, stride: int)
        requires
            starts.len() == 16,
            stride > 0,
            contains_row(starts, row, low, 2 * stride),
        ensures
            0 <= low + stride < 16,
            contains_row(starts, row, half(starts, row, low, stride), stride),
    {}

    spec fn bank_for_row(starts: Seq<int>, row: int) -> int {
        let a = half(starts, row, 0, 8);
        let b = half(starts, row, a, 4);
        let c = half(starts, row, b, 2);
        half(starts, row, c, 1)
    }

    // The 16 buffers represent one logical concatenation. The four comparisons
    // must select an in-bounds row with exactly the original global index.
    proof fn restore_bank_matches_concatenation(starts: Seq<int>, total: int, row: int)
        requires
            starts.len() == 16,
            starts[0] == 0,
            0 <= row < total,
        ensures ({
            let bank = bank_for_row(starts, row);
            let local = row - starts[bank];
            let end = if bank == 15 { total } else { starts[bank + 1] };
            &&& 0 <= bank < 16
            &&& 0 <= local < end - starts[bank]
            &&& starts[bank] + local == row
        }),
    {
        let a = half(starts, row, 0, 8);
        let b = half(starts, row, a, 4);
        let c = half(starts, row, b, 2);
        narrow_bank(starts, row, 0, 8);
        narrow_bank(starts, row, a, 4);
        narrow_bank(starts, row, b, 2);
        narrow_bank(starts, row, c, 1);
    }

    proof fn restore_bank_recovers_source(
        starts: Seq<int>, total: int, source: int, row: int,
    )
        requires
            starts.len() == 16,
            starts[0] == 0,
            starts[15] < total,
            forall|i: int, j: int| 0 <= i <= j < 16 ==> starts[i] <= starts[j],
            0 <= source < 16,
            0 <= row < total,
            starts[source] <= row,
            source < 15 ==> row < starts[source + 1],
        ensures
            bank_for_row(starts, row) == source,
    {
        restore_bank_matches_concatenation(starts, total, row);
        let bank = bank_for_row(starts, row);
        if bank < source {
            assert(starts[bank + 1] <= starts[source]);
        }
        if source < bank {
            assert(starts[source + 1] <= starts[bank]);
        }
    }
}

// MLX chooses its reduction for each 2,048-row chunk. A final chunk
// with at most 32 rows can split the 6,144-channel down projection.
#[cfg_attr(verus_keep_ghost, verus_spec(eligible =>
    ensures eligible == (0 < rows <= 262143 && (rows % 2048 == 0 || rows % 2048 >= 33)),
))]
pub(crate) const fn outer_matrix_rows(rows: i32) -> bool {
    if rows <= 0 || rows > i32::MAX / 8192 {
        return false;
    }
    let tail = rows % PROJECTION_ROWS as i32;
    tail == 0 || tail >= 33
}

// QKV packs the key and value banks in global 32-row tiles. Only the
// final text tile may end before its last row.
#[cfg_attr(verus_keep_ghost, verus_spec(eligible =>
    ensures eligible == (
        32 <= video && 32 <= audio && 13 <= text
        && video % 32 == 0 && audio % 32 == 0
        && video as int + audio as int + text as int <= MAX_ATTENTION_ROWS as int
    ),
))]
pub(crate) const fn modal_qkv_rows(video: i32, audio: i32, text: i32) -> bool {
    video >= 32
        && audio >= 32
        && text >= 13
        && video % 32 == 0
        && audio % 32 == 0
        && video as i64 + audio as i64 + text as i64 <= MAX_ATTENTION_ROWS as i64
}

#[cfg(verus_keep_ghost)]
verus! {
    proof fn modal_qkv_tile(video: int, audio: int, text: int, row: int, head: int, lane: int)
        requires
            video >= 32, audio >= 32, text >= 13,
            video % 32 == 0, audio % 32 == 0,
            video + audio + text <= MAX_ATTENTION_ROWS as int,
            0 <= row < video + audio + text, 0 <= head < 80, 0 <= lane < 128,
        ensures ({
            let first = (row / 32) * 32;
            let group = if first < video {0int} else if first < video + audio {1int} else {2int};
            &&& (group == 0 <==> row < video)
            &&& (group == 1 <==> video <= row < video + audio)
            &&& (group == 2 <==> row >= video + audio)
            &&& 0 <= group * 10240 + head * 128 + lane < 30720
            &&& 0 <= group * 128 + lane < 384
        }),
    {
        assert((video + audio) % 32 == 0);
    }

    proof fn outer_projection_tail(rows: int, start: int)
        requires
            0 < rows <= 262143, rows % 2048 == 0 || rows % 2048 >= 33,
            0 <= start < rows, start % 2048 == 0,
        ensures ({
            let n = if rows - start < 2048 { rows - start } else { 2048int };
            &&& 33 <= n <= 2048
            &&& 512int / (((n + 31) / 32) * 1024) <= 1
            &&& 512int / (((n + 31) / 32) * 192) <= 1
        }),
    {
        let n = if rows - start < 2048 { rows - start } else { 2048int };
        assert((rows - start) % 2048 == rows % 2048);
        assert(33 <= n <= 2048);
        attention_output_partition(n);
        let groups = ((n + 31) / 32) * 1024;
        assert(512int / groups <= 1) by (nonlinear_arith) requires groups >= 2048;
    }

    proof fn outer_projection_bounds(rows: int, gate: bool, column: int, sg: int, half: int, lane: int)
        requires
            33 <= rows <= 32768, 0 <= column < (if gate { 256int } else { 48int }),
            0 <= sg < 4, 0 <= half < 2, 0 <= lane < 16,
        ensures ({
            let cols = if gate { 256int } else { 48int };
            let threads = ((rows + 31) / 32) * cols * 128;
            let channel = if gate { (column * 4 + sg) * 16 + half * 16384 + lane }
                          else { (column * 4 + sg) * 32 + half * 16 + lane };
            &&& 0 < threads <= 33554432
            &&& rows * 16384 <= i32::MAX as int
            &&& gate ==> 0 <= channel < 32768 && channel * 6144 + 6143 < 32768 * 6144
            &&& !gate ==> 0 <= channel < 6144 && channel * 16384 + 16383 < 6144 * 16384
        }),
    {
        if gate {} else {}
    }
}

#[cfg(test)]
#[test]
fn outer_projections_preserve_the_mlx_reduction_for_every_tail() {
    for rows in 1..=4 * 2048 {
        let last = 1 + (rows - 1) % 2048;
        let matches = [32768, 6144].into_iter().all(|width| {
            let groups = ((last + 31) / 32) * (width / 32);
            last >= 13 && 512 / groups <= 1
        });
        assert_eq!(outer_matrix_rows(rows), matches, "rows {rows}");
    }
    for rows in [0, -1, i32::MIN, i32::MAX] {
        assert!(!outer_matrix_rows(rows));
    }
    for n in [33, 224, 267, 30464, 32768, 59136] {
        assert!(outer_matrix_rows(n));
    }
}

#[cfg(test)]
#[test]
fn grouped_qkv_never_lends_a_tile_to_the_next_group() {
    for sizes in [
        [30464, 224, 267],
        [32, 32, 13],
        [59136, 416, 225],
        [96, 64, 192],
    ] {
        let [v, a, t] = sizes;
        assert!(modal_qkv_rows(v, a, t));
        let group = |row| i32::from(row >= v) + i32::from(row >= v + a);
        for row in 0..v + a + t {
            assert_eq!(group(row), group(row / 32 * 32));
        }
    }
    for [v, a, t] in [
        [32, 32, 12],
        [31, 33, 13],
        [64, 95, 33],
        [33, 31, 33],
        [0, 64, 33],
        [64, 0, 33],
        [32, 32, 0],
        [32, 32, -1],
        [32, 32, i32::MAX],
        [i32::MAX, 32, 33],
        [32, i32::MIN, 33],
        [524256, 32, 32],
    ] {
        assert!(!modal_qkv_rows(v, a, t));
    }
}

// MLX splits the 4096-column gate product across K for 64 rows or fewer.
// The 2048-row schedule applies to the whole input and each modality separately.
#[cfg_attr(verus_keep_ghost, verus_spec(eligible =>
    ensures eligible == (0 < rows <= 262143 && (rows % 2048 == 0 || rows % 2048 >= 65)),
))]
pub(crate) const fn mlp_matrix_rows(rows: i32) -> bool {
    if rows <= 0 || rows > i32::MAX / 8192 {
        return false;
    }
    let tail = rows % (PROJECTION_ROWS as i32);
    tail == 0 || tail >= 65
}

#[cfg(verus_keep_ghost)]
verus! {
    proof fn mlp_projection_tail(rows: int, first: int)
        requires
            0 < rows <= 262143,
            rows % 2048 == 0 || rows % 2048 >= 65,
            0 <= first < rows,
            first % 2048 == 0,
        ensures ({
            let m = if first + 2048 <= rows {2048int} else {rows-first};
            &&& 65 <= m <= 2048
            &&& 512int / (((m+31)/32)*128) <= 1
            &&& 512int / (((m+31)/32)*192) <= 1
            &&& 512int / (((rows+31)/32)*256) <= 1
        }),
    {
        let m = if first + 2048 <= rows {2048int} else {rows-first};
        if rows-first < 2048 {
            assert((rows-first)%2048 == rows%2048);
        }
        assert(65 <= m <= rows);
        let groups = (m+31)/32;
        let total = (rows+31)/32;
        assert(groups >= 3 && total >= groups);
        assert(512int/(groups*128)<=1) by (nonlinear_arith) requires groups>=3;
        assert(512int/(groups*192)<=1) by (nonlinear_arith) requires groups>=3;
        assert(512int/(total*256)<=1) by (nonlinear_arith) requires total>=3;
    }

    proof fn mlp_modality_row(start:int, len:int, row:int, previous_tiles:int, other:int)
        requires
            0 <= start, 0 < len, start+len <= 262143,
            start <= row < start + len, 0 <= previous_tiles,
        ensures ({
            let slot = previous_tiles + (row-start)/32;
            let first = start + (slot-previous_tiles)*32;
            &&& previous_tiles <= slot < previous_tiles+(len+31)/32
            &&& start <= first <= row < first + 32
            &&& row == first + (row-start)%32
            &&& (start+32*other <= row < start+32*other+32)
                    ==> previous_tiles+other == slot
        }),
    {
        if start+32*other <= row < start+32*other+32 {
            assert(other == (row-start)/32);
        }
    }

    proof fn mlp_column_slot(slot:int, group:int)
        requires 0<=slot<128, 0<=group<4,
        ensures ({
            let part=slot%4;
            let unit=if part<2 {slot/2 + part} else {slot/4};
            let index=unit*4+group;
            if part<2 {
                &&& 0<=index<256
                &&& 4*(unit/2) + unit%2 == slot
                &&& 0<=index*32/512<16
                &&& (index*32)%512+32<=512
            } else {
                &&& 0<=index<128
                &&& unit*4+part==slot
                &&& 0<=index*16 && index*16+16<=2048
            }
        }),
    {}

    proof fn mlp_grid_bounds(video:int,audio:int,text:int)
        requires 65<=video, 65<=audio, 65<=text, video+audio+text<=262143,
        ensures ({
            let tiles=(video+31)/32+(audio+31)/32+(text+31)/32;
            let rows=video+audio+text;
            &&& 0<tiles*128*128<=i32::MAX
            &&& 0<tiles*48*128<=i32::MAX
            &&& 0<((rows+15)/16)*32*256<=i32::MAX
            &&& 0<rows*8192<=i32::MAX
        }),
    {}

    proof fn mlp_rotated_columns(sg:int, half:int, lane:int)
        requires 0<=sg<8, 0<=half<2, 0<=lane<32,
        ensures ({
            let col=(sg/4)*8+sg%4+half*4;
            &&& 0<=col<16
            &&& (col/8)*4+col%4==sg
            &&& (col/4)%2==half
            &&& 0<=col*32+lane<512
        }),
    {}
}

#[cfg(test)]
mod projection_tests {
    use super::{PROJECTION_ROWS, gate_partitions, projection_matrix_rows};

    #[test]
    fn split_k_matches_the_pinned_mlx_rule_at_every_tail() {
        for rows in 2..=PROJECTION_ROWS {
            let group_count = rows.div_ceil(32) * 64_usize.div_ceil(32);
            let ratio = (6144 / 16) / group_count;
            assert_eq!(
                gate_partitions(rows),
                ratio.next_power_of_two().clamp(2, 32)
            );
            assert_eq!(
                projection_matrix_rows(rows + PROJECTION_ROWS),
                rows + PROJECTION_ROWS
            );
        }
        for m in [0, PROJECTION_ROWS, 2 * PROJECTION_ROWS] {
            assert_eq!(projection_matrix_rows(m), m);
            assert_eq!(projection_matrix_rows(m + 1), m);
            assert_eq!(projection_matrix_rows(m + 2), m + 2);
        }
    }
}

#[cfg(verus_keep_ghost)]
verus! {
    proof fn residual_rms_order(slot: int, tid: int)
        requires
            0 <= slot < 12, 0 <= tid < 512,
        ensures ({
            let quartet = 512 * slot + tid;
            let original = (slot % 2) * 512 + tid;
            &&& quartet % 1024 == original
            &&& quartet / 1024 == slot / 2
            &&& original / 32 == (slot % 2) * 16 + tid / 32
            &&& 0 <= original / 32 < 32
            &&& original % 32 == tid % 32
        }),
    {}

    proof fn residual_quartet(quarter: int)
        requires 0 <= quarter < 6144,
        ensures ({
            let stream = quarter / 1536;
            let j = (quarter % 1536) / 512;
            let tid = quarter % 512;
            &&& 0 <= stream < 4
            &&& 0 <= j < 3
            &&& 0 <= tid < 512
            &&& (3 * stream + j) * 512 + tid == quarter
            &&& quarter < 1536 ==> stream == 0
        }),
    {}

    proof fn residual_group(v: int, a: int, t: int, row: int, shared: bool)
        requires
            0 < v, 0 <= a, 0 <= t, v + a + t <= i32::MAX as int,
            0 <= row < v + a + t,
        ensures ({
            let group = if shared { 0int } else {
                (if row >= v { 1int } else { 0int }) + (if row >= v + a { 1int } else { 0int })
            };
            &&& 0 <= group < (if shared { 1int } else { 3int })
            &&& !shared ==> ((group == 0) <==> row < v)
            &&& !shared ==> ((group == 1) <==> v <= row < v + a)
            &&& !shared ==> ((group == 2) <==> v + a <= row)
            &&& row * 6144 + 6143 < u64::MAX as int
        }),
    {}
}
