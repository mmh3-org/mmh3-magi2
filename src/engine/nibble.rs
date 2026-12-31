#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {
    spec fn xor_affine_nibble_spec(word: u32, idx: u8) -> int {
        ((((word ^ 0x8888_8888u32) >> ((idx * 4u8) as u32)) & 0x0fu32) as i8) - 8i8
    }
}

/// Direct signed 4-bit nibble unpack matching `unpack_w4_i8` in Metal 4 MPP kernels:
/// extracts two's-complement signed nibble `idx` (0..8, low first) without CPU XOR `0x8888_8888`.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires idx < 8,
    ensures
        -8 <= out <= 7,
        out as int == xor_affine_nibble_spec(word, idx),
))]
pub(crate) const fn direct_signed_nibble(word: u32, idx: u8) -> i8 {
    let half = idx >> 1;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(half < 4u8) by (bit_vector) requires idx < 8u8, half == idx >> 1u8;
    }
    let shift = half * 8;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert((shift as u32) < 32u32 && (word >> (shift as u32) & 0xffu32) <= 0xffu32) by (bit_vector)
            requires idx < 8u8, shift == (idx >> 1u8) * 8u8;
    }
    let byte = ((word >> (shift as u32)) & 0xff) as u8;
    let shifted = if (idx & 1) == 0 {
        let low = byte << 4;
        #[cfg(verus_keep_ghost)]
        {
            #[verifier::truncate]
            let s = low as i8;
            s
        }
        #[cfg(not(verus_keep_ghost))]
        {
            low as i8
        }
    } else {
        #[cfg(verus_keep_ghost)]
        {
            #[verifier::truncate]
            let s = byte as i8;
            s
        }
        #[cfg(not(verus_keep_ghost))]
        {
            byte as i8
        }
    };
    let out = shifted >> 4;
    #[cfg(verus_keep_ghost)]
    proof! {
        signed_nibble_matches_xor_affine(word, idx);
    }
    out
}

/// Legacy unsigned affine decoding: XOR with `0x8888_8888`, extract 4-bit unsigned nibble, minus 8.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires idx < 8,
    ensures out as int == xor_affine_nibble_spec(word, idx),
))]
pub(crate) const fn xor_affine_nibble(word: u32, idx: u8) -> i8 {
    let shift = (idx * 4) as u32;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(shift < 32u32 && (((word ^ 0x8888_8888u32) >> shift) & 0x0fu32) <= 15u32) by (bit_vector)
            requires idx < 8u8, shift == (idx * 4u8) as u32;
    }
    let unsigned = ((word ^ 0x8888_8888u32) >> shift) & 0x0fu32;
    (unsigned as i8) - 8i8
}

#[cfg(verus_keep_ghost)]
verus! {
    // Each positive E4M3FN byte selects one row of the reconstruction
    // table. The packed codes are unsigned indices, not signed nibbles.
    proof fn codebook_entry(word: u32, idx: u8, scale: u8)
        requires
            idx < 8,
            scale < 127,
        ensures ({
            let half = (word >> (((idx >> 2u8) * 16u8) as u32)) as u16;
            let lane = ((idx & 3u8) * 4u8) as u16;
            let code = (half >> lane) & 15u16;
            let entry = ((scale as u32) << 4u32) + code as u32;
            &&& (entry as int) < 127 * 16
            &&& (entry as int) / 16 == scale as int
            &&& (entry as int) % 16 == ((word >> ((idx * 4u8) as u32)) & 15u32) as int
        }),
    {
        let half = (word >> (((idx >> 2u8) * 16u8) as u32)) as u16;
        let lane = ((idx & 3u8) * 4u8) as u16;
        let code = (half >> lane) & 15u16;
        let whole = (word >> ((idx * 4u8) as u32)) & 15u32;
        assert(code <= 15u16 && code as u32 == whole) by (bit_vector)
            requires
                idx < 8u8,
                half == (word >> (((idx >> 2u8) * 16u8) as u32)) as u16,
                lane == ((idx & 3u8) * 4u8) as u16,
                code == ((half >> lane) & 15u16),
                whole == ((word >> ((idx * 4u8) as u32)) & 15u32);
        assert(((scale as u32) << 4u32) == (scale as u32) * 16u32) by (bit_vector);
    }

    // The BF16 kernel reads each little-endian word as two groups of four lanes.
    proof fn halfword_nibble_matches_xor_affine(word: u32, idx: u8)
        requires idx < 8,
        ensures ({
            let half = (word >> (((idx >> 2u8) * 16u8) as u32)) as u16;
            let lane = ((idx & 3u8) * 4u8) as u16;
            let value = ((half ^ 0x8888u16) >> lane) & 0x0fu16;
            &&& lane <= 12u16
            &&& value <= 15u16
            &&& (value as int) - 8 == xor_affine_nibble_spec(word, idx)
        }),
    {
        let half = (word >> (((idx >> 2u8) * 16u8) as u32)) as u16;
        let lane = ((idx & 3u8) * 4u8) as u16;
        let value = ((half ^ 0x8888u16) >> lane) & 0x0fu16;
        let whole = ((word ^ 0x8888_8888u32) >> ((idx * 4u8) as u32)) & 0x0fu32;
        assert(lane <= 12u16 && value <= 15u16 && value as u32 == whole) by (bit_vector)
            requires
                idx < 8u8,
                half == (word >> (((idx >> 2u8) * 16u8) as u32)) as u16,
                lane == ((idx & 3u8) * 4u8) as u16,
                value == (((half ^ 0x8888u16) >> lane) & 0x0fu16),
                whole == (((word ^ 0x8888_8888u32) >> ((idx * 4u8) as u32)) & 0x0fu32);
    }

    proof fn masked_byte_nibble(word: u32, idx: u8)
        requires idx < 8,
        ensures ({
            let half = (word >> (((idx >> 2u8) * 16u8) as u32)) as u16;
            let byte = (half >> ((((idx & 3u8) >> 1u8) * 8u8) as u16)) as u8;
            let top = if (idx & 1u8) == 0u8 { byte << 4u8 } else { byte };
            let code = (top & 0xf0u8) as i8;
            &&& -128 <= code as int <= 112
            &&& code as int == 16 * xor_affine_nibble_spec(word, idx)
        }),
    {
        signed_nibble_matches_xor_affine(word, idx);
        let half = (word >> (((idx >> 2u8) * 16u8) as u32)) as u16;
        let byte = (half >> ((((idx & 3u8) >> 1u8) * 8u8) as u16)) as u8;
        let top = if (idx & 1u8) == 0u8 { byte << 4u8 } else { byte };
        let code = (top & 0xf0u8) as i8;
        let whole = ((word >> (((idx >> 1u8) * 8u8) as u32)) & 0xffu32) as u8;
        assert(byte == whole) by (bit_vector)
            requires
                idx < 8u8,
                half == (word >> (((idx >> 2u8) * 16u8) as u32)) as u16,
                byte == (half >> ((((idx & 3u8) >> 1u8) * 8u8) as u16)) as u8,
                whole == ((word >> (((idx >> 1u8) * 8u8) as u32)) & 0xffu32) as u8;
        let direct = (top as i8) >> 4i8;
        assert((code as i16) == mul(direct as i16, 16i16)) by (bit_vector)
            requires code == (top & 0xf0u8) as i8, direct == (top as i8) >> 4i8;
    }

    /// Bit-vector proof across all 2^32 words and all 8 nibble positions:
    /// direct two's-complement shift-unpack in Metal registers is bit-identical to
    /// XORing by `0x8888_8888` on CPU and subtracting 8 in MLX affine dequantization.
    proof fn signed_nibble_matches_xor_affine(word: u32, idx: u8)
        requires idx < 8,
        ensures ({
            let byte = ((word >> (((idx >> 1u8) * 8u8) as u32)) & 0xffu32) as u8;
            let shifted = if (idx & 1u8) == 0u8 { (byte << 4u8) as i8 } else { byte as i8 };
            let direct = shifted >> 4i8;
            &&& -8i8 <= direct && direct <= 7i8
            &&& direct as int == xor_affine_nibble_spec(word, idx)
        }),
    {
        let byte = ((word >> (((idx >> 1u8) * 8u8) as u32)) & 0xffu32) as u8;
        let shifted = if (idx & 1u8) == 0u8 { (byte << 4u8) as i8 } else { byte as i8 };
        let direct = shifted >> 4i8;
        let unsigned = ((word ^ 0x8888_8888u32) >> ((idx * 4u8) as u32)) & 0x0fu32;
        assert(
            -8i8 <= direct && direct <= 7i8
            && unsigned <= 15u32
            && direct == sub(unsigned as i8, 8i8)
        ) by (bit_vector)
            requires
                idx < 8u8,
                byte == ((word >> (((idx >> 1u8) * 8u8) as u32)) & 0xffu32) as u8,
                shifted == (if (idx & 1u8) == 0u8 { (byte << 4u8) as i8 } else { byte as i8 }),
                direct == (shifted >> 4i8),
                unsigned == (((word ^ 0x8888_8888u32) >> ((idx * 4u8) as u32)) & 0x0fu32);
    }
}

#[cfg(all(test, not(verus_keep_ghost)))]
mod tests {
    use super::{direct_signed_nibble, xor_affine_nibble};

    #[test]
    fn direct_unpack_matches_xor_affine_for_all_nibbles() {
        for word in [
            0u32,
            0xffff_ffff,
            0x8888_8888,
            0x7654_3210,
            0xfedc_ba98,
            0x1829_3a4b,
        ] {
            for idx in 0..8 {
                let v = direct_signed_nibble(word, idx);
                assert!((-8..=7).contains(&v));
                assert_eq!(v, xor_affine_nibble(word, idx));
            }
        }
    }
}
