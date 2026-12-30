use std::ops::Range;

use anyhow::{Result, ensure};
use mlx_rs::{
    Array, Dtype,
    ops::{self, GatherQmmOptions, QuantizedMatmulOptions, indexing::IndexOp},
};

use super::kernels::{
    dequant_signed_int4, fast_convrot, fused_convrot_blk256_i8, mpp_w4a8_blk_dense,
};
use crate::{model::Architecture, shard::Shard};

pub struct Weights<'a> {
    pub shard: &'a Shard,
    pub prefix: String,
}

impl Weights<'_> {
    pub fn float(&self, key: &str) -> Result<Array> {
        let key = format!("{}{key}", self.prefix);
        let shape = self.shard.shape(&key)?;
        let values = self.shard.floats(&key, 0..shape[0])?;
        Ok(Array::from_slice(&values, &dims(shape)))
    }

    /// Raw signed INT4 matrix for dense non-MoE layers (GPU dequant -> pure BF16 Metal matmul).
    pub fn dense_matrix(&self, key: &str, range: Range<usize>) -> Result<DenseInt4> {
        let name = format!("{}{key}.weight", self.prefix);
        let shape = self.shard.shape(&name)?;
        let mut d = dims(shape);
        d[0] = range.len() as i32;
        let last = d.len() - 1;
        ensure!(
            d[last] % 32 == 0,
            "ConvRot rows require a multiple of 64 input channels"
        );
        let words = self.shard.words(&name, range.clone())?;
        let scales = self.shard.floats(&format!("{name}_scale"), range)?;
        let scale_shape = d[..last].to_vec();
        d[last] /= 4;
        let codes = Array::from_slice(&words, &d);
        let scales = Array::from_slice(&scales, &scale_shape);
        Ok(DenseInt4 { codes, scales })
    }

    #[allow(dead_code)]
    pub fn matrix(&self, key: &str, range: Range<usize>) -> Result<Int4> {
        self.read_matrix(key, range)?.upload()
    }

    pub(super) fn read_matrix(&self, key: &str, range: Range<usize>) -> Result<Packed> {
        let name = format!("{}{key}.weight", self.prefix);
        let shape = self.shard.shape(&name)?;
        let mut d = dims(shape);
        d[0] = range.len() as i32;
        let words = self.shard.words(&name, range.clone())?;
        let scales = self.shard.floats(&format!("{name}_scale"), range)?;
        Packed::new(words, scales, d)
    }

    pub(super) fn read_raw_into(
        &self,
        key: &str,
        range: Range<usize>,
        pad_rows: usize,
        words: &mut Vec<u32>,
        scales: &mut Vec<f32>,
    ) -> Result<RawShape> {
        let name = format!("{}{key}.weight", self.prefix);
        let shape = self.shard.shape(&name)?;
        let mut d = dims(shape);
        let actual = range.len();
        let rows = pad_rows.max(actual);
        d[0] = rows as i32;
        let last = d.len() - 1;
        ensure!(
            d[last] % 32 == 0,
            "ConvRot rows require a multiple of 64 input channels"
        );
        self.shard.read_words_into(&name, range.clone(), words)?;
        self.shard
            .read_floats_into(&format!("{name}_scale"), range, scales)?;
        if rows > actual {
            let w_per_row = words.len() / actual;
            let s_per_row = scales.len() / actual;
            words.resize(w_per_row * rows, 0);
            scales.resize(s_per_row * rows, 0.0);
        }
        let scale_shape = d[..last].to_vec();
        d[last] /= 4;
        Ok(RawShape {
            code_shape: d,
            scale_shape,
        })
    }

    pub fn raw_matrix(&self, key: &str, range: Range<usize>) -> Result<RawInt4> {
        let mut words = Vec::new();
        let mut scales = Vec::new();
        let len = range.len();
        let shape = self.read_raw_into(key, range, len, &mut words, &mut scales)?;
        Ok(RawInt4::upload_from(&words, &scales, &shape))
    }

    #[allow(unsafe_code)]
    pub(crate) fn read_raw_into_slot(&self, range: Range<usize>, ptrs: SlotPtrs) -> Result<()> {
        let up_w_name = format!("{}mlp.moe_mlp.W_gate_up.weight", self.prefix);
        let up_s_name = format!("{}mlp.moe_mlp.W_gate_up.weight_scale", self.prefix);
        let dn_w_name = format!("{}mlp.moe_mlp.W_down.weight", self.prefix);
        let dn_s_name = format!("{}mlp.moe_mlp.W_down.weight_scale", self.prefix);
        // SAFETY: Caller's channel-based slot ownership protocol guarantees exclusive mutable
        // access to this slot's shared MTLBuffers while checked out by a reader worker.
        let (up_w, up_s, dn_w, dn_s) = unsafe {
            (
                std::slice::from_raw_parts_mut(ptrs.up_w_ptr, ptrs.up_w_len),
                std::slice::from_raw_parts_mut(ptrs.up_s_ptr, ptrs.up_s_len),
                std::slice::from_raw_parts_mut(ptrs.dn_w_ptr, ptrs.dn_w_len),
                std::slice::from_raw_parts_mut(ptrs.dn_s_ptr, ptrs.dn_s_len),
            )
        };
        let _ = self
            .shard
            .read_words_exact_into_bytes(&up_w_name, range.clone(), up_w)?;
        let up_s_bytes =
            self.shard
                .read_floats_exact_into_bytes(&up_s_name, range.clone(), up_s)?;
        let _ = self
            .shard
            .read_words_exact_into_bytes(&dn_w_name, range.clone(), dn_w)?;
        let dn_s_bytes = self
            .shard
            .read_floats_exact_into_bytes(&dn_s_name, range, dn_s)?;
        ensure!(
            bytemuck::cast_slice::<u8, f32>(&up_s[..up_s_bytes])
                .iter()
                .all(|x| x.is_finite()),
            "non-finite value in {up_s_name}"
        );
        ensure!(
            bytemuck::cast_slice::<u8, f32>(&dn_s[..dn_s_bytes])
                .iter()
                .all(|x| x.is_finite()),
            "non-finite value in {dn_s_name}"
        );
        Ok(())
    }
}

pub(crate) const fn mpp_w4a8_eligible(arch: Architecture) -> bool {
    arch.expert_dim >= 512
        && arch.expert_dim.is_multiple_of(256)
        && arch.expert_hidden.is_multiple_of(256)
}

#[derive(Clone, Copy)]
pub(crate) struct SlotPtrs {
    up_w_ptr: *mut u8,
    up_w_len: usize,
    up_s_ptr: *mut u8,
    up_s_len: usize,
    dn_w_ptr: *mut u8,
    dn_w_len: usize,
    dn_s_ptr: *mut u8,
    dn_s_len: usize,
}

// SAFETY: Access to each slot's raw pointers is serialised by the verified SlotState
// protocol: only one worker holds a slot while writing, and the GPU only reads it while
// checked in after a Release->Acquire channel handoff.
#[allow(unsafe_code)]
unsafe impl Send for SlotPtrs {}
#[allow(unsafe_code)]
unsafe impl Sync for SlotPtrs {}

pub(crate) struct RawSlot {
    pub up: RawInt4,
    pub dn: RawInt4,
    ptrs: SlotPtrs,
}

/// Persistent ring pool of fixed-size Metal shared buffers for zero-copy NVMe -> GPU MoE streaming.
pub(crate) struct RawSlotPool {
    slots: Vec<RawSlot>,
    batch: usize,
}

impl RawSlotPool {
    pub(crate) fn new(arch: Architecture, batch: usize, n_slots: usize) -> Result<Self> {
        ensure!(
            mpp_w4a8_eligible(arch) && batch > 0 && n_slots > 0,
            "invalid RawSlotPool parameters"
        );
        let b = batch as i32;
        let h2 = (2 * arch.expert_hidden) as i32;
        let d = arch.expert_dim as i32;
        let d8 = d / 8;
        let h8 = (arch.expert_hidden / 8) as i32;

        let up_w_shape = [b, h2, d8];
        let up_s_shape = [b, h2];
        let dn_w_shape = [b, d, h8];
        let dn_s_shape = [b, d];

        let zero_up_w = vec![0u32; batch * 2 * arch.expert_hidden * (arch.expert_dim / 8)];
        let zero_up_s = vec![0f32; batch * 2 * arch.expert_hidden];
        let zero_dn_w = vec![0u32; batch * arch.expert_dim * (arch.expert_hidden / 8)];
        let zero_dn_s = vec![0f32; batch * arch.expert_dim];

        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            let up_codes = Array::from_slice(&zero_up_w, &up_w_shape);
            let up_scales = Array::from_slice(&zero_up_s, &up_s_shape);
            let dn_codes = Array::from_slice(&zero_dn_w, &dn_w_shape);
            let dn_scales = Array::from_slice(&zero_dn_s, &dn_s_shape);
            up_codes.eval()?;
            up_scales.eval()?;
            dn_codes.eval()?;
            dn_scales.eval()?;

            let uw = up_codes.try_as_slice::<u32>()?;
            let us = up_scales.try_as_slice::<f32>()?;
            let dw = dn_codes.try_as_slice::<u32>()?;
            let ds = dn_scales.try_as_slice::<f32>()?;
            let ptrs = SlotPtrs {
                up_w_ptr: uw.as_ptr().cast_mut().cast::<u8>(),
                up_w_len: std::mem::size_of_val(uw),
                up_s_ptr: us.as_ptr().cast_mut().cast::<u8>(),
                up_s_len: std::mem::size_of_val(us),
                dn_w_ptr: dw.as_ptr().cast_mut().cast::<u8>(),
                dn_w_len: std::mem::size_of_val(dw),
                dn_s_ptr: ds.as_ptr().cast_mut().cast::<u8>(),
                dn_s_len: std::mem::size_of_val(ds),
            };
            slots.push(RawSlot {
                up: RawInt4 {
                    codes: up_codes,
                    scales: up_scales,
                },
                dn: RawInt4 {
                    codes: dn_codes,
                    scales: dn_scales,
                },
                ptrs,
            });
        }
        Ok(Self { slots, batch })
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn batch(&self) -> usize {
        self.batch
    }

    pub(crate) fn get(&self, idx: usize) -> &RawSlot {
        &self.slots[idx]
    }

    pub(crate) fn ptrs(&self, idx: usize) -> SlotPtrs {
        self.slots[idx].ptrs
    }
}

pub(super) struct RawShape {
    code_shape: Vec<i32>,
    scale_shape: Vec<i32>,
}

/// Raw signed INT4 expert bank stored without CPU XOR or BF16 scale/bias expansion.
/// Consumed directly by Metal 4 MPP W4A8 kernels (`nibble.rs` proves bit-equivalence).
#[derive(Clone)]
pub struct RawInt4 {
    pub codes: Array,
    pub scales: Array,
}

impl RawInt4 {
    pub(super) fn upload_from(words: &[u32], scales: &[f32], shape: &RawShape) -> Self {
        Self {
            codes: Array::from_slice(words, &shape.code_shape),
            scales: Array::from_slice(scales, &shape.scale_shape),
        }
    }

    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        let r = range.start as i32..range.end as i32;
        Ok(Self {
            codes: self.codes.index(r.clone()),
            scales: self.scales.index(r),
        })
    }
}

fn dims(shape: &[usize]) -> Vec<i32> {
    shape.iter().map(|&d| d as i32).collect()
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

#[allow(dead_code)]
pub struct Rotation;

#[allow(dead_code)]
impl Rotation {
    pub fn new() -> Result<Self> {
        Ok(Self)
    }

    pub fn apply(&self, x: &Array) -> Result<Array> {
        fast_convrot(x)
    }
}

#[allow(dead_code)]
pub fn swiglu_rotate(pair: &Array) -> Result<Array> {
    super::kernels::fused_swiglu_convrot(pair)
}

/// Compact signed INT4 stored in RAM; executes via Metal 4 MPP W4A8 or BF16 matmul fallback.
#[derive(Clone)]
pub struct DenseInt4 {
    codes: Array,
    scales: Array,
}

impl DenseInt4 {
    pub fn can_w4a8(&self, rows: i32) -> bool {
        let s = self.codes.shape();
        rows >= 128 && s.len() == 2 && s[0] % 128 == 0 && (s[1] * 8) % 256 == 0
    }

    pub fn forward_i8(&self, a_i8: &Array, a_scale: &Array) -> Result<Array> {
        mpp_w4a8_blk_dense(a_i8, a_scale, &self.codes, &self.scales)
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let w = dequant_signed_int4(&self.codes, &self.scales)?;
        Ok(x.matmul(w.transpose()?)?)
    }

    pub fn forward_unrotated(&self, x: &Array) -> Result<Array> {
        if self.can_w4a8(x.shape()[0]) {
            let (a_i8, a_scale) = fused_convrot_blk256_i8(x)?;
            self.forward_i8(&a_i8, &a_scale)
        } else {
            self.forward(&fast_convrot(x)?)
        }
    }
}

/// Unsigned affine INT4 for MLX `gather_qmm` (`group_size=128` when K % 128 == 0).
#[derive(Clone)]
pub struct Int4 {
    codes: Array,
    scale: Array,
    bias: Array,
    group_size: i32,
}

pub(super) struct Packed {
    words: Vec<u32>,
    scales_bf16: Vec<u16>,
    biases_bf16: Vec<u16>,
    code_shape: Vec<i32>,
    scale_shape: Vec<i32>,
    group_size: i32,
}

impl Packed {
    fn new(mut words: Vec<u32>, scales: Vec<f32>, mut shape: Vec<i32>) -> Result<Self> {
        let last = shape.len() - 1;
        ensure!(
            shape[last] % 32 == 0,
            "ConvRot rows require a multiple of 64 input channels"
        );
        // ConvRot stores two's-complement nibbles, low first. MLX uses unsigned affine codes.
        for word in &mut words {
            *word ^= 0x8888_8888;
        }
        let group_size = if shape[last] % 64 == 0 { 128 } else { 64 };
        shape[last] /= 4;
        let code_shape = shape.clone();
        let groups = shape[last] / (group_size / 8);
        shape[last] = groups;
        let scale_shape = shape;

        let g = groups as usize;
        let total = scales.len() * g;
        let mut scales_bf16 = Vec::with_capacity(total);
        let mut biases_bf16 = Vec::with_capacity(total);
        for &s in &scales {
            let sb = f32_to_bf16_bits(s);
            let bb = f32_to_bf16_bits(f32::from_bits(u32::from(sb) << 16) * -8.0);
            for _ in 0..g {
                scales_bf16.push(sb);
                biases_bf16.push(bb);
            }
        }
        Ok(Self {
            words,
            scales_bf16,
            biases_bf16,
            code_shape,
            scale_shape,
            group_size,
        })
    }

    pub(super) fn upload(self) -> Result<Int4> {
        let codes = Array::from_slice(&self.words, &self.code_shape);
        let scale =
            Array::from_slice(&self.scales_bf16, &self.scale_shape).view_dtype(Dtype::Bfloat16)?;
        let bias =
            Array::from_slice(&self.biases_bf16, &self.scale_shape).view_dtype(Dtype::Bfloat16)?;
        Ok(Int4 {
            codes,
            scale,
            bias,
            group_size: self.group_size,
        })
    }
}

impl Int4 {
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        let r = range.start as i32..range.end as i32;
        Ok(Self {
            codes: self.codes.index(r.clone()),
            scale: self.scale.index(r.clone()),
            bias: self.bias.index(r),
            group_size: self.group_size,
        })
    }

    pub fn forward(&self, x: &Array, indices: Option<&Array>) -> Result<Array> {
        let out = match indices {
            None => ops::quantized_matmul(
                x,
                &self.codes,
                &self.scale,
                &self.bias,
                QuantizedMatmulOptions {
                    transpose: true,
                    group_size: Some(self.group_size),
                    bits: Some(4),
                    ..Default::default()
                },
            )?,
            Some(ids) => ops::gather_qmm(
                x,
                &self.codes,
                &self.scale,
                &self.bias,
                GatherQmmOptions {
                    rhs_indices: Some(ids),
                    sorted_indices: true,
                    transpose: true,
                    group_size: Some(self.group_size),
                    bits: Some(4),
                    ..Default::default()
                },
            )?,
        };
        Ok(out.as_dtype(Dtype::Bfloat16)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::kernels::fused_swiglu_convrot;

    #[test]
    #[ignore = "uses the local Metal device"]
    fn signed_nibbles_and_kronecker_convrot_match_scalar_values() -> Result<()> {
        let rot = Rotation::new()?;
        let mut x = vec![0f32; 256];
        x[0] = 16.;
        let x = Array::from_slice(&x, &[1, 256]).as_dtype(Dtype::Bfloat16)?;
        let rotated = rot.apply(&x)?;
        assert_eq!(
            &rotated.as_type::<f32>()?.try_as_slice::<f32>()?[..5],
            &[1., 1., 1., -1., 1.]
        );
        assert_eq!(
            rot.apply(&rotated)?
                .as_type::<f32>()?
                .try_as_slice::<f32>()?,
            x.as_type::<f32>()?.try_as_slice::<f32>()?
        );
        let w =
            Packed::new(vec![0x7878_7878; 256 * 32], vec![0.25; 256], vec![256, 128])?.upload()?;
        let y = w.forward(&x, None)?.as_type::<f32>()?;
        assert!(y.try_as_slice::<f32>()?.iter().all(|v| *v == -32.));
        let mut other = vec![0f32; 256];
        other[1] = 16.;
        let other = Array::from_slice(&other, &[1, 256]).as_dtype(Dtype::Bfloat16)?;
        assert_eq!(
            w.forward(&other, None)?
                .as_type::<f32>()?
                .try_as_slice::<f32>()?[0],
            28.
        );
        // Verify fused_swiglu_convrot matches separate activation + ConvRot
        let pair_data: Vec<f32> = (0..4 * 512)
            .map(|i| ((i * 37 % 101) - 50) as f32 / 16.)
            .collect();
        let pair = Array::from_slice(&pair_data, &[4, 512]).as_dtype(Dtype::Bfloat16)?;
        let fused = fused_swiglu_convrot(&pair)?.as_type::<f32>()?;
        assert_eq!(fused.shape(), &[4, 256]);
        Ok(())
    }
}
