use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc::sync_channel,
    },
};

use anyhow::Result;
use mlx_rs::{
    Array, Dtype, fast,
    ops::{self, indexing::IndexOp},
};

use super::{
    cache::LayerCache,
    int4::{Precision, RawSlotPool, Rotation, Weights, swiglu},
    io_plan::plan_readers,
    kernels::{
        branch_rms, fast_convrot, fused_attn_gate_transpose, fused_convrot_blk256_i8,
        fused_merge_streams, fused_qkv_norm_rope, fused_qkv_norm_rope_i8, fused_sinkhorn,
        fused_swiglu_convrot, fused_swiglu_convrot_blk256_i8, fused_update_streams,
        fused_v_head_f16, mpp_attn_i8qk_gqa8_gated, residual,
    },
    moe::PrefetchStream,
    row_blocks,
};
use crate::{clip::Plan, model::Architecture};

thread_local! {
    static MIX: super::Kernel = super::pointwise(weighted_sum);
}

fn reference_sinkhorn(h: &Array) -> Result<(Array, Array, Array)> {
    let pre = ops::sigmoid(h.index((.., ..4)))?.as_dtype(Dtype::Bfloat16)?;
    let post = ops::sigmoid(h.index((.., 4..8)))?
        .multiply(Array::from_f32(2.))?
        .as_dtype(Dtype::Bfloat16)?;
    let eps = Array::from_f32(1e-12);
    let mut matrix =
        ops::softmax_axis(h.index((.., 8..)).reshape(&[-1, 4, 4])?, -1, true)?.add(&eps)?;
    for _ in 0..20 {
        for axis in [-2, -1] {
            matrix = matrix.divide(matrix.sum_axis(axis, true)?.add(&eps)?)?;
        }
    }
    Ok((pre, post, matrix.as_dtype(Dtype::Bfloat16)?))
}

fn weighted_sum(factors: &[Array]) -> Result<Array, mlx_rs::error::Exception> {
    let product = |i: usize| {
        factors[2 * i]
            .as_type::<f32>()?
            .multiply(factors[2 * i + 1].as_type::<f32>()?)
    };
    let mut sum = product(0)?;
    for i in 1..factors.len() / 2 {
        sum = sum.add(product(i)?)?;
    }
    sum.as_dtype(Dtype::Bfloat16)
}

pub(super) fn mix_rows(x: &Array, pre: &Array) -> Result<Array> {
    let n = pre.shape()[1];
    let mut factors = Vec::with_capacity(2 * n as usize);
    for i in 0..n {
        factors.push(x.index((.., i, ..)));
        factors.push(pre.index((.., i..i + 1)));
    }
    Ok(MIX.with_borrow_mut(|f| f(&factors))?)
}

fn update_streams(x: &Array, matrix: &Array, branch: &Array, post: &Array) -> Result<Array> {
    // Each output stream receives the same four input streams, then the gated branch.
    // Keep the singleton axes so the fused kernel can broadcast without a full FP32 copy.
    let mut factors = Vec::with_capacity(10);
    for i in 0..4 {
        factors.push(x.index((.., i..i + 1, ..)));
        factors.push(matrix.index((.., .., i..i + 1)));
    }
    factors.push(branch.expand_dims(1)?);
    factors.push(post.expand_dims(-1)?);
    Ok(MIX.with_borrow_mut(|f| f(&factors))?)
}

pub struct Sequence {
    precision: Precision,
    original: bool,
    fuse_residuals: bool,
    pub sizes: [i32; 3],
    sine: Array,
    cosine: Array,
}

impl Sequence {
    pub fn new(plan: &Plan, text: i32, arch: Architecture, signed: bool) -> Result<Self> {
        let n = arch.hidden / arch.query_heads / 8;
        let bands: Vec<_> = (0..n)
            .map(|i| 10000f32.powf(-(i as f32) / n as f32))
            .collect();
        let positions = plan.positions(text as usize);
        let values = Array::from_slice(
            bytemuck::cast_slice::<[f32; 4], f32>(&positions),
            &[positions.len() as i32, 4, 1],
        );
        let angles = values
            .multiply(Array::from_slice(&bands, &[n as i32]))?
            .reshape(&[-1, 1, 4 * n as i32])?;
        let sine = angles.sin()?;
        let cosine = angles.cos()?;
        sine.eval()?;
        cosine.eval()?;
        Ok(Self {
            original: plan.mlx_experts,
            fuse_residuals: signed && !plan.mlx_experts && !plan.w4a8 && arch.hidden == 6144,
            precision: if plan.w4a8 {
                Precision::W4A8
            } else {
                Precision::Reference(Rotation::new()?)
            },
            sizes: [plan.video_tokens as i32, plan.audio_tokens as i32, text],
            sine,
            cosine,
        })
    }

    fn rope_fallback(&self, x: &Array) -> Result<Array> {
        let h = self.sine.shape()[2];
        row_blocks(x.shape()[0], |range| {
            let rows = x.index(range.clone());
            let sine = self.sine.index(range.clone());
            let cosine = self.cosine.index(range);
            let a = rows.index((.., .., ..h));
            let b = rows.index((.., .., h..2 * h));
            let first = a.multiply(&cosine)?.subtract(b.multiply(&sine)?)?;
            let second = b.multiply(&cosine)?.add(a.multiply(&sine)?)?;
            let mut parts = vec![first, second];
            if 2 * h < x.shape()[2] {
                parts.push(rows.index((.., .., 2 * h..)));
            }
            Ok(ops::concatenate(&parts, -1)?.as_dtype(Dtype::Bfloat16)?)
        })
    }

    fn grouped(
        &self,
        x: &Array,
        groups: usize,
        mut op: impl FnMut(Array, usize) -> Result<Array>,
    ) -> Result<Array> {
        if groups == 1 {
            return op(x.clone(), 0);
        }
        let mut start = 0;
        let mut parts = Vec::new();
        for (i, &rows) in self.sizes.iter().enumerate() {
            let part = op(x.index(start..start + rows), i)?;
            parts.push(part);
            start += rows;
        }
        Ok(ops::concatenate(&parts, 0)?)
    }
}

pub(super) struct Streams {
    values: Array,
    gain: Option<Array>,
}

impl Streams {
    pub(super) fn new(values: Array) -> Self {
        Self { values, gain: None }
    }

    pub(super) fn values(&self) -> &Array {
        &self.values
    }
}

pub struct Layer<'a> {
    pub weights: Weights<'a>,
    pub seq: &'a Sequence,
    pub arch: Architecture,
    pub routed: bool,
    pub batch: usize,
    pub cache: &'a mut LayerCache,
}

impl Layer<'_> {
    fn groups(&self) -> usize {
        if self.routed { 1 } else { 3 }
    }

    fn normalise(&mut self, key: &str, x: &Array, dtype: Dtype) -> Result<Array> {
        let d = *x.shape().last().unwrap();
        let wide = !self.seq.precision.is_w4a8();
        let weights = if wide {
            self.cache.float(&self.weights, key)?
        } else {
            self.cache.bf16(&self.weights, key)?
        }
        .reshape(&[-1, d])?;
        self.seq.grouped(x, weights.shape()[0] as usize, |part, i| {
            let weight = weights.index(i as i32);
            if wide
                && !self.seq.original
                && d == 6144
                && part.ndim() == 2
                && part.shape()[0] > 0
                && dtype == Dtype::Bfloat16
                && part.dtype() == Dtype::Bfloat16
            {
                return branch_rms(&part, &weight);
            }
            let input = if wide { part.as_type::<f32>()? } else { part };
            Ok(fast::rms_norm(&input, Some(&weight), 1e-6)?.as_dtype(dtype)?)
        })
    }

    fn gate_projection(
        &mut self,
        key: &str,
        x: &Array,
        norm: bool,
        gain: Option<&Array>,
    ) -> Result<Array> {
        let wide = !self.seq.precision.is_w4a8();
        let w = if wide {
            self.cache.float(&self.weights, key)?
        } else {
            self.cache.bf16(&self.weights, key)?
        };
        let w = w.reshape(&[self.groups() as i32, -1, w.shape()[1]])?;
        self.seq.grouped(x, self.groups(), |part, i| {
            let matrix = w.index(i as i32).transpose()?;
            if wide {
                if !self.seq.original
                    && part.dtype() == Dtype::Bfloat16
                    && part.shape()[0] > 0
                    && matrix.shape() == (if norm { [24576, 24] } else { [6144, 64] })
                {
                    let scale = gain.map(|g| {
                        let start: i32 = self.seq.sizes[..i].iter().sum();
                        g.index(start..start + part.shape()[0])
                    });
                    return super::kernels::projections::gate(&part, &matrix, norm, scale.as_ref());
                }
                return row_blocks(part.shape()[0], |range| {
                    let rows = part.index(range);
                    let rows = rows.as_type::<f32>()?;
                    let input = if norm {
                        fast::rms_norm(rows, None, 1e-6)?
                    } else {
                        rows
                    };
                    Ok(input.matmul(&matrix)?)
                });
            }
            let inp = if norm {
                fast::rms_norm(&part, None, 1e-6)?
            } else {
                part
            };
            Ok(inp.matmul(&matrix)?.as_type::<f32>()?)
        })
    }

    fn linear(&mut self, key: &str, x: &Array, groups: usize, out: usize) -> Result<Array> {
        if let Precision::Reference(rot) = &self.seq.precision {
            return self.seq.grouped(x, groups, |part, i| {
                let matrix = self
                    .cache
                    .matrix(&self.weights, key, i * out..(i + 1) * out)?;
                let value = matrix.forward(&rot.apply(&part)?, None)?;
                if self.seq.original {
                    value.eval()?;
                }
                Ok(value)
            });
        }
        let mut mats = Vec::with_capacity(groups);
        for i in 0..groups {
            mats.push(
                self.cache
                    .dense_matrix(&self.weights, key, i * out..(i + 1) * out)?,
            );
        }
        self.seq
            .grouped(x, groups, |part, i| mats[i].forward_unrotated(&part))
    }

    fn project(&mut self, key: &str, x: &Array) -> Result<Array> {
        let rows = self
            .weights
            .shard
            .shape(&format!("{}{key}.weight", self.weights.prefix))?[0];
        self.linear(key, x, 1, rows)
    }

    fn uses_gqa(&self, rows: i32) -> bool {
        let a = self.arch;
        !self.seq.original
            && !self.seq.precision.is_w4a8()
            && (9..=super::kernels::MAX_ATTENTION_ROWS).contains(&rows)
            && a.head_dim == 128
            && a.query_heads == 64
            && a.kv_heads == 8
    }

    fn packed_qkv(&mut self, x: &Array) -> Result<Option<super::kernels::PackedQkv>> {
        let Precision::Reference(rot) = &self.seq.precision else {
            return Ok(None);
        };
        let key = "attention.linear_qkv";
        let [v, a, t] = self.seq.sizes;
        if !self.uses_gqa(x.shape()[0])
            || (!self.routed && !super::tiles::modal_qkv_rows(v, a, t))
            || self.seq.sine.shape().last() != Some(&48)
            || self.arch.hidden != 6144
            || !super::tiles::qkv_matrix_rows(x.shape()[0])
            || self.weights.has_codebook(key)
        {
            return Ok(None);
        }
        let matrix = self
            .cache
            .dense_matrix(&self.weights, key, 0..self.groups() * 10240)?;
        let qw = self.cache.float(&self.weights, "attention.q_norm.weight")?;
        let kw = self.cache.float(&self.weights, "attention.k_norm.weight")?;
        let rotated = rot.apply(x)?;
        Ok(Some(super::kernels::project_qkv(
            &rotated,
            &matrix,
            &qw,
            &kw,
            &self.seq.sine,
            &self.seq.cosine,
            (!self.routed).then_some(self.seq.sizes),
        )?))
    }

    fn attention(&mut self, x: Array) -> Result<Array> {
        let gate =
            ops::sigmoid(self.gate_projection("attention.linear_g.weight", &x, false, None)?)?;
        let out = if let Some(qkv) = self.packed_qkv(&x)? {
            qkv.attend(&self.cache.bf16(&self.weights, "attention.sinks")?, &gate)?
        } else {
            self.attention_from_heads(&x, &gate)?
        };
        let key = "attention.linear_proj";
        if let Precision::Reference(rot) = &self.seq.precision
            && self.uses_gqa(out.shape()[0])
            && (self.routed
                || self
                    .seq
                    .sizes
                    .into_iter()
                    .all(super::tiles::attention_output_rows))
            && self.arch.hidden == 6144
            && super::tiles::attention_output_rows(out.shape()[0])
            && !self.weights.has_codebook(key)
        {
            return self.seq.grouped(&out, self.groups(), |part, i| {
                let matrix =
                    self.cache
                        .dense_matrix(&self.weights, key, i * 6144..(i + 1) * 6144)?;
                super::kernels::mlp::attention_output(&rot.apply(&part)?, &matrix)
            });
        }
        self.linear(key, &out, self.groups(), self.arch.hidden)
    }

    fn attention_from_heads(&mut self, x: &Array, gate: &Array) -> Result<Array> {
        let a = self.arch;
        let d = a.head_dim as i32;
        let q = (a.query_heads * a.head_dim) as i32;
        let kv = (a.kv_heads * a.head_dim) as i32;
        let values = self.linear(
            "attention.linear_qkv",
            x,
            self.groups(),
            (q + 2 * kv) as usize,
        )?;
        let t_len = values.shape()[0];
        let out = if self.seq.precision.is_w4a8()
            && d == 128
            && a.query_heads == a.kv_heads * 8
            && self.seq.sine.shape()[2] == 48
            && t_len >= 64
        {
            let (s0, s1) = if self.groups() == 1 {
                (t_len, t_len)
            } else {
                (self.seq.sizes[0], self.seq.sizes[0] + self.seq.sizes[1])
            };
            let qw = self
                .cache
                .float(&self.weights, "attention.q_norm.weight")?
                .reshape(&[-1, d])?;
            let kw = self
                .cache
                .float(&self.weights, "attention.k_norm.weight")?
                .reshape(&[-1, d])?;
            let (q8, qs) = fused_qkv_norm_rope_i8(
                &values,
                &qw,
                &self.seq.sine,
                &self.seq.cosine,
                0,
                a.query_heads as i32,
                s0,
                s1,
            )?;
            let (k8, ks) = fused_qkv_norm_rope_i8(
                &values,
                &kw,
                &self.seq.sine,
                &self.seq.cosine,
                q,
                a.kv_heads as i32,
                s0,
                s1,
            )?;
            let v_f16 = fused_v_head_f16(&values, q + kv, a.kv_heads as i32)?;
            let sinks = self.cache.float(&self.weights, "attention.sinks")?;
            mpp_attn_i8qk_gqa8_gated(&q8, &k8, &v_f16, &qs, &ks, &sinks, gate)?
        } else {
            let (query, key, val) =
                if !self.seq.original && d == 128 && self.seq.sine.shape()[2] == 48 {
                    let (s0, s1) = if self.groups() == 1 {
                        (t_len, t_len)
                    } else {
                        (self.seq.sizes[0], self.seq.sizes[0] + self.seq.sizes[1])
                    };
                    let qw = self
                        .cache
                        .float(&self.weights, "attention.q_norm.weight")?
                        .reshape(&[-1, d])?;
                    let kw = self
                        .cache
                        .float(&self.weights, "attention.k_norm.weight")?
                        .reshape(&[-1, d])?;
                    let query = fused_qkv_norm_rope(
                        &values,
                        &qw,
                        &self.seq.sine,
                        &self.seq.cosine,
                        0,
                        a.query_heads as i32,
                        s0,
                        s1,
                    )?;
                    let key = fused_qkv_norm_rope(
                        &values,
                        &kw,
                        &self.seq.sine,
                        &self.seq.cosine,
                        q,
                        a.kv_heads as i32,
                        s0,
                        s1,
                    )?;
                    let val = values
                        .index((.., q + kv..))
                        .reshape(&[-1, a.kv_heads as i32, d])?
                        .transpose_axes(&[1, 0, 2])?
                        .expand_dims(0)?;
                    (query, key, val)
                } else {
                    let geometry = |data: Array, heads: usize| data.reshape(&[-1, heads as i32, d]);
                    let layout = |t: Array| t.transpose_axes(&[1, 0, 2])?.expand_dims(0);
                    let qv = geometry(values.index((.., ..q)), a.query_heads)?;
                    let kv_k = geometry(values.index((.., q..q + kv)), a.kv_heads)?;
                    let kv_v = geometry(values.index((.., q + kv..)), a.kv_heads)?;
                    let query = self.seq.rope_fallback(&self.normalise(
                        "attention.q_norm.weight",
                        &qv,
                        Dtype::Float32,
                    )?)?;
                    let key = self.seq.rope_fallback(&self.normalise(
                        "attention.k_norm.weight",
                        &kv_k,
                        Dtype::Float32,
                    )?)?;
                    (layout(query)?, layout(key)?, layout(kv_v)?)
                };
            let sinks = self.cache.bf16(&self.weights, "attention.sinks")?;
            if self.uses_gqa(t_len) {
                super::kernels::full_gqa(&query, &key, &val, &sinks, gate)?
            } else {
                let mixed = fast::scaled_dot_product_attention(
                    query,
                    key,
                    val,
                    (d as f32).sqrt().recip(),
                    None,
                    &sinks,
                )?;
                if !self.seq.original && d == 128 {
                    fused_attn_gate_transpose(&mixed, gate)?
                } else {
                    mixed
                        .index(0)
                        .transpose_axes(&[1, 0, 2])?
                        .as_type::<f32>()?
                        .multiply(gate.expand_dims(-1)?)?
                        .reshape(&[-1, q])?
                        .as_dtype(Dtype::Bfloat16)?
                }
            }
        };
        Ok(out)
    }

    fn outer_ff(&mut self, rot: &Rotation, x: &Array) -> Result<Array> {
        use super::kernels::mlp::outer_product;

        let up = "mlp.gate_up_proj";
        let down = "mlp.down_proj";
        if self.seq.original
            || self.arch.hidden != 6144
            || self.arch.dense != 16384
            || !self
                .seq
                .sizes
                .into_iter()
                .all(super::tiles::outer_matrix_rows)
            || self.weights.has_codebook(up)
            || self.weights.has_codebook(down)
        {
            return self.reference_ff(rot, "", x, 3, self.arch.dense);
        }
        self.seq.grouped(x, 3, |part, i| {
            let gate = self
                .cache
                .dense_matrix(&self.weights, up, i * 32768..(i + 1) * 32768)?;
            let output = self
                .cache
                .dense_matrix(&self.weights, down, i * 6144..(i + 1) * 6144)?;
            let project = |input: &Array| -> Result<Array> {
                let h = outer_product(&rot.apply(input)?, &gate, true)?;
                outer_product(&rot.apply(&h)?, &output, false)
            };
            let rows = part.shape()[0];
            if rows <= 16 * super::BLOCK_ROWS {
                project(&part)
            } else {
                super::schedule_blocks(rows, true, |range| project(&part.index(range)))
            }
        })
    }

    fn reference_ff(
        &mut self,
        rot: &Rotation,
        prefix: &str,
        x: &Array,
        groups: usize,
        inner: usize,
    ) -> Result<Array> {
        let width = self.arch.hidden;
        self.seq.grouped(x, groups, |part, i| {
            let up = self.cache.matrix(
                &self.weights,
                &format!("mlp.{prefix}gate_up_proj"),
                2 * i * inner..2 * (i + 1) * inner,
            )?;
            let down = self.cache.matrix(
                &self.weights,
                &format!("mlp.{prefix}down_proj"),
                i * width..(i + 1) * width,
            )?;
            super::schedule_blocks(part.shape()[0], !self.seq.original, |range| {
                let rows = part.index(range);
                let pair = up.forward(&rot.apply(&rows)?, None)?;
                down.forward(&rot.apply(&swiglu(&pair)?)?, None)
            })
        })
    }

    fn feed_forward_rot(
        &mut self,
        prefix: &str,
        x_rot: &Array,
        groups: usize,
        inner: usize,
    ) -> Result<Array> {
        let width = self.arch.hidden;
        let up_key = format!("mlp.{prefix}gate_up_proj");
        let down_key = format!("mlp.{prefix}down_proj");
        let mut ups = Vec::with_capacity(groups);
        let mut downs = Vec::with_capacity(groups);
        for i in 0..groups {
            ups.push(self.cache.dense_matrix(
                &self.weights,
                &up_key,
                2 * i * inner..2 * (i + 1) * inner,
            )?);
            downs.push(self.cache.dense_matrix(
                &self.weights,
                &down_key,
                i * width..(i + 1) * width,
            )?);
        }
        self.seq.grouped(x_rot, groups, |part, i| {
            let pair = ups[i].forward(&part)?;
            let hidden = fused_swiglu_convrot(&pair)?;
            downs[i].forward(&hidden)
        })
    }

    fn feed_forward_i8(
        &mut self,
        prefix: &str,
        x_i8: &Array,
        x_sc: &Array,
        x_raw: &Array,
        groups: usize,
        inner: usize,
    ) -> Result<Array> {
        let width = self.arch.hidden;
        let up_key = format!("mlp.{prefix}gate_up_proj");
        let down_key = format!("mlp.{prefix}down_proj");
        let mut ups = Vec::with_capacity(groups);
        let mut downs = Vec::with_capacity(groups);
        for i in 0..groups {
            ups.push(self.cache.dense_matrix(
                &self.weights,
                &up_key,
                2 * i * inner..2 * (i + 1) * inner,
            )?);
            downs.push(self.cache.dense_matrix(
                &self.weights,
                &down_key,
                i * width..(i + 1) * width,
            )?);
        }
        if groups == 1 {
            let rows = x_i8.shape()[0];
            let pair = if ups[0].can_w4a8(rows) {
                ups[0].forward_i8(x_i8, x_sc)?
            } else {
                ups[0].forward(&fast_convrot(x_raw)?)?
            };
            if downs[0].can_w4a8(rows) {
                let (h_i8, h_sc) = fused_swiglu_convrot_blk256_i8(&pair)?;
                return downs[0].forward_i8(&h_i8, &h_sc);
            }
            let hidden = fused_swiglu_convrot(&pair)?;
            return downs[0].forward(&hidden);
        }
        let mut start = 0;
        let mut parts = Vec::with_capacity(groups);
        for (i, &rows) in self.seq.sizes.iter().enumerate() {
            let pair = if ups[i].can_w4a8(rows) {
                ups[i].forward_i8(
                    &x_i8.index(start..start + rows),
                    &x_sc.index(start..start + rows),
                )?
            } else {
                ups[i].forward(&fast_convrot(&x_raw.index(start..start + rows))?)?
            };
            let out = if downs[i].can_w4a8(rows) {
                let (h_i8, h_sc) = fused_swiglu_convrot_blk256_i8(&pair)?;
                downs[i].forward_i8(&h_i8, &h_sc)?
            } else {
                let hidden = fused_swiglu_convrot(&pair)?;
                downs[i].forward(&hidden)?
            };
            parts.push(out);
            start += rows;
        }
        Ok(ops::concatenate(&parts, 0)?)
    }

    fn expert_bank(&mut self) -> super::moe::Experts<'_> {
        super::moe::Experts {
            arch: self.arch,
            batch: self.batch,
            weights: &self.weights,
            cache: self.cache,
            precision: &self.seq.precision,
        }
    }

    fn experts(&mut self, split: &Array, prefetch: Option<PrefetchStream<'_>>) -> Result<Array> {
        self.expert_bank().run_with_prefetch(split, prefetch)
    }

    fn mlp_batch(&self, stream: Option<&PrefetchStream<'_>>) -> Option<super::kernels::mlp::Batch> {
        let arch = self.arch;
        if self.seq.original
            || arch.hidden != 6144
            || arch.heads != 16
            || arch.expert_dim != 512
            || arch.expert_hidden != 2048
            || !stream.is_some_and(|s| !s.pool.is_codebook())
            || [
                "mlp.split_linear",
                "mlp.shared_gate_up_proj",
                "mlp.modality_gate_up_proj",
                "mlp.merge_linear",
                "mlp.shared_down_proj",
                "mlp.modality_down_proj",
            ]
            .iter()
            .any(|key| self.weights.has_codebook(key))
        {
            return None;
        }
        super::kernels::mlp::Batch::new(self.seq.sizes)
    }

    fn signed_mlp(
        &mut self,
        x: &Array,
        rot: &Rotation,
        batch: super::kernels::mlp::Batch,
        prefetch: Option<PrefetchStream<'_>>,
    ) -> Result<Array> {
        let [heads, shared, modality] = {
            let split = self
                .cache
                .dense_matrix(&self.weights, "mlp.split_linear", 0..8192)?;
            let common =
                self.cache
                    .dense_matrix(&self.weights, "mlp.shared_gate_up_proj", 0..4096)?;
            let specific =
                self.cache
                    .dense_matrix(&self.weights, "mlp.modality_gate_up_proj", 0..12288)?;
            batch.split(&rot.apply(x)?, [&split, &common, &specific])?
        };
        let mixed = self.expert_bank().run_heads(&heads, prefetch)?;
        drop(heads);
        let merge = self
            .cache
            .dense_matrix(&self.weights, "mlp.merge_linear", 0..6144)?;
        let common = self
            .cache
            .dense_matrix(&self.weights, "mlp.shared_down_proj", 0..6144)?;
        let specific =
            self.cache
                .dense_matrix(&self.weights, "mlp.modality_down_proj", 0..18432)?;
        batch.merge(
            [
                &batch.rotate(&mixed)?,
                &rot.apply(&shared)?,
                &rot.apply(&modality)?,
            ],
            [&merge, &common, &specific],
        )
    }

    fn mlp(&mut self, x: Array, prefetch: Option<PrefetchStream<'_>>) -> Result<Array> {
        if let Precision::Reference(rot) = &self.seq.precision {
            if !self.routed {
                return self.outer_ff(rot, &x);
            }
            if let Some(batch) = self.mlp_batch(prefetch.as_ref()) {
                return self.signed_mlp(&x, rot, batch, prefetch);
            }
            let split = self.project("mlp.split_linear", &x)?;
            let routed = self.experts(&split, prefetch)?;
            let merged = self.project("mlp.merge_linear", &routed)?;
            if self.seq.original {
                merged.eval()?;
            }
            let shared = self.reference_ff(rot, "shared_", &x, 1, self.arch.expert_hidden)?;
            let specific = self.reference_ff(rot, "modality_", &x, 3, self.arch.expert_hidden)?;
            return Ok(merged.add(shared.add(specific)?)?);
        }
        if !self.routed {
            if x.shape()[1] % 256 == 0 && self.arch.dense.is_multiple_of(256) {
                let (x_i8, x_sc) = fused_convrot_blk256_i8(&x)?;
                return self.feed_forward_i8("", &x_i8, &x_sc, &x, 3, self.arch.dense);
            }
            let x_rot = fast_convrot(&x)?;
            return self.feed_forward_rot("", &x_rot, 3, self.arch.dense);
        }
        let rows = self
            .weights
            .shard
            .shape(&format!("{}mlp.split_linear.weight", self.weights.prefix))?[0];
        let split_mat = self
            .cache
            .dense_matrix(&self.weights, "mlp.split_linear", 0..rows)?;
        if split_mat.can_w4a8(x.shape()[0]) {
            let (x_i8, x_sc) = fused_convrot_blk256_i8(&x)?;
            let split = split_mat.forward_i8(&x_i8, &x_sc)?;
            let routed = self.experts(&split, prefetch)?;
            let merged = self.project("mlp.merge_linear", &routed)?;
            let shared =
                self.feed_forward_i8("shared_", &x_i8, &x_sc, &x, 1, self.arch.expert_hidden)?;
            let specific =
                self.feed_forward_i8("modality_", &x_i8, &x_sc, &x, 3, self.arch.expert_hidden)?;
            Ok(merged.add(shared.add(specific)?)?)
        } else {
            let x_rot = fast_convrot(&x)?;
            let split = split_mat.forward(&x_rot)?;
            let routed = self.experts(&split, prefetch)?;
            let merged = self.project("mlp.merge_linear", &routed)?;
            let shared = self.feed_forward_rot("shared_", &x_rot, 1, self.arch.expert_hidden)?;
            let specific =
                self.feed_forward_rot("modality_", &x_rot, 3, self.arch.expert_hidden)?;
            Ok(merged.add(shared.add(specific)?)?)
        }
    }

    fn residual(
        &mut self,
        input: &Streams,
        name: &str,
        norm: &str,
        f: impl FnOnce(&mut Self, Array) -> Result<Array>,
    ) -> Result<Streams> {
        let stream = input.values.reshape(&[-1, 4, self.arch.hidden as i32])?;
        let bias = self.cache.float(&self.weights, &format!("{name}.bias"))?;
        let h = self
            .gate_projection(
                &format!("{name}.proj.weight"),
                &input.values,
                true,
                input.gain.as_ref(),
            )?
            .add(&bias)?;
        let (pre, post, matrix) = if !self.seq.original {
            fused_sinkhorn(&h, !self.seq.precision.is_w4a8())?
        } else {
            reference_sinkhorn(&h)?
        };
        if self.seq.fuse_residuals {
            let weight = self
                .cache
                .float(&self.weights, norm)?
                .reshape(&[-1, 6144])?;
            let x = residual::merge(&stream, &pre, &weight, self.seq.sizes)?;
            let branch = f(self, x)?;
            let (values, gain) = residual::update(&stream, &matrix, &branch, &post)?;
            values.eval()?;
            return Ok(Streams {
                values,
                gain: Some(gain),
            });
        }
        if !self.seq.original {
            let rows = fused_merge_streams(&stream, &pre)?;
            let x = self.normalise(norm, &rows, Dtype::Bfloat16)?;
            let branch = f(self, x)?;
            let out = fused_update_streams(&stream, &matrix, &branch, &post)?
                .reshape(&[-1, input.values.shape()[1]])?;
            out.eval()?;
            return Ok(Streams::new(out));
        }
        let count = input.values.shape()[0];
        let rows = row_blocks(count, |range| {
            mix_rows(&stream.index(range.clone()), &pre.index(range))
        })?;
        let x = self.normalise(norm, &rows, Dtype::Bfloat16)?;
        let branch = f(self, x)?;
        branch.eval()?;
        drop(rows);
        let values = row_blocks(count, |range| {
            let out = update_streams(
                &stream.index(range.clone()),
                &matrix.index(range.clone()),
                &branch.index(range.clone()),
                &post.index(range),
            )?;
            Ok(out.reshape(&[-1, input.values.shape()[1]])?)
        })?;
        Ok(Streams::new(values))
    }

    pub(super) fn run(
        &mut self,
        input: Streams,
        pool: Option<&mut RawSlotPool>,
    ) -> Result<Streams> {
        if !self.routed {
            return self.apply(input, None);
        }
        if self.cache.pin_moe {
            if let Some(bank) = self.cache.resident.take() {
                let stream = PrefetchStream {
                    pool: &bank,
                    ready_rx: None,
                    free_tx: None,
                    in_flight: 4,
                };
                let output = self.apply(input, Some(stream));
                self.cache.resident = Some(bank);
                return output;
            }
            let mut bank = RawSlotPool::pinned(self.arch, self.batch)?;
            let output = self.fill_and_apply(input, &mut bank)?;
            self.cache.resident = Some(bank);
            return Ok(output);
        }
        match pool {
            Some(pool) => self.fill_and_apply(input, pool),
            None => self.apply(input, None),
        }
    }

    fn apply(&mut self, input: Streams, prefetch: Option<PrefetchStream<'_>>) -> Result<Streams> {
        let h = self.residual(
            &input,
            "mhc_attn",
            "attention.pre_norm.weight",
            Self::attention,
        )?;
        drop(input);
        self.residual(&h, "mhc_mlp", "mlp.pre_norm.weight", |layer, x| {
            layer.mlp(x, prefetch)
        })
    }

    fn fill_and_apply(&mut self, input: Streams, pool: &mut RawSlotPool) -> Result<Streams> {
        let worker_weights = self.weights.experts();
        pool.align(&worker_weights)?;
        let a = self.arch;
        let pinned = self.cache.pin_moe;
        debug_assert_eq!(pool.batch(), self.batch);
        let windows_per_head = a.experts.div_ceil(self.batch);
        let total_windows = a.heads * windows_per_head;
        let n_slots = pool.len();
        let slot_ptrs: Vec<_> = (0..n_slots).map(|s| pool.ptrs(s)).collect();

        let batch = self.batch;
        let mut workers = plan_readers(8, total_windows);
        let in_flight = 4usize.min(n_slots.saturating_sub(2).max(1));

        std::thread::scope(|scope| {
            let (free_tx, free_rx) = sync_channel::<usize>(n_slots);
            for slot in 0..n_slots {
                free_tx.send(slot).expect("seed slot pool");
            }
            // A pinned slot belongs to exactly one window. Closing the work queue
            // after seeding it lets each worker finish without recycling storage.
            let free_tx = (!pinned).then_some(free_tx);
            let free_rx = Arc::new(Mutex::new(free_rx));
            let next_win = Arc::new(AtomicUsize::new(0));
            let (res_tx, res_rx) = sync_channel::<(usize, Result<usize>)>(n_slots);
            let (ready_tx, ready_rx) = sync_channel::<Result<usize>>(n_slots);

            if let Some(ref mut rpool) = workers {
                while let Some(_slot) = rpool.take_slot() {
                    let next_win = Arc::clone(&next_win);
                    let free_rx = Arc::clone(&free_rx);
                    let slot_ptrs = &slot_ptrs;
                    let res_tx = res_tx.clone();
                    let ww = Weights {
                        shard: worker_weights.shard,
                        prefix: worker_weights.prefix.clone(),
                    };
                    std::thread::Builder::new().spawn_scoped(scope, move || {
                        loop {
                            // Claim a buffer first so the next window in order cannot be starved.
                            let Ok(slot) = free_rx.lock().unwrap().recv() else {
                                break;
                            };
                            let idx = if pinned {
                                slot
                            } else {
                                next_win.fetch_add(1, Ordering::Relaxed)
                            };
                            if idx >= total_windows {
                                break;
                            }
                            let head = idx / windows_per_head;
                            let w = idx % windows_per_head;
                            let s = w * batch;
                            let e = (s + batch).min(a.experts);
                            let base = head * a.experts;
                            // SAFETY: Each slot is issued once and returned only after
                            // its final dependent GPU operation has completed. Pinned
                            // slots are never reissued. The scope keeps the pool alive.
                            #[allow(unsafe_code)]
                            let res = unsafe {
                                ww.read_raw_into_slot(base + s..base + e, slot_ptrs[slot])
                            }
                            .map(|()| slot);
                            if res_tx.send((idx, res)).is_err() {
                                break;
                            }
                        }
                    })?;
                }
            }
            drop(res_tx);

            std::thread::Builder::new().spawn_scoped(scope, move || {
                let mut pending = BTreeMap::new();
                let mut next = 0usize;
                for (idx, item) in res_rx {
                    pending.insert(idx, item);
                    while let Some(ready) = pending.remove(&next) {
                        let failed = ready.is_err();
                        if ready_tx.send(ready).is_err() || failed {
                            return;
                        }
                        next += 1;
                    }
                }
            })?;

            let stream = PrefetchStream {
                pool,
                ready_rx: Some(&ready_rx),
                free_tx: free_tx.as_ref(),
                in_flight,
            };
            let out = self.apply(input, Some(stream));
            drop(ready_rx);
            drop(free_tx);
            out
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::BLOCK_ROWS;

    #[test]
    #[ignore = "uses the local Metal device"]
    fn residual_kernels_match_the_mlx_reduction_order() -> Result<()> {
        let mut state = 0x0002_badd_eece_eed1_u64;
        let mut sample = |shape: &[i32]| {
            let data: Vec<_> = (0..shape.iter().product::<i32>())
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state as i32 as f32 * (3.0 / i32::MAX as f32)
                })
                .collect();
            Array::from_slice(&data, shape)
        };
        for width in [6144, 24576] {
            let data = sample(&[37, width]).as_dtype(Dtype::Bfloat16)?;
            let scale = (width == 6144).then(|| sample(&[width]));
            let actual = if let Some(w) = &scale {
                branch_rms(&data, w)?
            } else {
                data.as_type::<f32>()?
                    .multiply(super::super::kernels::stream_gain(&data)?)?
            };
            let expected = fast::rms_norm(data.as_type::<f32>()?, scale.as_ref(), 1e-6)?
                .as_dtype(actual.dtype())?;
            assert_eq!(
                actual
                    .ne(&expected)?
                    .as_type::<i32>()?
                    .sum(false)?
                    .item_exact::<i32>(),
                0
            );
        }
        let h = sample(&[32771, 24]);
        let (pre, post, matrix) = fused_sinkhorn(&h, true)?;
        let (p, q, m) = reference_sinkhorn(&h)?;
        for (actual, expected) in [(pre, p), (post, q), (matrix, m)] {
            assert_eq!(
                actual
                    .view::<u16>()?
                    .ne(expected.view::<u16>()?)?
                    .as_type::<i32>()?
                    .sum(false)?
                    .item_exact::<i32>(),
                0
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn fused_streams_match_the_reduction_and_batched_product() -> Result<()> {
        let sample = |shape: &[i32], offset: i32| {
            let data: Vec<_> = (0..shape.iter().product::<i32>())
                .map(|idx| (((idx * 53 + offset) % 101) - 50) as f32 / 31.)
                .collect();
            Array::from_slice(&data, shape).as_dtype(Dtype::Bfloat16)
        };
        for rows in [9, 1, 37] {
            let x = sample(&[rows, 4, 256], 13)?;
            let pre = sample(&[rows, 4], 21)?;
            let post = sample(&[rows, 4], 45)?;
            let matrix = sample(&[rows, 4, 4], 7)?;
            let branch = sample(&[rows, 256], 67)?;
            let xf = x.as_type::<f32>()?;
            let merged = xf
                .multiply(pre.as_type::<f32>()?.expand_dims(-1)?)?
                .sum_axis(1, false)?
                .as_dtype(Dtype::Bfloat16)?;
            let spread = post
                .as_type::<f32>()?
                .expand_dims(-1)?
                .multiply(branch.as_type::<f32>()?.expand_dims(1)?)?;
            let out = matrix
                .as_type::<f32>()?
                .matmul(&xf)?
                .add(spread)?
                .as_dtype(Dtype::Bfloat16)?;
            for (expected, actual) in [
                (merged, fused_merge_streams(&x, &pre)?),
                (out, fused_update_streams(&x, &matrix, &branch, &post)?),
            ] {
                assert_eq!(expected.shape(), actual.shape());
                assert_eq!(actual.dtype(), Dtype::Bfloat16);
                assert!(actual.eq(expected)?.all(false)?.item_exact::<bool>());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn rotary_positions_continue_into_the_last_partial_block() -> Result<()> {
        let n = BLOCK_ROWS + 3;
        let boundary = BLOCK_ROWS as usize;
        let mut sine = vec![0f32; n as usize];
        let mut cosine = vec![1f32; n as usize];
        sine[boundary..].fill(1.);
        cosine[boundary..].fill(0.);
        let seq = Sequence {
            original: false,
            fuse_residuals: false,
            precision: Precision::W4A8,
            sizes: [n - 2, 1, 1],
            sine: Array::from_slice(&sine, &[n, 1, 1]),
            cosine: Array::from_slice(&cosine, &[n, 1, 1]),
        };
        let rows = [2f32, 3., 4., 5.].repeat(n as usize);
        let x = Array::from_slice(&rows, &[n, 1, 4]);
        let rotated = seq.rope_fallback(&x)?.as_type::<f32>()?;
        let result = rotated.try_as_slice::<f32>()?;
        assert_eq!(&result[..boundary * 4], &rows[..boundary * 4]);
        assert_eq!(&result[boundary * 4..], [-3., 2., 4., 5.].repeat(3));
        Ok(())
    }
}
