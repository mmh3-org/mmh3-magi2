use anyhow::Result;
use mlx_rs::{
    Array, Dtype, fast,
    ops::{self, indexing::IndexOp},
};

use super::{
    int4::{Rotation, Weights, swiglu},
    moe::Experts,
    row_blocks,
};
use crate::{clip::Plan, model::Architecture};

thread_local! {
    static MIX: super::Kernel = super::pointwise(weighted_sum);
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

fn merge_streams(x: &Array, pre: &Array) -> Result<Array> {
    let mut factors = Vec::with_capacity(8);
    for i in 0..4 {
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
    pub sizes: [i32; 3],
    sine: Array,
    cosine: Array,
}

impl Sequence {
    pub fn new(plan: &Plan, text: i32, arch: Architecture) -> Result<Self> {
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
        Ok(Self {
            sizes: [plan.video_tokens as i32, plan.audio_tokens as i32, text],
            sine: angles.sin()?,
            cosine: angles.cos()?,
        })
    }

    fn rope(&self, x: &Array) -> Result<Array> {
        // The position width derives from hidden/query_heads (96), while each Q/K head is 128 wide.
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
            part.eval()?;
            parts.push(part);
            start += rows;
        }
        Ok(ops::concatenate(&parts, 0)?)
    }
}

pub struct Layer<'a> {
    pub weights: Weights<'a>,
    pub seq: &'a Sequence,
    pub rotation: &'a Rotation,
    pub arch: Architecture,
    pub routed: bool,
    pub batch: usize,
}

impl Layer<'_> {
    fn groups(&self) -> usize {
        if self.routed { 1 } else { 3 }
    }

    fn normalise(&self, key: &str, x: &Array, dtype: Dtype) -> Result<Array> {
        let d = *x.shape().last().unwrap();
        let weights = self.weights.float(key)?.reshape(&[-1, d])?;
        self.seq.grouped(x, weights.shape()[0] as usize, |part, i| {
            let weight = weights.index(i as i32);
            Ok(fast::rms_norm(part.as_type::<f32>()?, Some(&weight), 1e-6)?.as_dtype(dtype)?)
        })
    }

    fn float_linear(
        &self,
        key: &str,
        x: &Array,
        prepare: impl Fn(Array) -> Result<Array>,
    ) -> Result<Array> {
        let w = self.weights.float(key)?;
        let w = w.reshape(&[self.groups() as i32, -1, w.shape()[1]])?;
        self.seq.grouped(x, self.groups(), |part, i| {
            let matrix = w.index(i as i32).transpose()?;
            row_blocks(part.shape()[0], |range| {
                Ok(prepare(part.index(range).as_type::<f32>()?)?.matmul(&matrix)?)
            })
        })
    }

    fn linear(&self, key: &str, x: &Array, groups: usize, out: usize) -> Result<Array> {
        self.seq.grouped(x, groups, |part, i| {
            let w = self.weights.matrix(key, i * out..(i + 1) * out)?;
            let result = w.forward(&self.rotation.apply(&part)?, None)?;
            result.eval()?;
            Ok(result)
        })
    }

    fn attention(&self, input: &Array) -> Result<Array> {
        let a = self.arch;
        let x = self.normalise("attention.pre_norm.weight", input, Dtype::Bfloat16)?;
        let gate = ops::sigmoid(self.float_linear("attention.linear_g.weight", &x, Ok)?)?;
        let d = a.head_dim as i32;
        let q = (a.query_heads * a.head_dim) as i32;
        let kv = (a.kv_heads * a.head_dim) as i32;
        let values = self.linear(
            "attention.linear_qkv",
            &x,
            self.groups(),
            (q + 2 * kv) as usize,
        )?;
        let geometry = |data: Array, heads: usize| data.reshape(&[-1, heads as i32, d]);
        let layout = |x: Array| x.transpose_axes(&[1, 0, 2])?.expand_dims(0);
        let query = geometry(values.index((.., ..q)), a.query_heads)?;
        let key = geometry(values.index((.., q..q + kv)), a.kv_heads)?;
        let val = geometry(values.index((.., q + kv..)), a.kv_heads)?;
        let query =
            self.seq
                .rope(&self.normalise("attention.q_norm.weight", &query, Dtype::Float32)?)?;
        let key =
            self.seq
                .rope(&self.normalise("attention.k_norm.weight", &key, Dtype::Float32)?)?;
        let sinks = self
            .weights
            .float("attention.sinks")?
            .as_dtype(query.dtype())?;
        let mixed = fast::scaled_dot_product_attention(
            layout(query)?,
            layout(key)?,
            layout(val)?,
            (d as f32).sqrt().recip(),
            None,
            &sinks,
        )?;
        let heads = mixed
            .index(0)
            .transpose_axes(&[1, 0, 2])?
            .as_type::<f32>()?;
        let out = heads
            .multiply(gate.expand_dims(-1)?)?
            .reshape(&[-1, q])?
            .as_dtype(Dtype::Bfloat16)?;
        self.linear("attention.linear_proj", &out, self.groups(), a.hidden)
    }

    fn feed_forward(&self, prefix: &str, x: &Array, groups: usize, inner: usize) -> Result<Array> {
        let width = self.arch.hidden;
        self.seq.grouped(x, groups, |part, i| {
            let up = self.weights.matrix(
                &format!("mlp.{prefix}gate_up_proj"),
                2 * i * inner..2 * (i + 1) * inner,
            )?;
            let down = self.weights.matrix(
                &format!("mlp.{prefix}down_proj"),
                i * width..(i + 1) * width,
            )?;
            row_blocks(part.shape()[0], |range| {
                let rows = part.index(range);
                let pair = up.forward(&self.rotation.apply(&rows)?, None)?;
                down.forward(&self.rotation.apply(&swiglu(&pair)?)?, None)
            })
        })
    }

    fn mlp(&self, input: &Array) -> Result<Array> {
        let x = self.normalise("mlp.pre_norm.weight", input, Dtype::Bfloat16)?;
        if !self.routed {
            return self.feed_forward("", &x, 3, self.arch.dense);
        }
        let split = self
            .weights
            .project("mlp.split_linear", &x, self.rotation)?;
        let experts = Experts {
            arch: self.arch,
            rotation: self.rotation,
            batch: self.batch,
            weights: &self.weights,
        };
        let routed = experts.run(&split)?;
        let merged = self
            .weights
            .project("mlp.merge_linear", &routed, self.rotation)?;
        merged.eval()?;
        let shared = self.feed_forward("shared_", &x, 1, self.arch.expert_hidden)?;
        let specific = self.feed_forward("modality_", &x, 3, self.arch.expert_hidden)?;
        Ok(merged.add(shared.add(specific)?)?)
    }

    fn residual(
        &self,
        input: &Array,
        name: &str,
        f: impl FnOnce(&Array) -> Result<Array>,
    ) -> Result<Array> {
        let stream = input.reshape(&[-1, 4, self.arch.hidden as i32])?;
        let h = self
            .float_linear(&format!("{name}.proj.weight"), input, |x| {
                Ok(fast::rms_norm(x, None, 1e-6)?)
            })?
            .add(self.weights.float(&format!("{name}.bias"))?)?;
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
        let matrix = matrix.as_dtype(Dtype::Bfloat16)?;
        let count = input.shape()[0];
        let rows = row_blocks(count, |range| {
            merge_streams(&stream.index(range.clone()), &pre.index(range))
        })?;
        let branch = f(&rows)?;
        branch.eval()?;
        drop(rows);
        row_blocks(count, |range| {
            let out = update_streams(
                &stream.index(range.clone()),
                &matrix.index(range.clone()),
                &branch.index(range.clone()),
                &post.index(range),
            )?;
            Ok(out.reshape(&[-1, input.shape()[1]])?)
        })
    }

    pub fn run(&self, input: Array) -> Result<Array> {
        let h = self.residual(&input, "mhc_attn", |x| self.attention(x))?;
        drop(input);
        self.residual(&h, "mhc_mlp", |x| self.mlp(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::BLOCK_ROWS;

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
                (merged, merge_streams(&x, &pre)?),
                (out, update_streams(&x, &matrix, &branch, &post)?),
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
            sizes: [n - 2, 1, 1],
            sine: Array::from_slice(&sine, &[n, 1, 1]),
            cosine: Array::from_slice(&cosine, &[n, 1, 1]),
        };
        let rows = [2f32, 3., 4., 5.].repeat(n as usize);
        let x = Array::from_slice(&rows, &[n, 1, 4]);
        let rotated = seq.rope(&x)?.as_type::<f32>()?;
        let result = rotated.try_as_slice::<f32>()?;
        assert_eq!(&result[..boundary * 4], &rows[..boundary * 4]);
        assert_eq!(&result[boundary * 4..], [-3., 2., 4., 5.].repeat(3));
        Ok(())
    }
}
