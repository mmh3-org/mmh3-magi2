use std::ops::Range;

use anyhow::{Result, ensure};
use mlx_rs::{
    Array, Dtype,
    ops::{self, indexing::IndexOp},
};

use super::int4::{Rotation, Weights, swiglu};
use crate::model::Architecture;

const MAX_ROUTES: usize = 8192;

struct Group {
    experts: Range<usize>,
    tokens: Vec<u32>,
    local: Vec<u32>,
}

struct Dispatch {
    groups: Vec<Group>,
    restore: Vec<u32>,
}

impl Dispatch {
    fn new(ids: &[u32], count: usize, top_k: usize, batch: usize) -> Result<Self> {
        let mut bins = vec![Vec::new(); count];
        for (i, &id) in ids.iter().enumerate() {
            ensure!((id as usize) < count, "invalid router index {id}");
            bins[id as usize].push(i);
        }
        let mut restore = vec![0; ids.len()];
        let mut groups = vec![];
        let mut i = 0;
        let mut sorted = 0;
        while i < count {
            if bins[i].is_empty() {
                i += 1;
                continue;
            }
            let start = i;
            let mut tokens = vec![];
            let mut local = vec![];
            while i < count && i - start < batch && !bins[i].is_empty() {
                for &route in &bins[i] {
                    restore[route] = sorted;
                    sorted += 1;
                    tokens.push((route / top_k) as u32);
                    local.push((i - start) as u32);
                }
                i += 1;
            }
            groups.push(Group {
                experts: start..i,
                tokens,
                local,
            });
        }
        Ok(Self { groups, restore })
    }
}

fn route(x: &Array, router: &Array, bias: &Array, k: i32) -> Result<(Array, Array)> {
    let raw = ops::sigmoid(x.as_type::<f32>()?.matmul(router.transpose()?)?)?;
    // Expert bias only selects the winners. Mixing probabilities use the unbiased scores.
    let ids = ops::argpartition_axis(raw.add(bias)?.negative()?, k - 1, -1)?
        .index((.., ..k))
        .contiguous()?;
    let selected = raw.take_along_axis(&ids, -1)?;
    let norm = ops::maximum(selected.sum_axis(-1, true)?, Array::from_f32(1e-12))?;
    Ok((ids, selected.divide(norm)?.multiply(Array::from_f32(5.16))?))
}

pub struct Experts<'a> {
    pub weights: &'a Weights<'a>,
    pub rotation: &'a Rotation,
    pub arch: Architecture,
    pub batch: usize,
}

impl Experts<'_> {
    fn run_head(&self, x: &Array, head: usize, router: &Array, bias: &Array) -> Result<Array> {
        let k = self.arch.top_k;
        let n = self.arch.experts;
        let dim = self.arch.expert_dim as i32;
        let (ids, probabilities) = route(x, router, bias, k as i32)?;
        let dispatch = Dispatch::new(ids.try_as_slice::<u32>()?, n, k, self.batch)?;
        let rotated = self.rotation.apply(x)?;
        let mut chunks = Vec::new();
        for group in dispatch.groups {
            let range = head * n + group.experts.start..head * n + group.experts.end;
            let incoming = self
                .weights
                .matrix("mlp.moe_mlp.W_gate_up", range.clone())?;
            let outgoing = self.weights.matrix("mlp.moe_mlp.W_down", range)?;
            for (tokens, expert) in group
                .tokens
                .chunks(MAX_ROUTES)
                .zip(group.local.chunks(MAX_ROUTES))
            {
                let shape = [tokens.len() as i32];
                let rows = Array::from_slice(tokens, &shape);
                let ids = Array::from_slice(expert, &shape);
                let input = rotated.take_axis(rows, 0)?.expand_dims(1)?;
                let pair = incoming.forward(&input, Some(&ids))?;
                let hidden = self.rotation.apply(&swiglu(&pair)?)?;
                let output = outgoing.forward(&hidden, Some(&ids))?.reshape(&[-1, dim])?;
                // MLX is lazy. Finishing the tile here releases its weight banks before the next read.
                output.eval()?;
                chunks.push(output);
            }
        }
        let restore = Array::from_slice(&dispatch.restore, &[x.shape()[0], k as i32]);
        let aligned = ops::concatenate(&chunks, 0)?.take_axis(restore, 0)?;
        let mixed = aligned
            .as_type::<f32>()?
            .multiply(probabilities.expand_dims(-1)?)?
            .sum_axis(1, false)?;
        let mixed = mixed.as_dtype(Dtype::Bfloat16)?;
        mixed.eval()?;
        Ok(mixed)
    }

    pub fn run(&self, x: &Array) -> Result<Array> {
        let a = self.arch;
        let (heads, experts, d) = (a.heads as i32, a.experts as i32, a.expert_dim as i32);
        let router = self
            .weights
            .float("mlp.moe_mlp.router.weight")?
            .reshape(&[heads, experts, d])?;
        let bias = self
            .weights
            .float("mlp.moe_mlp.router.expert_bias")?
            .reshape(&[heads, experts])?;
        let x = x.reshape(&[-1, heads, d])?;
        let mut outputs = Vec::with_capacity(a.heads);
        for head in 0..heads {
            outputs.push(self.run_head(
                &x.index((.., head, ..)).contiguous()?,
                head as usize,
                &router.index(head),
                &bias.index(head),
            )?);
        }
        Ok(ops::concatenate(&outputs, 1)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn batches_skip_cold_experts_and_restore_original_order() -> Result<()> {
        let ids = [5, 3, 1, 0, 4, 3, 0, 5];
        let d = Dispatch::new(&ids, 6, 2, 2)?;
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
        assert!(Dispatch::new(&[7], 6, 1, 2).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn routing_bias_does_not_change_mixture_weights() -> Result<()> {
        let x = Array::from_slice(&[1f32], &[1, 1]);
        let router = Array::from_slice(&[0., 3f32.ln(), 9f32.ln()], &[3, 1]);
        let bias = Array::from_slice(&[2f32, 0., -1.], &[3]);
        let (ids, p) = route(&x, &router, &bias, 2)?;
        let mut pairs: Vec<_> = ids
            .try_as_slice::<u32>()?
            .iter()
            .zip(p.try_as_slice::<f32>()?)
            .collect();
        pairs.sort_by_key(|x| x.0);
        assert_eq!((*pairs[0].0, *pairs[1].0), (0, 1));
        assert!((*pairs[0].1 - 2.064).abs() < 1e-5);
        assert!((*pairs[1].1 - 3.096).abs() < 1e-5);
        Ok(())
    }
}
