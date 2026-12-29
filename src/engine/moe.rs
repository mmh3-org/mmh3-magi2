use anyhow::Result;
use mlx_rs::{
    Array, Dtype,
    ops::{self, indexing::IndexOp},
};

use super::{
    int4::{Rotation, Weights, swiglu},
    routes::dispatch,
};
use crate::model::Architecture;

const MAX_ROUTES: usize = 8192;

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
        let plan = dispatch(ids.try_as_slice::<u32>()?, n, k, self.batch)?;
        let rotated = self.rotation.apply(x)?;
        let mut chunks: Vec<Array> = Vec::new();
        let weights = self.weights;
        let groups = &plan.groups;
        let read = |experts: std::ops::Range<usize>| -> Result<_> {
            let range = head * n + experts.start..head * n + experts.end;
            let up = weights.read_matrix("mlp.moe_mlp.W_gate_up", range.clone())?;
            let down = weights.read_matrix("mlp.moe_mlp.W_down", range)?;
            Ok((up, down))
        };
        std::thread::scope(|scope| -> Result<()> {
            // Keep MLX on the calling thread. Drop the receiver before joining the
            // reader so an inference error cannot leave it blocked on a full queue.
            let (send, receive) = std::sync::mpsc::sync_channel(1);
            std::thread::Builder::new().spawn_scoped(scope, move || {
                for group in groups {
                    let bank = read(group.experts.clone());
                    let failed = bank.is_err();
                    if send.send(bank).is_err() || failed {
                        break;
                    }
                }
            })?;
            for group in groups {
                let (up, down) = receive.recv()??;
                let incoming = up.upload()?;
                let outgoing = down.upload()?;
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
                    // A short final tile rarely covers the next SSD read, so keep two tiles queued.
                    mlx_rs::transforms::async_eval([&output])?;
                    if chunks.len() >= 2 {
                        chunks[chunks.len() - 2].eval()?;
                    }
                    chunks.push(output);
                }
            }
            Ok(())
        })?;
        let restore = Array::from_slice(&plan.restore, &[x.shape()[0], k as i32]);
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
