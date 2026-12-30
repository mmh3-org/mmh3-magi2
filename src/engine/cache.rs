use std::collections::HashMap;
use std::ops::Range;

use anyhow::Result;
use mlx_rs::Array;

use super::int4::{DenseInt4, Int4, RawInt4, Weights};

/// Per-layer resident weight cache in Apple Silicon Unified Memory.
/// - Non-MoE weights across all 40 layers total ~9.3 GiB and stay resident across steps.
/// - Up to `ram_cache_layers` routed layers also pin their per-head MoE INT4 weights (~6.4 GiB each).
pub struct LayerCache {
    floats: HashMap<String, Array>,
    bf16_weights: HashMap<String, Array>,
    dense_matrices: HashMap<(String, usize, usize), DenseInt4>,
    pub cache_dense: bool,
    pub pin_moe: bool,
    moe_heads: Vec<Option<(Int4, Int4)>>,
    raw_moe_heads: Vec<Option<(RawInt4, RawInt4)>>,
}

impl LayerCache {
    pub fn new(cache_dense: bool, pin_moe: bool) -> Self {
        Self {
            floats: HashMap::new(),
            bf16_weights: HashMap::new(),
            dense_matrices: HashMap::new(),
            cache_dense,
            pin_moe,
            moe_heads: Vec::new(),
            raw_moe_heads: Vec::new(),
        }
    }

    pub fn float(&mut self, weights: &Weights<'_>, key: &str) -> Result<Array> {
        if let Some(a) = self.floats.get(key) {
            return Ok(a.clone());
        }
        let a = weights.float(key)?;
        if self.cache_dense {
            self.floats.insert(key.to_string(), a.clone());
        }
        Ok(a)
    }

    pub fn bf16(&mut self, weights: &Weights<'_>, key: &str) -> Result<Array> {
        if let Some(a) = self.bf16_weights.get(key) {
            return Ok(a.clone());
        }
        let a = weights.float(key)?.as_dtype(mlx_rs::Dtype::Bfloat16)?;
        if self.cache_dense {
            a.eval()?;
            self.bf16_weights.insert(key.to_string(), a.clone());
        }
        Ok(a)
    }

    pub fn dense_matrix(
        &mut self,
        weights: &Weights<'_>,
        key: &str,
        range: Range<usize>,
    ) -> Result<DenseInt4> {
        let k = (key.to_string(), range.start, range.end);
        if let Some(m) = self.dense_matrices.get(&k) {
            return Ok(m.clone());
        }
        let m = weights.dense_matrix(key, range)?;
        if self.cache_dense {
            self.dense_matrices.insert(k, m.clone());
        }
        Ok(m)
    }

    pub fn moe_ready(&self, heads: usize) -> bool {
        self.pin_moe && self.moe_heads.len() == heads && self.moe_heads.iter().all(|h| h.is_some())
    }

    pub fn get_head_moe(&self, head: usize) -> Option<&(Int4, Int4)> {
        self.moe_heads.get(head).and_then(|x| x.as_ref())
    }

    pub fn set_head_moe(&mut self, heads: usize, head: usize, up: Int4, down: Int4) {
        if self.moe_heads.len() != heads {
            self.moe_heads = (0..heads).map(|_| None).collect();
        }
        self.moe_heads[head] = Some((up, down));
    }

    pub fn raw_moe_ready(&self, heads: usize) -> bool {
        self.pin_moe
            && self.raw_moe_heads.len() == heads
            && self.raw_moe_heads.iter().all(|h| h.is_some())
    }

    pub fn get_head_raw_moe(&self, head: usize) -> Option<&(RawInt4, RawInt4)> {
        self.raw_moe_heads.get(head).and_then(|x| x.as_ref())
    }

    pub fn set_head_raw_moe(&mut self, heads: usize, head: usize, up: RawInt4, down: RawInt4) {
        if self.raw_moe_heads.len() != heads {
            self.raw_moe_heads = (0..heads).map(|_| None).collect();
        }
        self.raw_moe_heads[head] = Some((up, down));
    }
}
