use std::collections::HashMap;
use std::ops::Range;

use anyhow::Result;
use mlx_rs::Array;

use super::int4::{DenseInt4, Int4, RawSlotPool, Weights};

/// The expert buffers can outlive a step only when the caller opts into RAM caching.
pub struct LayerCache {
    floats: HashMap<String, Array>,
    bf16_weights: HashMap<String, Array>,
    matrices: HashMap<(String, usize, usize), Int4>,
    dense_matrices: HashMap<(String, usize, usize), DenseInt4>,
    pub cache_dense: bool,
    pub pin_moe: bool,
    pub resident: Option<RawSlotPool>,
}

impl LayerCache {
    pub fn new(cache_dense: bool, pin_moe: bool) -> Self {
        Self {
            floats: HashMap::new(),
            bf16_weights: HashMap::new(),
            matrices: HashMap::new(),
            dense_matrices: HashMap::new(),
            cache_dense,
            pin_moe,
            resident: None,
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

    pub fn matrix(
        &mut self,
        weights: &Weights<'_>,
        key: &str,
        range: Range<usize>,
    ) -> Result<Int4> {
        let k = (key.to_string(), range.start, range.end);
        if let Some(m) = self.matrices.get(&k) {
            return Ok(m.clone());
        }
        let m = weights.matrix(key, range)?;
        if self.cache_dense {
            self.matrices.insert(k, m.clone());
        }
        Ok(m)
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
}
