use std::ops::Range;

use anyhow::{Result, ensure};
use mlx_rs::{
    Array, Dtype,
    error::Exception,
    ops::{self, GatherQmmOptions, QuantizedMatmulOptions, indexing::IndexOp},
};

use crate::shard::Shard;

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

    pub fn matrix(&self, key: &str, range: Range<usize>) -> Result<Int4> {
        self.read_matrix(key, range)?.upload()
    }

    pub(super) fn read_matrix(&self, key: &str, range: Range<usize>) -> Result<Packed> {
        let name = format!("{}{key}.weight", self.prefix);
        let shape = self.shard.shape(&name)?;
        let mut dims = dims(shape);
        dims[0] = range.len() as i32;
        let words = self.shard.words(&name, range.clone())?;
        let scales = self.shard.floats(&format!("{name}_scale"), range)?;
        Packed::new(words, scales, dims)
    }

    pub fn project(&self, key: &str, x: &Array, rotation: &Rotation) -> Result<Array> {
        let rows = self.shard.shape(&format!("{}{key}.weight", self.prefix))?[0];
        self.matrix(key, 0..rows)?
            .forward(&rotation.apply(x)?, None)
    }
}

fn dims(shape: &[usize]) -> Vec<i32> {
    shape.iter().map(|&d| d as i32).collect()
}

pub struct Rotation(Array);

impl Rotation {
    pub fn new() -> Result<Self> {
        let mut table = Vec::with_capacity(256 * 256);
        for i in 0..256 {
            for j in 0..256 {
                let mut sign = 1.;
                for shift in [0, 2, 4, 6] {
                    if (((i ^ j) >> shift) & 3) == 3 {
                        sign = -sign;
                    }
                }
                table.push(sign / 16f32);
            }
        }
        Ok(Self(
            Array::from_slice(&table, &[256, 256]).as_dtype(Dtype::Bfloat16)?,
        ))
    }
    pub fn apply(&self, x: &Array) -> Result<Array> {
        ensure!(
            x.shape().last().is_some_and(|n| n % 256 == 0),
            "ConvRot needs groups of 256"
        );
        Ok(x.reshape(&[-1, 256])?.matmul(&self.0)?.reshape(x.shape())?)
    }
}

pub struct Int4 {
    codes: Array,
    scale: Array,
    bias: Array,
}

pub(super) struct Packed {
    words: Vec<u32>,
    scales: Vec<f32>,
    shape: Vec<i32>,
}

impl Packed {
    fn new(mut words: Vec<u32>, scales: Vec<f32>, shape: Vec<i32>) -> Result<Self> {
        let last = shape.len() - 1;
        ensure!(
            shape[last] % 32 == 0,
            "ConvRot rows require a multiple of 64 input channels"
        );
        // ConvRot stores two's-complement nibbles, low first. MLX uses unsigned affine codes.
        for word in &mut words {
            *word ^= 0x8888_8888;
        }
        Ok(Self {
            words,
            scales,
            shape,
        })
    }

    pub(super) fn upload(self) -> Result<Int4> {
        let Self {
            words,
            scales,
            mut shape,
        } = self;
        let last = shape.len() - 1;
        shape[last] /= 4;
        let codes = Array::from_slice(&words, &shape);
        shape[last] /= 8;
        let row = Array::from_slice(&scales, &shape[..last]).expand_dims(-1)?;
        let scale = ops::broadcast_to(&row, &shape)?
            .as_dtype(Dtype::Bfloat16)?
            .contiguous()?;
        let bias = scale
            .multiply(Array::from_f32(-8.))?
            .as_dtype(Dtype::Bfloat16)?;
        Ok(Int4 { codes, scale, bias })
    }
}

impl Int4 {
    pub fn forward(&self, x: &Array, indices: Option<&Array>) -> Result<Array> {
        let out = match indices {
            None => ops::quantized_matmul(
                x,
                &self.codes,
                &self.scale,
                &self.bias,
                QuantizedMatmulOptions {
                    transpose: true,
                    group_size: Some(64),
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
                    group_size: Some(64),
                    bits: Some(4),
                    ..Default::default()
                },
            )?,
        };
        Ok(out.as_dtype(Dtype::Bfloat16)?)
    }
}

thread_local! {
    static SWIGLU: super::Kernel = super::pointwise(activate);
}

fn activate(pair: &[Array]) -> Result<Array, Exception> {
    let (gate, linear) = (&pair[0], &pair[1]);
    let upper = Array::from_f32(7.);
    let gate = ops::minimum(gate.as_type::<f32>()?, &upper)?;
    let linear = ops::minimum(
        ops::maximum(linear.as_type::<f32>()?, Array::from_f32(-7.))?,
        &upper,
    )?;
    let sigmoid = ops::sigmoid(gate.multiply(Array::from_f32(1.702))?)?;
    gate.multiply(sigmoid)?
        .multiply(linear.add(Array::from_f32(1.))?)?
        .as_dtype(Dtype::Bfloat16)
}

pub fn swiglu(pair: &Array) -> Result<Array> {
    let mut shape = pair.shape().to_vec();
    let last = shape.last_mut().unwrap();
    let x = pair.reshape(&[-1, *last])?;
    *last /= 2;
    let gate = x.index((.., ..*last));
    let linear = x.index((.., *last..));
    let y = SWIGLU.with_borrow_mut(|f| f(&[gate, linear]))?;
    Ok(y.reshape(&shape)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "uses the local Metal device"]
    fn fused_activation_preserves_both_halves_across_tile_shapes() -> Result<()> {
        for shape in [
            vec![7, 1, 4096],
            vec![2, 32768],
            vec![1, 1, 512],
            vec![31, 1024],
        ] {
            let data: Vec<f32> = (0..shape.iter().product::<i32>())
                .map(|i| ((i * 101 % 8191) - 4095) as f32 / 256.)
                .collect();
            let x = Array::from_slice(&data, &shape).as_dtype(Dtype::Bfloat16)?;
            let width = *shape.last().unwrap() / 2;
            let full = x.reshape(&[-1, 2 * width])?.as_type::<f32>()?;
            let expected = activate(&[full.index((.., ..width)), full.index((.., width..))])?;
            let actual = swiglu(&x)?;
            assert_eq!(actual.dtype(), Dtype::Bfloat16);
            assert_eq!(actual.shape().last(), Some(&width));
            assert_eq!(
                &actual.shape()[..shape.len() - 1],
                &shape[..shape.len() - 1]
            );
            assert_eq!(
                expected.as_type::<f32>()?.try_as_slice::<f32>()?,
                actual.as_type::<f32>()?.try_as_slice::<f32>()?
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the local Metal device"]
    fn signed_nibbles_and_hadamard_match_scalar_values() -> Result<()> {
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
        Ok(())
    }
}
