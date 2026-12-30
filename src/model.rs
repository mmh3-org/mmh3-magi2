use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::shard::{Dtype, Shard};

#[derive(Clone, Copy, Debug)]
pub struct Architecture {
    pub layers: usize,
    pub outer: usize,
    pub hidden: usize,
    pub text: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub dense: usize,
    pub heads: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_dim: usize,
    pub expert_hidden: usize,
}

pub const MAGI2: Architecture = Architecture {
    layers: 40,
    outer: 2,
    hidden: 6144,
    text: 5120,
    query_heads: 64,
    kv_heads: 8,
    head_dim: 128,
    dense: 16384,
    heads: 16,
    experts: 256,
    top_k: 8,
    expert_dim: 512,
    expert_hidden: 2048,
};

impl Architecture {
    pub fn residual_width(self) -> usize {
        4 * self.hidden
    }

    pub fn max_text_tokens(self, media_tokens: usize) -> Result<usize> {
        let rows = i32::MAX as usize / self.residual_width();
        ensure!(
            media_tokens < rows,
            "clip exceeds the supported residual tensor size, reduce the duration or resolution"
        );
        Ok((rows - media_tokens).min(16384))
    }

    pub fn routed(self, layer: usize) -> bool {
        (self.outer..self.layers - self.outer).contains(&layer)
    }

    fn validate_adapters(self, shard: &Shard) -> Result<()> {
        let width = self.residual_width();
        for (name, channels) in [("video", 48), ("audio", 64), ("text", self.text)] {
            let proj = format!("pre_adapter.{name}_embedder");
            shard.expect(&format!("{proj}.weight"), Dtype::F32, &[width, channels])?;
            shard.expect(&format!("{proj}.bias"), Dtype::F32, &[width])?;
            if name != "text" {
                shard.expect(
                    &format!("post_adapter.final_linear_{name}.weight"),
                    Dtype::F32,
                    &[channels, width],
                )?;
            }
        }
        Ok(())
    }

    pub fn validate_layer(self, shard: &Shard, layer: usize) -> Result<Encoding> {
        let prefix = format!("block.layers.{layer}.");
        let float =
            |key: &str, shape: &[usize]| shard.expect(&format!("{prefix}{key}"), Dtype::F32, shape);
        let mut encoding = None;
        let mut matrix = |key: &str, shape: &[usize]| {
            let path = format!("{prefix}{key}");
            let meta = format!("{path}.comfy_quant");
            let [len] = *shard.shape(&meta)? else {
                anyhow::bail!("invalid metadata for {path}")
            };
            ensure!(len <= 4096, "metadata too large for {path}");
            shard.expect(&meta, Dtype::U8, &[len])?;
            let q: Quant = serde_json::from_slice(&shard.bytes(&meta, 0..len)?)
                .with_context(|| format!("reading {meta}"))?;
            let bank = if shape.len() == 3 {
                Some(shape[0])
            } else {
                None
            };
            ensure!(
                q.convrot && q.convrot_groupsize == 256 && q.num_experts == bank,
                "invalid ConvRot layout at {path}"
            );
            let layout = match q.layout {
                Layout::Signed {
                    quant_group_size: 64,
                } => Encoding::Signed,
                Layout::Codebook { group_size: 16 } => Encoding::Codebook,
                _ => anyhow::bail!("unsupported group size at {path}"),
            };
            ensure!(
                *encoding.get_or_insert(layout) == layout,
                "mixed weight layouts in {prefix}"
            );
            layout.validate_matrix(shard, &path, shape)
        };
        let routed = self.routed(layer);
        let groups = if routed { 1 } else { 3 };
        let h = self.hidden;
        let q = self.query_heads;
        let d = self.head_dim;
        for name in ["mhc_attn", "mhc_mlp"] {
            float(&format!("{name}.bias"), &[24])?;
            float(
                &format!("{name}.proj.weight"),
                &[groups * 24, self.residual_width()],
            )?;
        }
        float("attention.pre_norm.weight", &[groups * h])?;
        float("attention.linear_g.weight", &[groups * q, h])?;
        float("attention.sinks", &[q])?;
        for k in ["attention.k_norm.weight", "attention.q_norm.weight"] {
            float(k, &[groups * d])?;
        }
        matrix(
            "attention.linear_qkv",
            &[groups * (q + 2 * self.kv_heads) * d, h],
        )?;
        matrix("attention.linear_proj", &[groups * h, q * d])?;
        float("mlp.pre_norm.weight", &[3 * h])?;
        if routed {
            let f = self.expert_hidden;
            let n = self.expert_dim;
            let total = self.heads * self.experts;
            matrix("mlp.split_linear", &[self.heads * n, h])?;
            matrix("mlp.merge_linear", &[h, self.heads * n])?;
            float("mlp.moe_mlp.router.weight", &[total, n])?;
            float("mlp.moe_mlp.router.expert_bias", &[total])?;
            matrix("mlp.moe_mlp.W_gate_up", &[total, 2 * f, n])?;
            matrix("mlp.moe_mlp.W_down", &[total, n, f])?;
            for (name, m) in [("shared", 1), ("modality", 3)] {
                matrix(&format!("mlp.{name}_gate_up_proj"), &[m * 2 * f, h])?;
                matrix(&format!("mlp.{name}_down_proj"), &[m * h, f])?;
            }
        } else {
            matrix("mlp.gate_up_proj", &[3 * 2 * self.dense, h])?;
            matrix("mlp.down_proj", &[3 * h, self.dense])?;
        }
        encoding.context("missing ConvRot weights")
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Encoding {
    /// MAGI-2-INT4-ConvRot with signed nibbles and channel scales.
    Signed,
    /// MAGI-2-W4A8-ConvRot with a 16-entry table and E4M3 group scales.
    Codebook,
}

impl Encoding {
    pub(crate) fn validate_matrix(self, shard: &Shard, path: &str, shape: &[usize]) -> Result<()> {
        ensure!(
            matches!(shape.len(), 2 | 3)
                && shape.iter().all(|&n| n > 0)
                && shape[shape.len() - 1].is_multiple_of(16),
            "invalid projection shape for {path}"
        );
        let mut packed = shape.to_vec();
        let last = packed.len() - 1;
        packed[last] /= 2;
        shard.expect(&format!("{path}.weight"), Dtype::I8, &packed)?;
        let book = format!("{path}.weight_codebook");
        match self {
            Encoding::Signed => {
                ensure!(!shard.contains(&book), "unexpected codebook at {path}");
                shard.expect(&format!("{path}.weight_scale"), Dtype::F32, &shape[..last])
            }
            Encoding::Codebook => {
                packed[last] /= 8;
                shard.expect(&book, Dtype::F32, &[16])?;
                shard.expect(
                    &format!("{path}.weight_s_channel"),
                    Dtype::F32,
                    &shape[..last],
                )?;
                shard.expect(&format!("{path}.weight_s_rel"), Dtype::E4m3, &packed)
            }
        }
    }

    pub const fn transformer_bytes(self) -> u64 {
        match self {
            Self::Signed => 244_853_249_152,
            Self::Codebook => 274_976_763_040,
        }
    }

    pub const fn expert_bytes(self) -> usize {
        let elements = 3 * MAGI2.expert_dim * MAGI2.expert_hidden;
        let channel_scales = size_of::<f32>() * (2 * MAGI2.expert_hidden + MAGI2.expert_dim);
        let relative_scales = match self {
            Self::Signed => 0,
            Self::Codebook => elements / 16,
        };
        elements / 2 + channel_scales + relative_scales
    }
}

#[derive(Deserialize)]
#[serde(tag = "format")]
enum Layout {
    #[serde(rename = "convrot_w4a4")]
    Signed { quant_group_size: usize },
    #[serde(rename = "asym_w4a8_int8")]
    Codebook { group_size: usize },
}

#[derive(Deserialize)]
struct Quant {
    #[serde(flatten)]
    layout: Layout,
    convrot: bool,
    convrot_groupsize: usize,
    num_experts: Option<usize>,
}

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

pub struct Model {
    pub arch: Architecture,
    pub encoding: Encoding,
    pub adapters: Shard,
    pub layers: Vec<Shard>,
}

#[derive(Serialize)]
pub struct Report {
    encoding: Encoding,
    layers: usize,
    routed_layers: usize,
    heads: usize,
    experts_per_head: usize,
    active_per_head: usize,
    shards: usize,
    tensors: usize,
    tensor_bytes: usize,
}

impl Model {
    pub fn open(root: &Path, arch: Architecture) -> Result<Self> {
        let path = root.join("model.safetensors.index.json");
        let mut index =
            fs::File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        ensure!(
            index.metadata()?.len() <= 4 * 1024 * 1024,
            "index is too large"
        );
        let Index { weight_map } = serde_json::from_reader(&mut index)?;
        let mut groups = vec![BTreeSet::new(); arch.layers + 1];
        let mut encoding = None;
        let mut seen = BTreeSet::new();
        for (key, name) in &weight_map {
            ensure!(
                name.ends_with(".safetensors") && !name.contains(['/', '\\', '\0']),
                "invalid shard filename {name:?}"
            );
            let slot = if key.starts_with("pre_adapter.") || key.starts_with("post_adapter.") {
                0
            } else {
                let number = key
                    .strip_prefix("block.layers.")
                    .and_then(|rest| rest.split_once('.'))
                    .context("unexpected weight key")?
                    .0;
                let layer = number.parse::<usize>()?;
                ensure!(layer < arch.layers, "layer index out of range in {key}");
                layer + 1
            };
            groups[slot].insert(key);
        }
        let mut shards = Vec::with_capacity(groups.len());
        for (slot, keys) in groups.into_iter().enumerate() {
            let key = keys
                .first()
                .with_context(|| format!("no weights for shard {slot}"))?;
            let name = &weight_map[*key];
            ensure!(
                seen.insert(name) && keys.iter().all(|k| &weight_map[*k] == name),
                "expected a separate shard for {key}"
            );
            let shard = if slot > 0 && arch.routed(slot - 1) {
                Shard::open_nocache(&root.join(name))?
            } else {
                Shard::open(&root.join(name))?
            };
            ensure!(
                shard.keys().eq(keys.into_iter()),
                "index disagrees with {name}"
            );
            if slot == 0 {
                arch.validate_adapters(&shard)?;
            } else {
                let layout = arch.validate_layer(&shard, slot - 1)?;
                ensure!(
                    *encoding.get_or_insert(layout) == layout,
                    "different ConvRot layouts across shards, including {name}"
                );
            }
            shards.push(shard);
        }
        let adapters = shards.remove(0);
        Ok(Self {
            arch,
            encoding: encoding.context("missing checkpoint layers")?,
            adapters,
            layers: shards,
        })
    }

    pub fn report(&self) -> Report {
        let shards = std::iter::once(&self.adapters).chain(&self.layers);
        Report {
            encoding: self.encoding,
            layers: self.layers.len(),
            routed_layers: self.arch.layers - 2 * self.arch.outer,
            heads: self.arch.heads,
            experts_per_head: self.arch.experts,
            active_per_head: self.arch.top_k,
            shards: self.layers.len() + 1,
            tensors: shards.clone().map(|s| s.keys().count()).sum(),
            tensor_bytes: shards.map(|s| s.payload).sum(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn codebook_validation_requires_all_relative_scales() -> Result<()> {
        use std::io::Write;
        for groups in [1usize, 2] {
            let mut file = tempfile::NamedTempFile::new()?;
            let length = 104 + 2 * groups;
            let header = serde_json::to_vec(&serde_json::json!({
                "w.weight":{"dtype":"I8","shape":[1,2,16],"data_offsets":[0,32]},
                "w.weight_s_channel":{"dtype":"F32","shape":[1,2],"data_offsets":[32,40]},
                "w.weight_codebook":{"dtype":"F32","shape":[16],"data_offsets":[40,104]},
                "w.weight_s_rel":{"dtype":"F8_E4M3","shape":[1,2,groups],"data_offsets":[104,length]}
            }))?;
            file.write_all(&(header.len() as u64).to_le_bytes())?;
            file.write_all(&header)?;
            file.write_all(&vec![0u8; length])?;
            let shard = Shard::open(file.path())?;
            let result = Encoding::Codebook.validate_matrix(&shard, "w", &[1, 2, 32]);
            if groups == 2 {
                result?;
            } else {
                assert!(result.unwrap_err().to_string().contains("w.weight_s_rel"));
            }
        }
        Ok(())
    }

    #[test]
    fn refuses_index_traversal() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for filename in [
            "../leak.safetensors",
            "/etc/secret.safetensors",
            r"..\oops.safetensors",
            "bad.bin",
        ] {
            fs::write(
                dir.path().join("model.safetensors.index.json"),
                serde_json::to_vec(&serde_json::json!({"weight_map":{"pre_adapter.x":filename}}))?,
            )?;
            let error = Model::open(dir.path(), MAGI2).err().unwrap();
            assert!(error.to_string().contains("invalid shard filename"));
        }
        Ok(())
    }
}
