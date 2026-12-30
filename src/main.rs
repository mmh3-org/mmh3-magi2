mod clip;
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
mod engine;
mod model;
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
mod run;
mod shard;
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
mod verify;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    version,
    about = "Run MAGI-2 with streamed INT4 ConvRot weights on Apple silicon"
)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Estimate clip geometry and the packed weight budget without opening files.
    Plan {
        #[command(flatten)]
        clip: clip::Request,
        #[arg(long, value_enum, default_value = "signed")]
        encoding: model::Encoding,
    },
    /// Check the 41 local shards and their tensor metadata before inference.
    Check {
        #[arg(long)]
        model: PathBuf,
    },
    /// Query Hugging Face for model sizes. Only --download fetches the weights.
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    Weights(run::Weights),
    /// Denoise prepared video and audio latents with the native Metal sampler.
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    Sample(run::Sample),
    /// Upscale and refine video latents on Metal using the MAGI-2 Preview Refiner.
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    Refine(run::Refine),
    /// Encode a prompt, sample on Metal and decode a video with audio.
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    Generate(run::Generate),
    /// Compare a small native sampler with the pinned CPU reference, offline.
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    Verify {
        /// Also compare one expert from the first routed layer (layer 2).
        #[arg(long)]
        expert_shard: Option<PathBuf>,
        /// Exercise both MP4 paths with full-size sparse transformer shapes.
        #[arg(long)]
        pipeline: bool,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Action::Plan { clip, encoding } => println!(
            "{}",
            serde_json::to_string_pretty(&clip.plan()?.report(encoding)?)?
        ),
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        Action::Weights(args) => args.run()?,
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        Action::Sample(args) => args.run()?,
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        Action::Refine(args) => args.run()?,
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        Action::Generate(args) => args.run()?,
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        Action::Verify {
            expert_shard,
            pipeline,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&verify::run(expert_shard.as_deref(), pipeline)?)?
        ),
        Action::Check { model } => {
            let model = model::Model::open(&model, model::MAGI2)?;
            println!("{}", serde_json::to_string_pretty(&model.report())?);
        }
    }
    Ok(())
}
