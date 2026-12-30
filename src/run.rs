use std::{
    env, fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result, ensure};
use clap::Args;

use crate::{
    clip::{Plan, Request},
    engine,
    model::{Encoding, MAGI2, Model},
};

pub fn python_tool(script: impl AsRef<Path>) -> Command {
    let python = env::var_os("MAGI2_PYTHON").unwrap_or_else(|| "python3".into());
    let tools = env::var_os("MAGI2_TOOLS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("tools"));
    let mut command = Command::new(python);
    command.arg("-B").arg(tools.join(script));
    command
}

#[derive(Args)]
pub struct Weights {
    #[arg(long, value_enum, default_value = "signed")]
    encoding: Encoding,
    /// Directory to inspect or populate.
    #[arg(long)]
    models: PathBuf,
    /// Include the optional first-frame encoder.
    #[arg(long)]
    i2v: bool,
    /// Download the selected weights. The default is a dry run.
    #[arg(long)]
    download: bool,
}

impl Weights {
    fn command(&self, backend: &Path) -> Command {
        let mut cmd = python_tool(backend.join("download.py"));
        cmd.arg("--models-dir").arg(&self.models).args([
            "--format",
            match self.encoding {
                Encoding::Signed => "int4",
                Encoding::Codebook => "w4a8",
            },
            "--text-encoder",
            "bf16",
        ]);
        if self.i2v {
            cmd.arg("--i2v");
        }
        if !self.download {
            cmd.arg("--dry-run");
        }
        cmd
    }

    pub fn run(self) -> Result<()> {
        let backend = env::var_os("MAGI2_BACKEND")
            .context("run via the default flake package to use the model downloader")?;
        let status = self
            .command(&fs::canonicalize(backend)?)
            .status()
            .context("starting the model downloader")?;
        ensure!(
            status.success(),
            "model query or download failed ({status})"
        );
        Ok(())
    }
}

#[derive(Args)]
pub struct Sample {
    #[command(flatten)]
    clip: Request,
    /// Directory containing a signed or codebook ConvRot index and its shards.
    #[arg(long)]
    model: PathBuf,
    /// F32 prompt features, video and audio noise, and optional first frame.
    #[arg(long)]
    input: PathBuf,
    /// New safetensors file for the denoised video and audio.
    #[arg(long)]
    out: PathBuf,
}

fn tile_size(value: &str) -> Result<u32> {
    let pixels = value.parse::<u32>()?;
    ensure!(
        pixels == 0 || (pixels >= 32 && pixels.is_multiple_of(16)),
        "use zero or a multiple of 16 at least 32 pixels wide"
    );
    Ok(pixels)
}

#[derive(Args)]
pub struct Generate {
    #[arg(long, value_enum, default_value = "signed")]
    encoding: Encoding,
    #[command(flatten)]
    clip: Request,
    /// Root directory created by the weights command.
    #[arg(long)]
    models: PathBuf,
    /// UTF-8 file containing the prompt.
    #[arg(long)]
    prompt_file: PathBuf,
    /// Use this image as the initial frame.
    #[arg(long)]
    image: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Video decoder tile width in pixels. Use 128 to reduce memory or 0 for full frames.
    #[arg(long, default_value = "512", value_parser = tile_size)]
    tile_size: u32,
    /// Decode video on the Apple GPU using PyTorch MPS. Pixels can differ from CPU decoding.
    #[arg(long)]
    mps_decode: bool,
    /// Decode Turbo-VAED windows on Metal with FP32 convolutions and normalisation.
    #[arg(long, conflicts_with = "mps_decode")]
    metal_decode: bool,
    /// Encode the prompt on the GPU with PyTorch MPS. The resulting text features can differ.
    #[arg(long)]
    mps_text: bool,
    /// Run the BF16 Qwen projections and causal convolutions on Metal in the pinned CPU reduction order.
    #[arg(long, conflicts_with = "mps_text")]
    metal_text: bool,
    /// Experimental half-resolution sampler and Preview Refiner. Motion and detail can degrade.
    #[arg(long)]
    refine: bool,
    /// Guidance for the Preview Refiner. A scale of 1 skips the negative pass.
    #[arg(long, requires = "refine", default_value_t = 2.0)]
    refine_cfg: f32,
    /// New MP4 file with synchronised audio.
    #[arg(long)]
    out: PathBuf,
    /// Override the pinned ComfyUI-MAGI2Wrapper source directory.
    #[arg(long)]
    backend: Option<PathBuf>,
}

pub(crate) fn private_dir(parent: &Path) -> std::io::Result<tempfile::TempDir> {
    tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o700))
        .prefix(".magi2-")
        .tempdir_in(parent)
}

fn output_dir(path: &Path) -> Result<&Path> {
    match path.symlink_metadata() {
        Ok(_) => anyhow::bail!("{} already exists", path.display()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    Ok(path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new(".")))
}

fn output(path: &Path, suffix: &str) -> Result<tempfile::NamedTempFile> {
    let dir = output_dir(path)?;
    tempfile::Builder::new()
        .prefix(".magi2-")
        .suffix(suffix)
        .tempfile_in(dir)
        .with_context(|| format!("creating a temporary file in {}", dir.display()))
}

fn publish(file: tempfile::NamedTempFile, path: &Path) -> Result<()> {
    ensure!(file.path().metadata()?.len() != 0, "empty output");
    file.persist_noclobber(path)
        .with_context(|| format!("saving {}", path.display()))?;
    Ok(())
}

impl Sample {
    pub fn run(self) -> Result<()> {
        let plan = self.clip.plan()?;
        let mut file = output(&self.out, ".safetensors")?;
        let model = Model::open(&self.model, MAGI2)?;
        engine::sample(&model, &plan, &self.input, &mut file)?;
        publish(file, &self.out)
    }
}

#[derive(Args)]
pub struct Refine {
    /// Directory containing the 3 MAGI-2 Preview Refiner safetensors shards.
    #[arg(long)]
    model: PathBuf,
    /// Input stage-1 latents safetensors (`video` [48, T, H, W] and `audio` [A, 64]).
    #[arg(long)]
    input: PathBuf,
    /// Preview Refiner text features safetensors (`pos` and optional `neg` [L, 5120]).
    #[arg(long)]
    text: PathBuf,
    /// Target output video width in pixels (multiple of 16).
    #[arg(long)]
    width: u32,
    /// Target output video height in pixels (multiple of 16).
    #[arg(long)]
    height: u32,
    /// Target temporal grid length. The default is twice the input length minus one.
    #[arg(long)]
    latent_frames: Option<usize>,
    /// Number of FlowUniPC denoising steps.
    #[arg(long, default_value_t = 5)]
    steps: usize,
    /// Guidance scale. A scale of 1 skips the negative pass.
    #[arg(long, default_value_t = 2.0)]
    cfg: f32,
    /// Random seed for initial Refiner noise mixing.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Window batch size for 3D local attention.
    #[arg(long, default_value_t = 8)]
    batch: usize,
    /// Row tile size for Refiner projections and MLP.
    #[arg(long, default_value_t = 4096)]
    tile: i32,
    /// New safetensors file for the refined video and preserved audio latents.
    #[arg(long)]
    out: PathBuf,
}

impl Refine {
    pub fn run(self) -> Result<()> {
        ensure!(
            self.width >= 32
                && self.height >= 32
                && self.width.is_multiple_of(16)
                && self.height.is_multiple_of(16),
            "width and height must be multiples of 16 and at least 32"
        );
        let src = crate::shard::Shard::open(&self.input)?;
        let &[48, t0, _, _] = src.shape("video")? else {
            anyhow::bail!("expected input video latent [48, T, H, W]");
        };
        let target_grid = [
            match self.latent_frames {
                Some(n) => n,
                None => engine::refiner::temporal_size(t0)?,
            },
            (self.height / 16) as usize,
            (self.width / 16) as usize,
        ];
        let mut file = output(&self.out, ".safetensors")?;
        engine::refiner::refine(
            &engine::refiner::RefineOptions {
                model_dir: &self.model,
                input_latents: &self.input,
                text_features: &self.text,
                target_grid,
                steps: self.steps,
                cfg_scale: self.cfg,
                seed: self.seed,
                batch: self.batch,
                tile: self.tile,
            },
            &mut file,
        )?;
        publish(file, &self.out)
    }
}

impl Generate {
    fn transformer(&self) -> PathBuf {
        self.models.join(match self.encoding {
            Encoding::Signed => "MAGI-2-INT4-ConvRot",
            Encoding::Codebook => "MAGI-2-W4A8-ConvRot",
        })
    }

    fn bridge(&self, phase: &str, out: &Path) -> Result<Command> {
        let backend = self
            .backend
            .clone()
            .or_else(|| env::var_os("MAGI2_BACKEND").map(PathBuf::from))
            .context("run via the media flake package or supply --backend")?;
        let mut cmd = python_tool("bridge.py");
        cmd.arg(phase)
            .arg("--models")
            .arg(&self.models)
            .arg("--audio-stats")
            .arg(self.transformer().join("audio_latent_stats.safetensors"))
            .arg("--backend")
            .arg(backend)
            .arg("--out")
            .arg(out);
        if self.metal_decode {
            cmd.arg("--metal-decode");
        }
        if self.mps_decode {
            cmd.arg("--mps-decode");
        }
        if phase == "prepare" {
            if self.mps_text {
                cmd.arg("--mps-text");
            }
            if self.metal_text {
                cmd.arg("--metal-text");
            }
        }
        Ok(cmd)
    }

    fn sampling_plan(&self) -> Result<(Plan, Option<[usize; 3]>)> {
        self.clip.validate_geometry()?;
        let mut sampler = self.clip.clone();
        if self.refine {
            ensure!(
                self.refine_cfg.is_finite(),
                "Refiner guidance must be finite"
            );
            sampler.width = (sampler.width / 32).max(2) * 16;
            sampler.height = (sampler.height / 32).max(2) * 16;
            sampler.fps = 12.5;
        }
        let plan = sampler.plan()?;
        plan.validate_encoding(self.encoding)?;
        let target = if self.refine {
            let [t, h, w] = plan.video_grid;
            let grid = [
                engine::refiner::temporal_size(t)?,
                self.clip.height as usize / 16,
                self.clip.width as usize / 16,
            ];
            engine::refiner::validate_grid(grid)?;
            if grid[1] != 2 * h || grid[2] != 2 * w {
                eprintln!(
                    "The base grid is aligned to 16 pixels. Refining {}x{} to {}x{}.",
                    sampler.width, sampler.height, self.clip.width, self.clip.height
                );
            }
            Some(grid)
        } else {
            None
        };
        Ok((plan, target))
    }

    fn prepare(&self, plan: &Plan, input: &Path, refiner_text: Option<&Path>) -> Result<()> {
        let mut cmd = self.bridge("prepare", input)?;
        let [t, h, w] = plan.video_grid;
        cmd.arg("--require-decoder")
            .arg("--prompt-file")
            .arg(&self.prompt_file)
            .arg("--seed")
            .arg(self.seed.to_string())
            .arg("--width")
            .arg((16 * w).to_string())
            .arg("--height")
            .arg((16 * h).to_string())
            .arg("--frames")
            .arg(t.to_string())
            .arg("--audio-tokens")
            .arg(plan.audio_tokens.to_string());
        if let Some(path) = refiner_text {
            cmd.arg("--refiner-out").arg(path);
            if self.refine_cfg == 1.0 {
                cmd.arg("--refiner-no-neg");
            }
        }
        if let Some(image) = &self.image {
            cmd.arg("--image").arg(image);
        }
        let status = cmd.status().context("starting the prompt encoder")?;
        ensure!(status.success(), "prompt preparation failed ({status})");
        Ok(())
    }

    fn decoder(&self, latents: &Path, out: &Path) -> Result<Command> {
        let mut cmd = self.bridge("decode", out)?;
        cmd.arg("--fps")
            .arg(self.clip.fps.to_string())
            .arg("--tile-size")
            .arg(self.tile_size.to_string())
            .arg("--input")
            .arg(latents);
        if self.refine && self.clip.fps == 12.5 {
            cmd.arg("--decimate-refiner");
        }
        Ok(cmd)
    }

    pub fn run(self) -> Result<()> {
        let (plan, target) = self.sampling_plan()?;
        let folder = private_dir(output_dir(&self.out)?)?;
        let staged = folder.path().join("movie.mp4");
        let tmp = private_dir(&env::temp_dir())?;
        let input = tmp.path().join("conditions.safetensors");
        let latent = tmp.path().join("latents.safetensors");
        let ref_text = tmp.path().join("refiner-text.safetensors");
        let ref_dir = self.models.join("MAGI-2-preview").join("refiner");
        if target.is_some() {
            engine::refiner::check_model(&ref_dir)?;
            eprintln!("Experimental Refiner enabled. Faces and fast motion may lose detail.");
        }
        let dir = self.transformer();
        let model = Model::open(&dir, MAGI2)?;
        ensure!(
            model.encoding == self.encoding,
            "unexpected weight layout in {}",
            dir.display()
        );
        self.prepare(&plan, &input, target.map(|_| ref_text.as_path()))?;
        engine::sample(&model, &plan, &input, &mut fs::File::create_new(&latent)?)?;
        drop(model);
        let latents = if let Some(grid) = target {
            let refined = tmp.path().join("refined.safetensors");
            engine::refiner::refine(
                &engine::refiner::RefineOptions {
                    model_dir: &ref_dir,
                    input_latents: &latent,
                    text_features: &ref_text,
                    target_grid: grid,
                    steps: 5,
                    cfg_scale: self.refine_cfg,
                    seed: self.seed,
                    batch: 8,
                    tile: 4096,
                },
                &mut fs::File::create_new(&refined)?,
            )?;
            refined
        } else {
            latent
        };
        let status = self
            .decoder(&latents, &staged)?
            .status()
            .context("starting the audio and video decoders")?;
        ensure!(status.success(), "decoding failed ({status})");
        ensure!(staged.metadata()?.len() > 0, "empty output");
        fs::hard_link(&staged, &self.out)
            .with_context(|| format!("saving {}", self.out.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn work_directories_are_owner_only() -> Result<()> {
        let parent = tempfile::tempdir()?;
        let dir = private_dir(parent.path())?;
        assert_eq!(
            fs::metadata(dir.path())?.permissions().mode() & 0o777,
            0o700
        );
        Ok(())
    }

    use super::*;
    use std::io::Write;

    #[test]
    fn querying_weights_only_reads_metadata_by_default() {
        use clap::Parser;
        let crate::Action::Weights(args) =
            crate::Cli::parse_from(["magi2", "weights", "--models", "./models"]).command
        else {
            panic!()
        };
        let cmd = args.command(Path::new("/backend"));
        assert!(cmd.get_args().any(|a| a == "--dry-run"));
        assert!(!cmd.get_args().any(|a| a == "--i2v"));
        assert!(cmd.get_args().any(|a| a == "int4"));
        let args = Weights {
            encoding: Encoding::Codebook,
            download: true,
            i2v: true,
            ..args
        };
        let cmd = args.command(Path::new("/backend"));
        assert!(!cmd.get_args().any(|a| a == "--dry-run"));
        assert!(cmd.get_args().any(|a| a == "--i2v"));
        assert!(cmd.get_args().any(|a| a == "w4a8"));
    }

    #[test]
    fn requested_decoder_is_checked_before_sampling_and_used_afterwards() -> Result<()> {
        use clap::Parser;
        let args = [
            "magi2",
            "generate",
            "--models",
            "models",
            "--prompt-file",
            "input",
            "--out",
            "clip.mp4",
            "--backend",
            "backend",
        ];
        let flags = ["--mps-decode", "--metal-decode"];
        assert!(crate::Cli::try_parse_from(args.into_iter().chain(flags)).is_err());
        for flag in [None, Some(flags[0]), Some(flags[1])] {
            let crate::Action::Generate(cmd) =
                crate::Cli::try_parse_from(args.into_iter().chain(flag))?.command
            else {
                panic!()
            };
            for phase in ["prepare", "decode"] {
                let bridge = cmd.bridge(phase, Path::new("result"))?;
                for option in flags {
                    assert_eq!(bridge.get_args().any(|a| a == option), flag == Some(option));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn prompt_kernels_and_decoder_stats_follow_the_selected_model() -> Result<()> {
        let cmd = preview(&["--metal-text", "--encoding", "codebook"]);
        for phase in ["prepare", "decode"] {
            let bridge = cmd.bridge(phase, Path::new("output"))?;
            let args = bridge.get_args().collect::<Vec<_>>();
            assert_eq!(
                args.iter().any(|&arg| arg == "--metal-text"),
                phase == "prepare"
            );
            assert!(args.windows(2).any(|pair| {
                pair[0] == "--audio-stats"
                    && pair[1] == "models/MAGI-2-W4A8-ConvRot/audio_latent_stats.safetensors"
            }));
        }
        Ok(())
    }

    fn preview(args: &[&str]) -> Generate {
        use clap::Parser;
        let base = [
            "magi2",
            "generate",
            "--models",
            "models",
            "--prompt-file",
            "input",
            "--out",
            "clip.mp4",
            "--backend",
            "backend",
            "--refine",
        ];
        let crate::Action::Generate(cmd) =
            crate::Cli::parse_from(base.into_iter().chain(args.iter().copied())).command
        else {
            panic!()
        };
        cmd
    }

    #[test]
    fn preview_preserves_audio_duration_at_both_output_rates() -> Result<()> {
        for fps in ["12.5", "25"] {
            let cmd = preview(&["--fps", fps, "--mps-text"]);
            let (sampler, grid) = cmd.sampling_plan()?;
            assert_eq!(sampler.video_grid, [17, 11, 20]);
            assert_eq!(sampler.frames, 65);
            assert_eq!(sampler.fps, 12.5);
            assert_eq!(sampler.audio_tokens, 224);
            assert_eq!(grid, Some([33, 22, 40]));
            let dec = cmd.decoder(Path::new("latents"), Path::new("movie"))?;
            assert_eq!(
                dec.get_args().any(|a| a == "--decimate-refiner"),
                fps == "12.5"
            );
            assert!(!dec.get_args().any(|a| a == "--mps-text"));
            assert!(
                cmd.bridge("prepare", Path::new("input"))?
                    .get_args()
                    .any(|a| a == "--mps-text")
            );
            let output = 2 + 4 * (grid.unwrap()[0] - 1);
            assert_eq!(output, 2 * sampler.frames);
        }
        Ok(())
    }

    #[test]
    fn preview_rejects_invalid_geometry_and_guidance_before_sampling() {
        for flags in [
            &["--refine-cfg", "NaN"][..],
            &["--refine-cfg", "inf"],
            &["--fps", "50"],
            &["--width", "1280", "--height", "720", "--seconds", "7"],
        ] {
            assert!(preview(flags).sampling_plan().is_err());
        }
    }

    #[test]
    fn decoder_tiles_are_validated_before_sampling() {
        use clap::Parser;
        let args = [
            "magi2",
            "generate",
            "--models",
            "models",
            "--prompt-file",
            "input",
            "--out",
            "clip.mp4",
        ];
        let crate::Action::Generate(cmd) = crate::Cli::parse_from(args).command else {
            panic!()
        };
        assert_eq!(cmd.tile_size, 512);
        for value in ["0", "32", "128", "192", "512"] {
            let crate::Action::Generate(cmd) =
                crate::Cli::parse_from(args.into_iter().chain(["--tile-size", value])).command
            else {
                panic!()
            };
            assert_eq!(cmd.tile_size, value.parse::<u32>().unwrap());
        }
        for value in ["-16", "16", "31", "129"] {
            assert!(
                crate::Cli::try_parse_from(args.into_iter().chain(["--tile-size", value])).is_err()
            );
        }
    }

    #[test]
    fn late_conflicts_preserve_the_other_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("out.mp4");
        let mut temp = output(&out, ".mp4")?;
        temp.write_all(b"new")?;
        fs::write(&out, b"other")?;
        assert!(publish(temp, &out).is_err());
        assert_eq!(fs::read(out)?, b"other");
        assert_eq!(dir.path().read_dir()?.count(), 1);
        Ok(())
    }
}
