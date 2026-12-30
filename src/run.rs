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

impl Generate {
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
            .arg("--backend")
            .arg(backend)
            .arg("--out")
            .arg(out);
        if self.mps_decode {
            cmd.arg("--mps-decode");
        }
        Ok(cmd)
    }

    fn prepare(&self, plan: &Plan, input: &Path) -> Result<()> {
        let mut cmd = self.bridge("prepare", input)?;
        cmd.arg("--require-decoder")
            .arg("--prompt-file")
            .arg(&self.prompt_file)
            .arg("--seed")
            .arg(self.seed.to_string())
            .arg("--width")
            .arg(self.clip.width.to_string())
            .arg("--height")
            .arg(self.clip.height.to_string())
            .arg("--frames")
            .arg(plan.video_grid[0].to_string())
            .arg("--audio-tokens")
            .arg(plan.audio_tokens.to_string());
        if let Some(image) = &self.image {
            cmd.arg("--image").arg(image);
        }
        let status = cmd.status().context("starting the prompt encoder")?;
        ensure!(status.success(), "prompt preparation failed ({status})");
        Ok(())
    }

    pub fn run(self) -> Result<()> {
        let plan = self.clip.plan()?;
        let file = output(&self.out, ".mp4")?;
        let model = Model::open(&self.models.join("MAGI-2-INT4-ConvRot"), MAGI2)?;
        let tmp = private_dir(&env::temp_dir())?;
        let input = tmp.path().join("conditions.safetensors");
        let latents = tmp.path().join("latents.safetensors");
        self.prepare(&plan, &input)?;
        engine::sample(&model, &plan, &input, &mut fs::File::create_new(&latents)?)?;
        drop(model);
        let status = self
            .bridge("decode", file.path())?
            .arg("--fps")
            .arg(plan.fps.to_string())
            .arg("--tile-size")
            .arg(self.tile_size.to_string())
            .arg("--input")
            .arg(&latents)
            .status()
            .context("starting the audio and video decoders")?;
        ensure!(status.success(), "decoding failed ({status})");
        publish(file, &self.out)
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
        for enabled in [false, true] {
            let flag = enabled.then_some("--mps-decode");
            let crate::Action::Generate(cmd) =
                crate::Cli::try_parse_from(args.into_iter().chain(flag))?.command
            else {
                panic!()
            };
            for phase in ["prepare", "decode"] {
                let bridge = cmd.bridge(phase, Path::new("result"))?;
                assert_eq!(bridge.get_args().any(|a| a == "--mps-decode"), enabled);
            }
        }
        Ok(())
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
