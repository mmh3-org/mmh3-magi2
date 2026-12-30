use std::process::{Command, Output};

use serde_json::Value;

fn magi(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_magi2"))
        .args(args)
        .output()
        .unwrap()
}

fn plan(args: &[&str]) -> Value {
    let result = magi(&[&["plan"][..], args].concat());
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).unwrap()
}

#[test]
fn plan_uses_the_published_audio_and_video_grids() {
    let p = plan(&[
        "--width",
        "848",
        "--height",
        "480",
        "--seconds",
        "5",
        "--fps",
        "12.5",
    ]);
    assert_eq!(p["video_grid"], serde_json::json!([17, 30, 53]));
    assert_eq!(p["frames"], 65);
    assert_eq!(p["audio_tokens"], 224);
    assert_eq!(
        p["residual_bytes_without_text"],
        (17 * 30 * 53 + 224) * 4 * 6144 * 2
    );
    assert_eq!(p["packed_expert_batch_bytes"], 16 * 1_591_296);
    assert_eq!(p["max_text_tokens"], 16384);
    assert_eq!(p["steps"], 16);
    assert_eq!(p["transformer_bytes"], 244853249152u64);
    let p = plan(&["--fps", "25", "--seconds", "10"]);
    assert_eq!(p["video_grid"][0], 63);
    assert_eq!(p["frames"], 250);
    assert_eq!(p["audio_tokens"], 431);
    assert_eq!(p["hold_last_frame"], true);
}

#[test]
fn rejects_oversized_residuals_before_prompt_encoding() {
    let near_limit = plan(&[
        "--width",
        "1280",
        "--height",
        "720",
        "--fps",
        "25",
        "--seconds",
        "3.7",
    ]);
    assert_eq!(near_limit["max_text_tokens"], 87381 - (24 * 45 * 80 + 162));
    let result = magi(&[
        "plan",
        "--width",
        "1280",
        "--height",
        "720",
        "--fps",
        "25",
        "--seconds",
        "30",
    ]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("residual tensor size"));
}

#[test]
fn rejects_invalid_geometry_and_unbounded_batches_before_opening_weights() {
    for pair in [
        ["--width", "641"],
        ["--height", "0"],
        ["--seconds", "NaN"],
        ["--seconds", "-1"],
        ["--steps", "0"],
        ["--fps", "24"],
        ["--experts-per-batch", "0"],
        ["--experts-per-batch", "257"],
    ] {
        let result = magi(&["plan", pair[0], pair[1]]);
        assert!(!result.status.success(), "{pair:?}");
        assert!(result.stdout.is_empty());
    }
}

#[test]
fn missing_shards_fail_without_creating_an_output() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_str().unwrap();
    let result = magi(&["check", "--model", root]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("model.safetensors.index.json"));
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn sampling_never_clobbers_an_existing_file_or_starts_an_invalid_job() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_str().unwrap();
    let path = dir.path().join("keep.safetensors");
    std::fs::write(&path, b"keep").unwrap();
    for args in [
        ["sample", "--model", root, "--input", "in.safetensors"],
        ["generate", "--models", root, "--prompt-file", "prompt.txt"],
    ] {
        let result = magi(&[&args[..], &["--out", path.to_str().unwrap()]].concat());
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("already exists"));
        assert_eq!(std::fs::read(&path).unwrap(), b"keep");
        let result = magi(&[&args[..], &["--out", "never-created", "--width", "31"]].concat());
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("multiples of 16"));
    }
}

#[test]
fn fast_is_an_explicit_ten_step_alternative() {
    let base = plan(&[]);
    let quick = plan(&["--fast"]);
    assert_eq!(quick["fast"], true);
    assert!(base.get("fast").is_none());
    assert_eq!(quick["steps"], 10);
    assert_eq!(
        quick["uncached_bytes_for_all_steps"],
        10 * 244_853_249_152u64
    );
    for key in ["frames", "audio_tokens", "video_grid", "experts_per_batch"] {
        assert_eq!(base[key], quick[key]);
    }
    assert_eq!(plan(&["--steps", "10"])["steps"], 10);
    for flag in ["10", "16", "0"] {
        assert!(!magi(&["plan", "--fast", "--steps", flag]).status.success());
    }
}

#[test]
fn reduced_precision_is_independent_of_the_sampler() {
    for args in [&[][..], &["--fast"], &["--step-cache", "0.22"]] {
        assert!(plan(args).get("w4a8").is_none());
    }
    let p = plan(&["--w4a8"]);
    assert_eq!(p["w4a8"], true);
    assert_eq!(p["steps"], 16);
    assert!(p.get("fast").is_none());
}

#[test]
fn original_mlx_experts_are_selectable() {
    let p = plan(&["--mlx-experts"]);
    assert_eq!(p, plan(&["--mlx-experts", "--ram-cache-layers", "0"]));
    assert_eq!(p["mlx_experts"], true);
    assert_eq!(p["steps"], 16);
    assert!(!magi(&["plan", "--mlx-experts", "--w4a8"]).status.success());
    assert!(
        !magi(&["plan", "--mlx-experts", "--ram-cache-layers", "1"])
            .status
            .success()
    );
}

#[test]
fn codebook_scales_are_budgeted_independently_of_activation_quantisation() {
    let normal = plan(&[]);
    let book = plan(&["--encoding", "codebook"]);
    assert_eq!(normal["encoding"], "signed");
    assert_eq!(book["encoding"], "codebook");
    assert_eq!(
        book["packed_expert_batch_bytes"],
        16 * (1_591_296 + 196_608)
    );
    assert_eq!(book["transformer_bytes"], 274_976_763_040_u64);
    assert_eq!(
        book["uncached_bytes_for_all_steps"],
        16 * 274_976_763_040_u64
    );
    assert_eq!(book["frames"], normal["frames"]);
    assert_eq!(book["steps"], 16);
    let comparison = plan(&["--encoding", "codebook", "--mlx-experts"]);
    assert_eq!(comparison["mlx_experts"], true);
    assert_eq!(comparison["encoding"], book["encoding"]);
    assert_eq!(
        comparison["packed_expert_batch_bytes"],
        book["packed_expert_batch_bytes"]
    );
    assert_eq!(comparison["steps"], book["steps"]);
    for incompatible in [&["--w4a8"][..], &["--ram-cache-layers", "1"]] {
        let cmd = [&["plan", "--encoding", "codebook"][..], incompatible].concat();
        assert!(!magi(&cmd).status.success());
    }
}
