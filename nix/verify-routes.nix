{
  fetchurl,
  jq,
  lib,
  runCommand,
  rust-bin,
  unzip,
}:
let
  version = "0.2026.12.20.7c69201";
  rust = rust-bin.stable."1.100.1".minimal;
  archive = fetchurl {
    url = "https://github.com/verus-lang/verus/releases/download/release/${version}/verus-${version}-arm64-macos.zip";
    hash = "sha256-K00XNpyOjhnSBFXNqKwFdoXA8HNUg+qWT5n0x7pWYnw=";
  };
  source = lib.fileset.toSource {
    root = ../src/engine;
    fileset = lib.fileset.unions [
      ../src/engine/routes.rs
      ../src/engine/routes
    ];
  };
in
runCommand "magi2-verify-routes"
  {
    nativeBuildInputs = [
      jq
      unzip
    ];
  }
  ''
    unzip -q ${archive}
    cd verus-arm64-macos
    export DYLD_FALLBACK_LIBRARY_PATH=${rust}/lib VERUS_Z3_PATH="$PWD/z3"
    ./rust_verify --sysroot ${rust} --edition=2024 --crate-type=lib --crate-name magi2_routes \
      --no-cheating --time-expanded --output-json --num-threads 1 ${source}/routes.rs > "$out"
    jq -e '
      [."times-ms".smt."smt-run-module-times"[]."function-breakdown"[]
        | select(.success) | .function | ltrimstr("magi2_routes::")] as $verified |
      (["buckets", "dispatch", "group_bounds", "routing_is_lossless", "batch_size_preserves_restore"] - $verified) as $missing |
      if ($missing | length) > 0 then error("Missing proofs \($missing)")
      else ."verification-results" | .success and ."is-verifying-entire-crate" and .errors == 0
      end
    ' "$out"
  ''
