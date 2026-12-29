{ inputs, ... }:
{
  perSystem =
    { pkgs, rustToolchain, ... }:
    let
      craneLib = (inputs.crane.mkLib pkgs).overrideToolchain rustToolchain;
      metal = import ./metal.nix { inherit pkgs inputs; };
      media = import ./media.nix { inherit pkgs; };
      common = {
        pname = "mmh3-magi2";
        version = (builtins.fromTOML (builtins.readFile ../Cargo.toml)).package.version;
        src = craneLib.cleanCargoSource ./..;
        nativeBuildInputs = [
          pkgs.cmake
          metal.zsh
        ];
        buildInputs = [ metal.minVersion ];
        dontUseCmakeConfigure = true;
        inherit (metal)
          BINDGEN_EXTRA_CLANG_ARGS
          LIBCLANG_PATH
          CMAKE_TOOLCHAIN_FILE
          CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER
          ;
        preBuild =
          metal.xcode
          + metal.buildEnv
          + ''
            # Cargo fingerprints MLX_RS_METAL_PATH, but Crane relocates the CMake build tree.
            export HOME="$PWD/target/magi2-home"
          '';
        cargoExtraArgs = "--locked --offline";
      };
      cargoArtifacts = craneLib.buildDepsOnly common;
      native = craneLib.buildPackage (
        common
        // {
          inherit cargoArtifacts;
          meta.mainProgram = "magi2";
          postInstall = ''
            install -m 444 target/magi2-home/.mlx/lib/*/mlx.metallib "$out/bin/mlx.metallib"
          '';
        }
      );
      cli =
        env:
        pkgs.writeShellApplication {
          name = "magi2";
          runtimeEnv = {
            inherit (metal) MLX_ENABLE_TF32;
          }
          // env;
          text = ''
            exec ${pkgs.lib.getExe native} "$@"
          '';
        };
    in
    {
      _module.args.rustToolchain =
        (inputs.rust-overlay.lib.mkRustBin { } pkgs).fromRustupToolchainFile
          ../rust-toolchain.toml;
      _module.args.metal = metal;
      _module.args.media = media;
      packages = {
        magi2 = cli { };
        rust-toolchain = rustToolchain;
        verify-routes = pkgs.callPackage ./verify-routes.nix {
          rust-bin = inputs.rust-overlay.lib.mkRustBin { } pkgs;
        };
        default = cli media.env;
      };
      checks.clippy = craneLib.cargoClippy (
        common
        // {
          inherit cargoArtifacts;
          cargoClippyExtraArgs = "--all-targets -- -D warnings";
        }
      );
    };
}
