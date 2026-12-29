{
  perSystem =
    {
      config,
      pkgs,
      rustToolchain,
      metal,
      media,
      ...
    }:
    let
      common = {
        buildInputs = [ metal.minVersion ];
        packages = [
          rustToolchain
          pkgs.cmake
          pkgs.typos
          pkgs.gitleaks
          config.treefmt.build.wrapper
          config.repo-hooks.runner
        ];
        inherit (metal)
          MLX_ENABLE_TF32
          BINDGEN_EXTRA_CLANG_ARGS
          LIBCLANG_PATH
          CMAKE_TOOLCHAIN_FILE
          CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER
          ;
        shellHook = metal.xcode + config.repo-hooks.shellHook;
      };
    in
    {
      devShells.default = pkgs.mkShellNoCC common;
      devShells.media = pkgs.mkShellNoCC (common // media.env);
    };
}
