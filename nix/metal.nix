{ pkgs, inputs }:
let
  unpack =
    name: url: hash:
    pkgs.runCommand name
      {
        src = pkgs.fetchurl { inherit url hash; };
        nativeBuildInputs = [ pkgs.unzip ];
      }
      ''
        unpackPhase
        mv "$sourceRoot" "$out"
      '';
  metalCpp =
    unpack "metal-cpp" "https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip"
      "sha256-TfPAeLmq3LUWIS6csDAEy8XOmj6cBo+jFE0CHbWFo6Q=";
  json =
    unpack "nlohmann-json" "https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz"
      "sha256-1sZaymse1o56GC9HVyV7EHrkAwMnYO1u8SHJ1V6BdX0=";
  # The Nix build user cannot resolve the login user's Metal component through xcrun.
  xcrun = pkgs.writeShellScriptBin "xcrun" ''
    if [[ "$1" == -sdk && "$2" == macosx && "$3" == metal ]]; then
      matches=(/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/usr/bin/metal)
      if [[ ''${#matches[@]} == 1 && -x "''${matches[0]}" ]]; then
        shift 3
        exec "''${matches[0]}" "$@"
      fi
    fi
    exec /usr/bin/xcrun "$@"
  '';
in
{
  CMAKE_TOOLCHAIN_FILE = pkgs.writeText "mlx-dependencies.cmake" ''
    set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "")
    set(FETCHCONTENT_SOURCE_DIR_MLX "${inputs.mlx}" CACHE PATH "")
    set(FETCHCONTENT_SOURCE_DIR_GGUFLIB "${inputs.gguflib}" CACHE PATH "")
    set(FETCHCONTENT_SOURCE_DIR_FMT "${inputs.fmt}" CACHE PATH "")
    set(FETCHCONTENT_SOURCE_DIR_METAL_CPP "${metalCpp}" CACHE PATH "")
    set(FETCHCONTENT_SOURCE_DIR_JSON "${json}" CACHE PATH "")
    set(MLX_C_BUILD_EXAMPLES OFF CACHE BOOL "")
  '';
  minVersion = pkgs.darwinMinVersionHook "26.2";
  # The final projections need full FP32 precision even on GPUs with faster TF32.
  MLX_ENABLE_TF32 = "0";
  # MLX uses zsh -c to detect Metal 4. Startup files can hide the selected compiler.
  zsh = pkgs.writeShellScriptBin "zsh" ''
    exec ${pkgs.lib.getExe pkgs.zsh} -f "$@"
  '';
  CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER = "/usr/bin/cc";
  # Xcode headers are always newer than the timestamps in Crane's archives.
  LIBCLANG_PATH = "${pkgs.lib.getLib pkgs.llvmPackages.libclang}/lib";
  BINDGEN_EXTRA_CLANG_ARGS = "-isysroot ${pkgs.apple-sdk_27.sdkroot} -resource-dir=${pkgs.stdenv.cc}/resource-root";
  buildEnv = ''
    export PATH="${xcrun}/bin:$PATH"
    export CLANG_MODULE_CACHE_PATH="$TMPDIR/clang-modules"
  '';
  xcode = ''
    unset SDKROOT DEVELOPER_DIR
    export DEVELOPER_DIR="$(/usr/bin/xcode-select -p)"
    export SDKROOT="$(/usr/bin/xcrun --sdk macosx --show-sdk-path)"
    export PATH="$PATH:/usr/bin"
  '';
}
