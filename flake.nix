{
  description = "MAGI-2 inference on Apple silicon";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-parts.url = "github:hercules-ci/flake-parts";
    crane.url = "github:ipetkov/crane";
    repo-hooks.url = "github:x-ryoppippi/repo-hooks.nix";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    mlx = {
      url = "github:ml-explore/mlx/v0.32.2";
      flake = false;
    };
    gguflib = {
      url = "github:antirez/gguf-tools/8fa6eb65236618e28fd7710a0fba565f7faa1848";
      flake = false;
    };
    fmt = {
      url = "github:fmtlib/fmt/12.1.0";
      flake = false;
    };
  };

  outputs =
    inputs@{ flake-parts, ... }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [ "aarch64-darwin" ];
      imports = [
        inputs.treefmt-nix.flakeModule
        inputs.repo-hooks.flakeModules.default
        ./nix/packages.nix
        ./nix/dev-shell.nix
        ./nix/treefmt.nix
        ./nix/checks.nix
        ./nix/repo-hooks.nix
      ];
    };
}
