{ lib, ... }:
{
  perSystem =
    { config, pkgs, ... }:
    let
      treefmt = lib.getExe config.treefmt.build.wrapper;
    in
    {
      repo-hooks = {
        package = pkgs.hk;
        check.enable = false;
        settings.hooks.pre-commit.steps = {
          treefmt = {
            glob = "**/*";
            check = "${treefmt} --fail-on-change --no-cache {{files}}";
          };
          gitleaks.check = "${lib.getExe pkgs.gitleaks} protect --staged";
        };
      };
    };
}
