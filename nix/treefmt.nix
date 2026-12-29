{
  perSystem = { rustToolchain, ... }: {
    treefmt = {
      projectRootFile = "flake.nix";
      programs = {
        nixfmt.enable = true;
        deadnix.enable = true;
        statix.enable = true;
        rustfmt = {
          enable = true;
          edition = "2024";
          package = rustToolchain;
        };
        ruff-format.enable = true;
        typos = {
          enable = true;
          autoFix = false;
          configFile = "./typos.toml";
        };
      };
      settings.global.excludes = [
        "flake.lock"
        "Cargo.lock"
        "NOTICE"
        "licences/*"
      ];
    };
  };
}
