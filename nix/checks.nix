{
  perSystem =
    {
      config,
      pkgs,
      media,
      ...
    }:
    {
      checks = {
        inherit (config.packages) magi2;
        media = pkgs.runCommand "magi2-media-tests" media.env ''
          export HOME="$TMPDIR"
          "$MAGI2_PYTHON" -B "$MAGI2_TOOLS/test_bridge.py"
          mkdir fixture
          "$MAGI2_PYTHON" -B "$MAGI2_TOOLS/reference.py" fixture
          mkdir codebook
          "$MAGI2_PYTHON" -B "$MAGI2_TOOLS/reference.py" codebook --codebook
          touch "$out"
        '';
      };
    };
}
