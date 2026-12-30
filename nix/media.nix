{ pkgs }:

let
  ffmpeg = pkgs.ffmpeg-headless;

  wheel = url: sha256: pkgs.fetchurl { inherit url sha256; };

  python3 = pkgs.python3.override {
    self = python3;
    # The backend is tested against transformers 5.17.0, which needs huggingface-hub 1.x.
    # tokenizers is a wheel too, as rebuilding it against that hub would compile it from source.
    packageOverrides = final: prev: {
      huggingface-hub = final.buildPythonPackage {
        pname = "huggingface-hub";
        version = "1.33.0";
        format = "wheel";
        src = wheel "https://files.pythonhosted.org/packages/fc/16/963096d224b80909432dc16561a615fd33d2d13beef3ce4c63fa25e40867/huggingface_hub-1.33.0-py3-none-any.whl" "04e434b06e100eddbce9a6e817d72693a7884b10a79bd67ab48080d5c07eb899";
        dependencies = with final; [
          click
          filelock
          fsspec
          hf-xet
          httpx
          packaging
          pyyaml
          tqdm
          typing-extensions
        ];
        pythonImportsCheck = [ "huggingface_hub" ];
      };

      tokenizers = final.buildPythonPackage {
        pname = "tokenizers";
        version = "0.23.3";
        format = "wheel";
        src = wheel "https://files.pythonhosted.org/packages/b2/72/01e49f032bb346e5aaf06c10c74fe8aeec847173adbadd66eb7c53054bf2/tokenizers-0.23.3-cp310-abi3-macosx_11_0_arm64.whl" "68649e97d5b43c44c031d8d848874a6eecae8f8fe40ea989aa777a5a83aca716";
        dependencies = [ final.huggingface-hub ];
        pythonImportsCheck = [ "tokenizers" ];
      };

      transformers = final.buildPythonPackage {
        pname = "transformers";
        version = "5.17.0";
        format = "wheel";
        src = wheel "https://files.pythonhosted.org/packages/e8/d0/c502b60d684adbd98a8dc7d5bb866842772b816ac4354e4608be240041ae/transformers-5.17.0-py3-none-any.whl" "78ec1ce21579b38dfb83950a0658cd119f87212a2fcfdff478096ce9d6c03801";
        inherit (prev.transformers) dependencies;
        pythonImportsCheck = [ "transformers" ];
      };

      imageio-ffmpeg = prev.imageio-ffmpeg.override { inherit ffmpeg; };
    };
  };

  python = python3.withPackages (
    ps: with ps; [
      einops
      imageio-ffmpeg
      jinja2
      numpy
      pillow
      pydantic
      safetensors
      torch
      transformers
    ]
  );

  backend = pkgs.fetchFromGitHub {
    owner = "mesmerlord";
    repo = "ComfyUI-MAGI2Wrapper";
    rev = "4ce06d8a6962b66ae15bd92aca74572e2e00354a";
    # Cone mode also keeps the top-level files, including the licences and notices.
    sparseCheckout = [ "backend" ];
    hash = "sha256-/OgoZxRnegEe1Brbz8HJNF2Orq0pWJClbX2JctA90L0=";
  };
in
{
  inherit python backend ffmpeg;
  env = {
    MAGI2_PYTHON = "${python}/bin/python3";
    MAGI2_BACKEND = "${backend}";
    MAGI2_TOOLS = "${../tools}";
    MAGI2_REF_TEXT = toString (
      pkgs.fetchurl {
        url = "https://raw.githubusercontent.com/SandAI-org/MAGI-2-preview/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61/inference/model/qwen35.py";
        hash = "sha256-tqPYD53tExEj+jzbSauVR5POFSGiDu5ioddBJm8ooXA=";
      }
    );
    IMAGEIO_FFMPEG_EXE = pkgs.lib.getExe ffmpeg;
  };
}
