"""Convert a WAV with the FT1 checkpoint and a local copy of Seed-VC."""
import argparse
import hashlib
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
FT1_SHA256 = "37186f8309dc33e08d4684119fff5bb053f480178ab11e5dbbd151a1dda7cbdd"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_wav(path, waveform, sample_rate):
    """Seed-VC emits a channel-first tensor. SoundFile expects sample-first PCM."""
    import soundfile as sf

    sf.write(path, waveform.detach().cpu().numpy().T, int(sample_rate), subtype="PCM_16")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-vc", required=True, type=Path, help="Path to the upstream Seed-VC checkout")
    parser.add_argument("--source", required=True, type=Path, help="Speech to convert")
    parser.add_argument("--target", required=True, type=Path, help="Reference voice WAV")
    parser.add_argument("--output", type=Path, default=Path("converted"), help="Directory for output WAV files")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights" / "ft_model.pth")
    args = parser.parse_args()

    engine = args.seed_vc.resolve() / "inference.py"
    config = ROOT / "config.yml"
    checkpoint = args.checkpoint.resolve()
    source = args.source.resolve()
    target = args.target.resolve()
    output = args.output.resolve()
    for path in (engine, config, checkpoint, source, target):
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    if sha256(checkpoint) != FT1_SHA256:
        parser.error("FT1 checksum mismatch. Download the v1.0.0 release checkpoint again.")

    import torch
    import torchaudio

    os.chdir(engine.parent)
    sys.path.insert(0, str(engine.parent))
    half_precision = torch.cuda.is_available() or torch.backends.mps.is_available()
    arguments = [
        str(engine), "--source", str(source), "--target", str(target),
        "--output", str(output), "--checkpoint", str(checkpoint), "--config", str(config),
        "--diffusion-steps", "10", "--inference-cfg-rate", "0.7",
        "--f0-condition", "False", "--fp16", str(half_precision),
    ]
    # Upstream writes one WAV through torchaudio.save. Use SoundFile across
    # torchaudio versions, including installations without the TorchCodec backend.
    with patch.object(sys, "argv", arguments), patch.object(torchaudio, "save", write_wav):
        runpy.run_path(str(engine), run_name="__main__")


if __name__ == "__main__":
    main()
