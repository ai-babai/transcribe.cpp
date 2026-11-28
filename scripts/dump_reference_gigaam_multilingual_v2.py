#!/usr/bin/env python3
"""Dump the author Torch model's full-context E2E RNN-T stages in CPU F32."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from gigaam.model import GigaAMDualASR
from omegaconf import OmegaConf
from safetensors import safe_open

from dump_reference_gigaam_author import CaptureHook, configure_torch
from lib.ref_dump import write_tensor, write_transcript

AUTHOR_REVISION = "e9bbf2e773eedd217c6f0d3b89b9728c41332b7d"
MODEL_REPO = "ai-sage/GigaAM-Multilingual-v2"
MODEL_REVISION = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"
SOURCE_DIGESTS = {
    "config.json": "a5d0b02874ba2956558a43a230b74faa71ae4dc491c26b68caf4f6c3cc862dda",
    "model.safetensors": "1ea6b24faa308791b02e6916450a63b2a2ff401a7d890e08deaf34fc2acfe869",
    "e2e_tokenizer.model": "3b049685e51a893350452f31613b47f4bd7640857f53facdf32266de82df3c0a",
    "raw_tokenizer.model": "c51fe228b747218891e3facdaeda12957065f4238452c377f38f76d3c2d4c423",
}


def load_model(source: Path) -> GigaAMDualASR:
    # A local directory is accepted only if it contains the pinned bytes.
    for name, expected in SOURCE_DIGESTS.items():
        with (source / name).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"error: {source / name} differs from {MODEL_REPO}@{MODEL_REVISION}")

    cfg = OmegaConf.create(json.loads((source / "config.json").read_text())["cfg"])
    for decoding in cfg.decodings.values():
        decoding.model_path = str(source / decoding.model_path)

    model = GigaAMDualASR(cfg)
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as weights:
        model.load_state_dict(
            {key.removeprefix("model."): weights.get_tensor(key) for key in weights.keys()},
            strict=True,
        )
    return model.eval()


@torch.inference_mode()
def dump_reference(args: argparse.Namespace) -> None:
    configure_torch(args)
    if args.model == MODEL_REPO:
        from lib.hf_source import download_snapshot

        source_dir = download_snapshot(MODEL_REPO, MODEL_REVISION)
    else:
        source_dir = Path(args.model).expanduser().resolve()
    model = load_model(source_dir)
    wav, lengths = model.prepare_wav(str(args.audio))
    mel_hook, subsample_hook = CaptureHook(), CaptureHook()

    # The public forward applies both language FiLM and late fusion. Hook
    # the two earlier stages without duplicating any encoder logic.
    with model.preprocessor.register_forward_hook(mel_hook), \
         model.encoder.encoder_embed.register_forward_hook(subsample_hook):
        encoded, encoded_lengths = model(wav, lengths, language=args.language)

    decoding = model.decodings["e2e"]
    text, tokens, frames = decoding.decode(model.heads["e2e"], encoded, encoded_lengths)[0]

    source = {
        "framework": "author_repo_gigaam",
        "reference_revision": AUTHOR_REVISION,
        "hf_repo": MODEL_REPO,
        "hf_revision": MODEL_REVISION,
        "audio": args.audio.name,
        "language": args.language,
        "device": "cpu",
        "model_dtype": "f32",
        "torch": torch.__version__,
        "torch_threads": args.torch_threads,
        "n_samples": wav.shape[-1],
        "sample_rate": 16000,
    }

    for name, value, stage in (
        ("frontend.mel.out", mel_hook.value, "frontend.mel"),
        ("enc.mel.in", mel_hook.value, "encoder.mel"),
        ("enc.subsample.out", subsample_hook.value, "encoder.subsample"),
        ("enc.out", encoded, "encoder.out"),
        ("rnnt.encoded", encoded.transpose(1, 2), "decoder.rnnt.encoded"),
        ("dec.enc_out", encoded.transpose(1, 2), "decoder.enc_out"),
    ):
        array = value[0].to(torch.float32).contiguous().numpy()
        print(f"  {name}: shape={array.shape}")
        write_tensor(name, array, stage=stage, source=source, out_dir=args.out)

    write_transcript(
        args.out, text, tokens=tokens,
        source={**source, "decoder": "RNNTGreedyDecoding",
                "blank_id": decoding.blank_id, "token_frames": frames},
    )
    print(f"transcript: {text!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("decode", "encoder"), help="Both dump the full pipeline")
    parser.add_argument("--model", default=MODEL_REPO, help="Pinned HF repo or a local snapshot")
    parser.add_argument("--revision", choices=(MODEL_REVISION,), default=MODEL_REVISION)
    parser.add_argument("--audio", type=Path, required=True, help="16 kHz mono WAV")
    parser.add_argument("--language", default="auto", help="Language hint or auto (default)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--torch-threads", type=int, default=1)
    dump_reference(parser.parse_args())


if __name__ == "__main__":
    main()
