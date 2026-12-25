"""Standalone RTX 4050 (6 GB VRAM) 5-stem separation worker process.

Exits after writing float32 .npy stems so CUDA VRAM is 100% released before
the next stage (V32 skeleton inference) starts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np


ALL_STEMS = ("vocals", "drums", "piano", "guitar", "other", "bass")
TARGET_SR = 22050


def _resample_mono(samples: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    from scipy.signal import resample_poly
    import math

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1 if arr.shape[1] <= 8 else 0)
    if orig_sr == target_sr or arr.size == 0:
        return arr.astype(np.float32, copy=False)
    g = math.gcd(int(orig_sr), int(target_sr))
    return resample_poly(arr, target_sr // g, orig_sr // g).astype(np.float32)


def _read_audio_file(path: Path) -> tuple[np.ndarray, int]:
    from scipy.io import wavfile

    sr, data = wavfile.read(str(path))
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        data = data.astype(np.float32) / float(max(abs(info.min), info.max))
    return data.astype(np.float32, copy=False), int(sr)


def _run_bs_roformer_sw(input_path: Path, tmp_dir: Path, model_path: Path | None, fp16: bool) -> tuple[dict[str, np.ndarray], dict]:
    from audio_separator.separator import Separator as AudioSeparator

    sep = AudioSeparator(output_dir=str(tmp_dir), output_format="WAV", use_autocast=bool(fp16))
    model_name = str(model_path) if model_path is not None else "BS-Roformer-SW.ckpt"
    sep.load_model(model_filename=model_name)
    output_files = sep.separate(str(input_path))
    stems: dict[str, np.ndarray] = {}
    for raw_name in output_files:
        p = Path(raw_name)
        if not p.is_file():
            p = tmp_dir / p.name
        lower = p.stem.casefold()
        for stem in ALL_STEMS:
            if f"({stem})" in lower or lower.endswith(f"_{stem}") or stem in lower:
                data, sr = _read_audio_file(p)
                stems[stem] = _resample_mono(data, sr, TARGET_SR)
                break
    return stems, {"engine": "bs_roformer_sw", "model": model_name, "fp16": bool(fp16)}


def _run_htdemucs_6s(input_path: Path, device: str, fp16: bool) -> tuple[dict[str, np.ndarray], dict]:
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model("htdemucs_6s")
    model.to(device)
    model.eval()
    wav, sr = torchaudio.load(str(input_path))
    if sr != model.samplerate:
        wav = torchaudio.functional.resample(wav, sr, model.samplerate)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda" and fp16)):
            sources = apply_model(model, wav.unsqueeze(0).to(device), split=True, overlap=0.25)[0]
    sources_np = sources.float().cpu().numpy()
    stems: dict[str, np.ndarray] = {}
    for idx, name in enumerate(model.sources):
        if name in ALL_STEMS:
            stems[name] = _resample_mono(sources_np[idx].mean(axis=0), int(model.samplerate), TARGET_SR)
    if device == "cuda":
        del sources, model
        torch.cuda.empty_cache()
    return stems, {"engine": "htdemucs_6s", "device": device, "fp16": bool(fp16)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, choices=("bs_roformer_sw", "htdemucs_6s"))
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ml-sep-") as tmp:
        if args.engine == "bs_roformer_sw":
            stems, info = _run_bs_roformer_sw(
                input_path, Path(tmp), Path(args.model) if args.model else None, args.fp16,
            )
        else:
            stems, info = _run_htdemucs_6s(input_path, args.device, args.fp16)

    for name, arr in stems.items():
        np.save(output_dir / f"{name}.npy", np.asarray(arr, dtype=np.float32), allow_pickle=False)
    manifest = {
        "sample_rate": TARGET_SR,
        "stems": sorted(stems),
        **info,
    }
    (output_dir / "worker_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
