"""
RunPod Serverless GPU Worker for OmniVoice (k2-fsa/OmniVoice, Apache-2.0).

Fast Russian & multilingual zero-shot voice cloning (~4-6s on RTX 4090, ~$0.002/video).
Compatible with both Fish-Speech S2 payload keys (text, reference_audio, reference_text)
and native OmniVoice keys (language, num_step, speed, instruct).
"""

from __future__ import annotations

import base64
import io
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import requests
import runpod
import soundfile as sf
import torch

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("USE_HUB_KERNELS", "0")

MODEL_ID = os.environ.get("OMNIVOICE_MODEL_ID", "k2-fsa/OmniVoice")
_MODEL = None


def _patch_sentence_chunker() -> None:
    try:
        import omnivoice.models.omnivoice as ovm
    except ImportError:
        return
    library = getattr(ovm, "chunk_text_punctuation", None)
    if library is None or getattr(library, "by_sentence", False):
        return
    sent_re = re.compile(r"(?<=[.!?…。！？])\s+")

    def by_sentence(text, chunk_len, min_chunk_len=None):
        pieces = []
        for s in sent_re.split(text.strip()):
            if pieces and len(pieces[-1]) + 1 + len(s) <= chunk_len:
                pieces[-1] += " " + s
            else:
                pieces.append(s)
        return [p for c in pieces for p in (library(c, chunk_len, min_chunk_len) if len(c) > 2 * chunk_len else [c])]

    by_sentence.by_sentence = True
    ovm.chunk_text_punctuation = by_sentence


def _get_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    from omnivoice import OmniVoice

    _patch_sentence_chunker()
    t0 = time.time()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev.startswith("cuda") else torch.float32
    print(f"[omnivoice] Loading {MODEL_ID} on {dev} ({dtype})...", flush=True)
    _MODEL = OmniVoice.from_pretrained(MODEL_ID, device_map=dev, dtype=dtype)
    print(f"[omnivoice] Ready in {time.time() - t0:.1f}s (sr={_MODEL.sampling_rate})", flush=True)
    return _MODEL


def _load_ref_mono(raw_bytes: bytes, max_sec: float = 12.0):
    with tempfile.TemporaryDirectory(prefix="ov_ref_") as tmp:
        in_p = Path(tmp) / "ref_in"
        wav_p = Path(tmp) / "ref.wav"
        in_p.write_bytes(raw_bytes)
        subprocess.check_call([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(in_p), "-t", str(max_sec),
            "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le",
            str(wav_p),
        ])
        x, sr = sf.read(str(wav_p), dtype="float32", always_2d=True)
        return x.mean(1), int(sr)


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    inp = job.get("input") or {}

    if inp.get("action") == "health":
        m = _get_model()
        return {"status": "ok", "model": MODEL_ID, "sr": int(m.sampling_rate), "cuda": torch.cuda.is_available()}

    text = str(inp.get("text") or inp.get("prompt") or "").strip()
    if not text:
        return {"error": "Missing required field: text"}

    lang = str(inp.get("language") or inp.get("lang") or "ru").strip().lower()
    steps = max(8, min(48, int(inp.get("num_step") or inp.get("steps") or 24)))
    speed = float(inp.get("speed") or 1.03)
    ref_b64 = inp.get("reference_audio") or inp.get("ref_audio_base64")
    ref_url = inp.get("reference_audio_url") or inp.get("ref_audio_url")
    ref_text = str(inp.get("reference_text") or inp.get("ref_text") or "").strip() or None
    instruct = str(inp.get("instruct") or "").strip() or None

    model = _get_model()
    gen_kw: Dict[str, Any] = {"text": text, "language": lang, "num_step": steps}
    if abs(speed - 1.0) > 1e-3:
        gen_kw["speed"] = speed

    if ref_b64 or ref_url:
        if ref_url:
            r = requests.get(ref_url, timeout=60)
            r.raise_for_status()
            raw_ref = r.content
        else:
            if "," in ref_b64[:80] and ref_b64.startswith("data:"):
                ref_b64 = ref_b64.split(",", 1)[1]
            raw_ref = base64.b64decode(ref_b64)
        wav, sr = _load_ref_mono(raw_ref, max_sec=12.0)
        prompt = model.create_voice_clone_prompt((torch.from_numpy(wav), sr), ref_text=ref_text)
        gen_kw["voice_clone_prompt"] = prompt
    elif instruct:
        gen_kw["instruct"] = instruct

    t_gen = time.time()
    audio = model.generate(**gen_kw)[0]
    audio_np = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    sr_out = int(model.sampling_rate)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    buf = io.BytesIO()
    sf.write(buf, audio_np, sr_out, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()
    dur_s = round(len(audio_np) / sr_out, 2)

    return {
        "status": "ok",
        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
        "format": "wav",
        "sr": sr_out,
        "duration_s": dur_s,
        "gen_s": round(time.time() - t_gen, 2),
        "total_s": round(time.time() - t0, 2),
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
