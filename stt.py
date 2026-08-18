"""
stt.py — Whisper that spells your names right.

Two stages, both fed from your own transcripts, neither one training anything:

  BEFORE   a glossary is passed as `initial_prompt`, biasing the decoder
           toward your vocabulary while it decodes.
  AFTER    a correction map does whole-word replacement of mis-hearings
           the bias did not catch.

Plus the Windows CUDA fix that costs most people an evening (see _add_cuda_dlls).

MIT. Requires: faster-whisper. Nothing else.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# large-v3-turbo is the sweet spot: near-large quality, ~2 GB VRAM, low latency.
# On CPU use compute_type="int8" and expect it to be slower but workable.
DEFAULT_MODEL = "large-v3-turbo"
DEFAULT_COMPUTE = "float16"

GLOSSARY_PATH = HERE / "glossary.txt"
CORRECTIONS_PATH = HERE / "corrections.json"


# --------------------------------------------------------------- stage 1: bias

def load_glossary(path: Path | str = GLOSSARY_PATH) -> str:
    """Read the glossary that will be handed to Whisper as `initial_prompt`.

    🔴 Keep this in a FILE, never as a constant in the source.

    We learned that the expensive way: ours started as a hardcoded string and
    within two months it named none of the people actually being spoken about.
    A glossary describes a moving target — a constant cannot. Generate it from
    your transcripts (see build_glossary.py) and regenerate it periodically.
    """
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


# --------------------------------------------------------- stage 2: correction

def load_corrections(path: Path | str = CORRECTIONS_PATH) -> dict[str, str]:
    """Load the deterministic mis-hearing map: {"what whisper writes": "what it is"}."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def apply_corrections(text: str, corrections: dict[str, str] | None = None) -> str:
    r"""Whole-word replacement of known mis-hearings.

    \b-bounded on purpose: without it, a correction for "Ana" would corrupt
    "Analysis". Longest keys are applied first so multi-word entries win over
    the single words inside them.
    """
    if corrections is None:
        corrections = load_corrections()
    for wrong in sorted(corrections, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(wrong)}\b", corrections[wrong], text)
    return text


# ------------------------------------------------------------- the Windows fix

def _add_cuda_dlls() -> list[str]:
    """Put the pip-wheel CUDA DLLs on the Windows DLL search path. No-op elsewhere.

    🔴 This is the part that costs people an evening.

    The `nvidia-*-cu12` wheels drop their DLLs in
    `site-packages/nvidia/<lib>/bin`, which CTranslate2 cannot find on Windows.
    You get "Could not load cudnn_ops64_9.dll" or "Library cublas64_12.dll is
    not found" and no obvious reason why, since the wheel clearly installed.

    `os.add_dll_directory` alone is NOT enough: CTranslate2 lazy-loads
    cublas64_12.dll, whose *transitive* dependencies (cublasLt, nvrtc) resolve
    through the default search order and ignore the added directory. Prepending
    to PATH as well is the sledgehammer that actually works.
    """
    added: list[str] = []
    if os.name != "nt":
        return added
    for pkg in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc"):
        spec = importlib.util.find_spec(pkg)
        if not spec or not spec.submodule_search_locations:
            continue
        binp = Path(list(spec.submodule_search_locations)[0]) / "bin"
        if not binp.is_dir():
            continue
        d = str(binp)
        try:
            os.add_dll_directory(d)
        except OSError:
            pass
        if d not in os.environ.get("PATH", ""):
            os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        added.append(d)
    return added


# ------------------------------------------------------------------------ main

def load_model(model: str = DEFAULT_MODEL, device: str = "cuda",
               compute_type: str = DEFAULT_COMPUTE):
    _add_cuda_dlls()
    from faster_whisper import WhisperModel
    return WhisperModel(model, device=device, compute_type=compute_type)


def transcribe(audio, language: str | None = None, model=None,
               glossary: str | None = None,
               corrections: dict[str, str] | None = None, **kw) -> str:
    """Transcribe with both stages applied.

    `audio` is anything faster-whisper accepts: a path, a file object, or a
    numpy float32 array at 16 kHz.

    `language` is an ISO code ("cs", "de", "pl"). Leaving it None lets Whisper
    auto-detect, which is what you want if you code-switch mid-sentence.
    """
    model = model or load_model()
    prompt = load_glossary() if glossary is None else glossary
    segments, _info = model.transcribe(
        audio, language=language, initial_prompt=prompt or None, **kw)
    text = "".join(s.text for s in segments).strip()
    return apply_corrections(text, corrections)


def _smoke_test() -> None:
    """Prove the CUDA path runs. Transcribes one second of silence."""
    import time
    import numpy as np

    print(f"[stt] DLL dirs registered: {_add_cuda_dlls() or 'none (not Windows)'}")
    g = load_glossary()
    print(f"[stt] glossary: {len(g)} chars"
          f"{' — EMPTY, see build_glossary.py' if not g else ''}")
    print(f"[stt] corrections: {len(load_corrections())} entries")
    print(f"[stt] loading {DEFAULT_MODEL} (first run downloads ~1.5 GB)...")

    t0 = time.time()
    m = load_model()
    print(f"[stt] model loaded in {time.time() - t0:.1f}s")

    t1 = time.time()
    out = transcribe(np.zeros(16000, dtype=np.float32), model=m)
    print(f"[stt] transcribe(1s silence) ran in {time.time() - t1:.2f}s")
    print(f"[stt] OK — output {out!r} (silence should be empty or near-empty)")


if __name__ == "__main__":
    _smoke_test()
