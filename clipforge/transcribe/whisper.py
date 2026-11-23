"""Local transcription with faster-whisper: word timestamps, VAD on.

Only the candidate windows (+ margin) are transcribed, to save compute. Device and
precision are chosen from settings: CUDA (int8_float16) when available, CPU int8 otherwise.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from clipforge.config import Settings
from clipforge.models import Word


PUNCTUATION_PROMPT = {
    "en": "Hey guys, welcome back. Today, we're playing GTA. Let's go, right?",
    "fr": "Salut tout le monde, bienvenue. Aujourd'hui, on joue à GTA. C'est parti, d'accord ?",
}
TRANSCRIBER_VERSION = "v3"  # bump to invalidate cached transcripts when settings change


def merge_subwords(words: list[Word]) -> list[Word]:
    """Whisper splits French elisions ("C" + "'est"): a token without a leading space
    continues the previous word. Merging keeps captions and cuts on real words."""
    out: list[Word] = []
    for w in words:
        if out and not w.text.startswith(" "):
            p = out[-1]
            out[-1] = Word(text=p.text + w.text, start=p.start, end=w.end,
                           probability=min(p.probability, w.probability))
        else:
            out.append(w)
    return out


def _add_cuda_dll_dirs() -> None:
    """On Windows, pip's nvidia-* wheels ship cuBLAS/cuDNN DLLs that are not on the DLL path."""
    if sys.platform != "win32":
        return
    try:
        import nvidia  # type: ignore
    except ImportError:
        return
    for base in nvidia.__path__:
        for sub in Path(base).glob("*/bin"):
            os.add_dll_directory(str(sub))
            os.environ["PATH"] = str(sub) + os.pathsep + os.environ["PATH"]


def _device_and_type(settings: Settings) -> tuple[str, str]:
    import ctranslate2

    device = settings.whisper_device
    if device == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    compute = settings.whisper_compute_type
    if compute == "auto":
        compute = "int8_float16" if device == "cuda" else "int8"
    return device, compute


@lru_cache(maxsize=2)
def _model(name: str, device: str, compute: str):
    _add_cuda_dll_dirs()
    from faster_whisper import WhisperModel

    return WhisperModel(name, device=device, compute_type=compute)


def load_model(settings: Settings):
    device, compute = _device_and_type(settings)
    try:
        return _model(settings.whisper_model, device, compute)
    except Exception:
        if device != "cuda":
            raise
        # CUDA libs missing or GPU unusable: fall back to CPU rather than fail the job.
        return _model(settings.whisper_model, "cpu", "int8")


def transcribe_segment(
    samples: np.ndarray,
    sr: int,
    start: float,
    end: float,
    language: str,
    settings: Settings,
) -> list[Word]:
    """Transcribe samples[start:end] (seconds) and return words on the source timeline."""
    a, b = max(0, int(start * sr)), min(len(samples), int(end * sr))
    chunk = samples[a:b]
    if sr != 16000:
        raise ValueError("faster-whisper attend de l'audio 16 kHz")
    model = load_model(settings)
    segments, _ = model.transcribe(
        chunk,
        language=language,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        beam_size=5,
        # Without context, large-v3 often drops punctuation and capitals after the first
        # segment; punctuation is what the sentence-boundary cuts rely on.
        condition_on_previous_text=True,
        initial_prompt=PUNCTUATION_PROMPT.get(language),
        # Game music / cutscenes: skip segments where whisper invents words over long silences.
        hallucination_silence_threshold=2.0,
    )
    offset = a / sr
    words: list[Word] = []
    for seg in segments:
        for w in seg.words or []:
            words.append(
                Word(
                    text=w.word,
                    start=round(w.start + offset, 3),
                    end=round(w.end + offset, 3),
                    probability=round(w.probability, 3),
                )
            )
    return words
