"""Thin wrappers around ffmpeg / ffprobe binaries."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


class FFmpegError(RuntimeError):
    pass


def _bin(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise FFmpegError(f"{name} introuvable dans le PATH")
    return found


def run(args: list[str], cwd: Path | None = None) -> None:
    cmd = [_bin("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise FFmpegError(f"ffmpeg a échoué ({proc.returncode}): {proc.stderr.strip()[-2000:]}")


def probe(path: Path) -> dict:
    cmd = [_bin("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return json.loads(out)


def video_size(path: Path) -> tuple[int, int]:
    for s in probe(path)["streams"]:
        if s.get("codec_type") == "video":
            return int(s["width"]), int(s["height"])
    raise FFmpegError(f"pas de flux vidéo dans {path}")


def duration(path: Path) -> float:
    return float(probe(path)["format"]["duration"])


def extract_audio(src: Path, dst: Path, sr: int = 16000) -> Path:
    """Mono 16-bit PCM WAV, the format both whisper and the energy detector use."""
    run(["-i", str(src), "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)])
    return dst


def frame_jpeg(path: Path, t: float, width: int = 768, quality: int = 5) -> bytes:
    """One frame at `t` seconds (file timeline) as JPEG bytes."""
    cmd = [_bin("ffmpeg"), "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(path),
           "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", str(quality), "-f", "image2pipe", "-vcodec", "mjpeg", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise FFmpegError(f"image à {t:.1f} s introuvable : {proc.stderr.decode(errors='replace')[-300:]}")
    return proc.stdout


def silences(path: Path, start: float, end: float, noise_db: float = -35.0, min_s: float = 0.3) -> list[tuple[float, float]]:
    """Silent ranges inside [start, end] of `path` (times on the file's timeline)."""
    import re

    cmd = [_bin("ffmpeg"), "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(path),
           "-vn", "-af", f"silencedetect=n={noise_db}dB:d={min_s}", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: (-?[\d.]+)", err)]
    out = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else end - start
        out.append((start + max(0.0, s), start + e))
    return out


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0, sr
