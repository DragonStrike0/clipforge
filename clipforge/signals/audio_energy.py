"""Fallback detector when no external signal exists: loudness peaks.

Loudness (RMS in dB) is computed per second, normalised against the whole video
(z-score), smoothed, and the local maxima above a threshold become windows. Laughter,
raised voice and emphatic delivery show up here; it is a weak signal on calm talks.
"""

from __future__ import annotations

import numpy as np

from clipforge.models import Window

SOURCE = "audio_energy"


def loudness_per_second(samples: np.ndarray, sr: int) -> np.ndarray:
    n = len(samples) // sr
    if n == 0:
        return np.zeros(0)
    frames = samples[: n * sr].reshape(n, sr)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    return 20 * np.log10(rms)


def detect(
    samples: np.ndarray,
    sr: int,
    smooth_s: int = 5,
    z_threshold: float = 1.0,
    window_s: float = 30.0,
    min_gap_s: float = 20.0,
    max_windows: int = 40,
) -> list[Window]:
    db = loudness_per_second(samples, sr)
    if len(db) < smooth_s * 2:
        return []
    # Silent seconds would drag the baseline down: use only voiced seconds for stats.
    voiced = db[db > np.percentile(db, 20)]
    mu, sigma = float(voiced.mean()), float(voiced.std()) or 1.0
    z = (db - mu) / sigma
    kernel = np.ones(smooth_s) / smooth_s
    zs = np.convolve(z, kernel, mode="same")

    order = np.argsort(-zs)
    picked: list[int] = []
    for i in order:
        if zs[i] < z_threshold or len(picked) >= max_windows:
            break
        if all(abs(i - j) >= min_gap_s for j in picked):
            picked.append(int(i))

    zmax = float(zs[picked[0]]) if picked else 1.0
    half = window_s / 2
    duration = float(len(db))
    return [
        Window(
            start=max(0.0, i - half),
            end=min(duration, i + half),
            score_0_1=float(np.clip(zs[i] / zmax, 0, 1)),
            source=SOURCE,
        )
        for i in sorted(picked)
    ]
