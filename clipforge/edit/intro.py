"""Eye-catching intro: the first frames bounce in from a white flash, with a short
"wink" sparkle sound.

The sound is synthesised here (two rising chirps with a fast decay plus a soft high
shimmer): no sample file, no licence question.
"""

from __future__ import annotations

from pathlib import Path

from clipforge import ffmpeg

WINK_DURATION_S = 0.45


def bounce_flash_filter(width: int = 1080, height: int = 1920, amp: float = 0.18, decay: float = 7.0,
                        freq: float = 14.0, flash_s: float = 0.25) -> str:
    """Filter chain (no labels) for a frame already at width x height.

    Zoom factor 1 + amp * e^(-decay t) * |cos(freq t)|: starts zoomed in, bounces a few
    times and settles within ~0.6 s; the frame is always >= the canvas, so no border.
    Then a fade from white over `flash_s`."""
    zoom = f"(1+{amp}*exp(-{decay}*t)*abs(cos({freq}*t)))"
    return (
        f"scale=w='trunc({width}*{zoom}/2)*2':h=-2:eval=frame,"
        f"crop={width}:{height},"
        f"fade=t=in:st=0:d={flash_s}:color=white"
    )


WINK_EXPR = (
    # chirp 1: 1700 -> ~3300 Hz, chirp 2 (starts at 70 ms): 2600 -> ~5000 Hz, shimmer at 6.4 kHz
    "0.55*sin(2*PI*(1700*t+4000*t*t))*exp(-22*t)"
    "+0.40*gte(t,0.07)*sin(2*PI*(2600*(t-0.07)+6000*(t-0.07)*(t-0.07)))*exp(-26*(t-0.07))"
    "+0.10*sin(2*PI*6400*t)*exp(-12*t)"
)


def wink_sound(cache_dir: Path) -> Path:
    """Stereo 48 kHz WAV of the wink, generated once."""
    dst = cache_dir / "wink.wav"
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg.run([
        "-f", "lavfi", "-i", f"aevalsrc='{WINK_EXPR}':s=48000:d={WINK_DURATION_S}",
        "-af", "afade=t=out:st=0.3:d=0.15,highpass=f=900,volume=0.9",
        "-ac", "2", "-c:a", "pcm_s16le", str(dst),
    ])
    return dst
