"""Final render: pieces concatenated (cold open, dead space removed), 9:16 layout,
burned-in ASS captions, optional bounce/flash/wink intro, clean audio, H.264/AAC 30 fps.

Audio chain (per clip):
- 30 ms fades at every cut (no click), 0.12 s fade-in at the start, 0.35 s fade-out at the end;
- high-pass at 70 Hz (rumble, desk knocks);
- two-pass loudnorm: pass 1 measures the assembled audio, pass 2 applies a LINEAR gain
  to -14 LUFS / -1.5 dBTP. One-pass loudnorm is dynamic and makes game audio "pump"
  between sentences;
- wink sound mixed on top at t=0, then a limiter so the sum never clips.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from clipforge import ffmpeg
from clipforge.edit import intro as intro_mod
from clipforge.edit.layout import filter_graph
from clipforge.streamers import BBox

CUT_FADE_S = 0.03


def _pieces_graph(pieces: list[tuple[float, float]], seek: float, with_video: bool) -> list[str]:
    k = len(pieces)
    parts = [f"[0:a]asplit={k}" + "".join(f"[as{i}]" for i in range(k))]
    if with_video:
        parts.insert(0, f"[0:v]split={k}" + "".join(f"[vs{i}]" for i in range(k)))
    total = sum(b - a for a, b in pieces)
    for i, (a, b) in enumerate(pieces):
        a, b = a - seek, b - seek
        d = b - a
        if with_video:
            parts.append(f"[vs{i}]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[vt{i}]")
        fade_in = 0.12 if i == 0 else CUT_FADE_S
        fade_out = 0.35 if i == k - 1 and total > 3 else CUT_FADE_S
        parts.append(
            f"[as{i}]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:d={fade_in},afade=t=out:st={max(0.0, d - fade_out):.3f}:d={fade_out}[at{i}]"
        )
    if with_video:
        parts.append("".join(f"[vt{i}][at{i}]" for i in range(k)) + f"concat=n={k}:v=1:a=1[cv][ca0]")
    else:
        parts.append("".join(f"[at{i}]" for i in range(k)) + f"concat=n={k}:v=0:a=1[ca0]")
    parts.append("[ca0]highpass=f=70,aresample=48000[ca]")
    return parts


def measure_loudness(source: Path, pieces: list[tuple[float, float]], seek: float, until: float,
                     target_i: float, target_tp: float = -1.5, target_lra: float = 11.0) -> dict | None:
    """Loudnorm pass 1 on the assembled audio. None if the measure fails."""
    graph = ";".join(_pieces_graph(pieces, seek, with_video=False)
                     + [f"[ca]loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json[m]"])
    cmd = [ffmpeg._bin("ffmpeg"), "-hide_banner", "-nostats", "-ss", f"{seek:.3f}", "-to", f"{until:.3f}",
           "-i", str(source), "-filter_complex", graph, "-map", "[m]", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    m = re.search(r"\{\s*\"input_i\".*?\}", err, re.S)
    if not m:
        return None
    data = json.loads(m.group(0))
    try:
        if float(data["input_i"]) < -70:  # silence: nothing to normalise
            return None
    except (KeyError, ValueError):
        return None
    return data


def loudnorm_filter(measured: dict | None, target_i: float, target_tp: float = -1.5, target_lra: float = 11.0) -> str:
    if measured is None:
        return f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"
    return (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:linear=true"
        f":measured_I={measured['input_i']}:measured_TP={measured['input_tp']}"
        f":measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}"
        f":offset={measured['target_offset']}"
    )


def render_pieces(
    source: Path,
    pieces: list[tuple[float, float]],
    out_path: Path,
    ass_path: Path | None = None,
    layout: str = "fit",
    fps: int = 30,
    crf: int = 20,
    loudness_i: float = -14.0,
    facecam: BBox | None = None,
    intro: bool = False,
    wink_path: Path | None = None,
    wink_gain_db: float = -4.0,
) -> Path:
    """`pieces`: (start, end) on the source file timeline, in playback order."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seek = max(0.0, min(a for a, _ in pieces) - 1.0)
    until = max(b for _, b in pieces) + 0.5
    parts = _pieces_graph(pieces, seek, with_video=True)

    graph = filter_graph(layout, fps, facecam=facecam, src_size=ffmpeg.video_size(source)).replace("[0:v]", "[cv]", 1)
    if ass_path is not None:
        # Relative path (cwd = clip folder): avoids Windows drive-letter escaping in filters.
        graph = graph.replace("[v]", "[vl]", 1) + f";[vl]ass={ass_path.name}[v]"
    if intro:
        graph = graph.replace("[v]", "[vi]") + f";[vi]{intro_mod.bounce_flash_filter()}[v]"
    parts.append(graph)

    measured = measure_loudness(source, pieces, seek, until, loudness_i)
    parts.append(f"[ca]{loudnorm_filter(measured, loudness_i)},aresample=48000[an]")
    inputs = ["-ss", f"{seek:.3f}", "-to", f"{until:.3f}", "-i", str(source.resolve())]
    if intro and wink_path is not None:
        inputs += ["-i", str(wink_path.resolve())]
        parts.append(f"[1:a]volume={wink_gain_db}dB,aresample=48000[wk]")
        parts.append("[an][wk]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.89:level=false[aout]")
    else:
        parts.append("[an]alimiter=limit=0.89:level=false[aout]")
    args = [
        *inputs,
        "-filter_complex", ";".join(parts),
        "-map", "[v]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        out_path.name,
    ]
    ffmpeg.run(args, cwd=out_path.parent)
    return out_path


def render_clip(
    source: Path,
    start: float,
    end: float,
    out_path: Path,
    ass_path: Path | None = None,
    layout: str = "fit",
    fps: int = 30,
    crf: int = 20,
    loudness_i: float = -14.0,
    facecam: BBox | None = None,
    intro: bool = False,
    wink_path: Path | None = None,
) -> Path:
    """One continuous range (no cuts inside)."""
    return render_pieces(source, [(start, end)], out_path, ass_path, layout, fps, crf, loudness_i, facecam,
                         intro, wink_path)
