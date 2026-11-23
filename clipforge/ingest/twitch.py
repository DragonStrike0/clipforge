"""Twitch VOD ingest: metadata (Helix), chat (TwitchDownloaderCLI), video segments (yt-dlp).

A Twitch VOD is often 4-35 h long. Signals (clips, chat) need no video, so only the
candidate windows are downloaded, as separate cached segments.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from clipforge.cache import Job
from clipforge.config import PROJECT_ROOT, Settings
from clipforge.ingest.youtube import ydl_opts

VOD_RE = re.compile(r"twitch\.tv/(?:[^/]+/)?videos?/(\d+)")


def vod_id(url: str) -> str | None:
    m = VOD_RE.search(url)
    return m.group(1) if m else None


def twitchdl_binary() -> str | None:
    """TwitchDownloaderCLI: $CLIPFORGE_TWITCHDL, then PATH, then tools/."""
    env = os.environ.get("CLIPFORGE_TWITCHDL")
    if env and Path(env).is_file():
        return env
    for name in ("TwitchDownloaderCLI", "TwitchDownloaderCLI.exe"):
        found = shutil.which(name)
        if found:
            return found
        local = PROJECT_ROOT / "tools" / name
        if local.is_file():
            return str(local)
    return None


def download_chat(job: Job, vod: str) -> Path | None:
    """Chat JSON of the VOD, or None if TwitchDownloaderCLI is not installed."""
    dst = job.path("chat.json")
    if job.done("chat") and dst.is_file():
        return dst
    exe = twitchdl_binary()
    if exe is None:
        return None
    proc = subprocess.run(
        [exe, "chatdownload", "--id", vod, "-o", str(dst), "--collision", "Overwrite"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0 or not dst.is_file():
        raise RuntimeError(f"TwitchDownloaderCLI a échoué : {proc.stderr.strip()[-1000:]}")
    job.mark("chat")
    return dst


class SegmentError(RuntimeError):
    """A VOD segment could not be downloaded; the candidate is skipped, not the job."""


def _valid_segment(path: Path, expected_s: float) -> bool:
    from clipforge import ffmpeg

    if not path.is_file() or path.stat().st_size < 100_000:
        return False
    try:
        return ffmpeg.duration(path) >= 0.8 * expected_s
    except Exception:
        return False


def _kill_tree(pid: int) -> None:
    """Kill a process and every child it started (yt-dlp -> ffmpeg)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
    else:
        import signal

        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def _run_with_deadline(cmd: list[str], timeout_s: float) -> str:
    """Run cmd, kill its whole process tree after timeout_s. Returns the end of stderr.

    stderr goes to a temp file, not a pipe: with a pipe, an orphaned grandchild (the
    ffmpeg yt-dlp started) keeps it open and the parent waits forever, even after the
    timeout killed yt-dlp itself (seen on Windows)."""
    import tempfile

    with tempfile.TemporaryFile() as errf:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errf,
                                start_new_session=os.name != "nt")
        try:
            proc.wait(timeout=timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            _kill_tree(proc.pid)
            proc.wait()
            timed_out = True
        errf.seek(0)
        err = errf.read().decode("utf-8", errors="replace").strip()[-300:]
    return f"délai dépassé ({timeout_s:.0f} s)" if timed_out else err


def download_segment(job: Job, settings: Settings, vod: str, start: float, end: float,
                     timeout_s: float | None = None) -> Path:
    """Download [start, end] of the VOD (1080p max) to segments/<start>-<end>.mp4.

    Runs yt-dlp in a child process with a time limit and checks the result: on a 47 h VOD
    a range far into the stream once ran 22 min and left a 262-byte file."""
    import subprocess
    import sys

    a, b = int(max(0, start)), int(end) + 1
    dst = job.path("segments", f"{a}-{b}.mp4")
    if _valid_segment(dst, b - a):
        return dst
    timeout_s = timeout_s or float(os.environ.get("CLIPFORGE_SEGMENT_TIMEOUT", "300"))
    cmd = [sys.executable, "-m", "yt_dlp", "--quiet", "--no-warnings", "--no-progress",
           "-f", "b[height<=1080]/bv*[height<=1080]+ba/b", "--merge-output-format", "mp4",
           "--download-sections", f"*{a}-{b}", "--force-overwrites", "-o", str(dst)]
    if settings.ytdlp_cookies:
        cmd += ["--cookies", settings.ytdlp_cookies]
    if settings.ytdlp_proxy:
        cmd += ["--proxy", settings.ytdlp_proxy]
    cmd.append(f"https://www.twitch.tv/videos/{vod}")
    err = _run_with_deadline(cmd, timeout_s)
    if not _valid_segment(dst, b - a):
        for leftover in dst.parent.glob(f"{a}-{b}.*"):
            if not leftover.name.endswith(".wav"):
                leftover.unlink(missing_ok=True)
        raise SegmentError(f"segment {a}-{b} non téléchargé : {err or 'fichier vide ou trop court'}")
    return dst


def download_audio(job: Job, settings: Settings, vod: str) -> Path:
    """Whole VOD audio only (fallback signal when there are no clips and no chat)."""
    dst = job.path("vod_audio.m4a")
    if job.done("vod_audio") and dst.is_file():
        return dst
    import yt_dlp

    opts = ydl_opts(settings) | {"format": "Audio_Only/ba/worst", "outtmpl": str(dst.with_suffix(".%(ext)s"))}
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([f"https://www.twitch.tv/videos/{vod}"])
    job.mark("vod_audio")
    return dst
