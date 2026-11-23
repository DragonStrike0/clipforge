"""Download a YouTube (or any yt-dlp supported) video, 1080p max, with its info_dict."""

from __future__ import annotations

import json
from pathlib import Path

from clipforge.cache import Job
from clipforge.config import Settings

# Prefer H.264 + AAC (fast to decode and cut); fall back to anything <= 1080p.
FORMAT = (
    "bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/"
    "bv*[height<=1080]+ba/b[height<=1080]/b"
)


def ydl_opts(settings: Settings) -> dict:
    opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        # Only the configured runtime: an unusable default (e.g. a broken deno) would break extraction.
        "js_runtimes": {settings.ytdlp_js_runtime: {"path": None}},
    }
    if settings.ytdlp_cookies:
        opts["cookiefile"] = settings.ytdlp_cookies
    if settings.ytdlp_proxy:
        opts["proxy"] = settings.ytdlp_proxy
    return opts


def fetch_info(job: Job, settings: Settings) -> dict:
    info_path = job.path("info.json")
    if info_path.is_file():
        return json.loads(info_path.read_text(encoding="utf-8"))
    import yt_dlp

    with yt_dlp.YoutubeDL(ydl_opts(settings)) as ydl:
        info = ydl.sanitize_info(ydl.extract_info(job.url, download=False))
    info_path.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    return info


def download(job: Job, settings: Settings) -> Path:
    """Return the local source.mp4, downloading it only once."""
    dst = job.path("source.mp4")
    if job.done("download") and dst.is_file():
        return dst
    import yt_dlp

    opts = ydl_opts(settings) | {
        "format": FORMAT,
        "merge_output_format": "mp4",
        "outtmpl": str(job.dir / "source.%(ext)s"),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([job.url])
    if not dst.is_file():
        raise RuntimeError(f"téléchargement terminé mais {dst} absent")
    job.mark("download", path=dst.name)
    return dst
