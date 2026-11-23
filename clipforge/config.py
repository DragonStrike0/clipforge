"""Settings read from environment variables (or a .env file outside the repo)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines, existing env vars win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class Settings(BaseModel):
    data_dir: Path
    campaigns_dir: Path
    streamers_dir: Path
    whisper_model: str = "large-v3"
    whisper_device: str = "auto"  # auto | cuda | cpu
    whisper_compute_type: str = "auto"  # auto -> int8_float16 on cuda, int8 on cpu
    ytdlp_js_runtime: str = "node"  # JS runtime used by yt-dlp for YouTube challenges
    ytdlp_cookies: str | None = None
    ytdlp_proxy: str | None = None
    anthropic_model: str = "claude-opus-5-5"
    scorer: str = "cli"  # cli = `claude -p` on the logged-in subscription | api = ANTHROPIC_API_KEY
    anthropic_effort: str = "medium"  # low | medium | high | xhigh | max
    score_frames: int = 6  # gameplay frames sent to Claude per candidate (0 = text only)


@lru_cache
def get_settings() -> Settings:
    _load_dotenv(PROJECT_ROOT / ".env")
    env = os.environ.get
    return Settings(
        data_dir=Path(env("CLIPFORGE_DATA_DIR", PROJECT_ROOT / "data")),
        campaigns_dir=Path(env("CLIPFORGE_CAMPAIGNS_DIR", PROJECT_ROOT / "campaigns")),
        streamers_dir=Path(env("CLIPFORGE_STREAMERS_DIR", PROJECT_ROOT / "streamers")),
        whisper_model=env("CLIPFORGE_WHISPER_MODEL", "large-v3"),
        whisper_device=env("CLIPFORGE_WHISPER_DEVICE", "auto"),
        whisper_compute_type=env("CLIPFORGE_WHISPER_COMPUTE_TYPE", "auto"),
        ytdlp_js_runtime=env("CLIPFORGE_YTDLP_JS_RUNTIME", "node"),
        ytdlp_cookies=env("CLIPFORGE_YTDLP_COOKIES") or None,
        ytdlp_proxy=env("CLIPFORGE_YTDLP_PROXY") or None,
        anthropic_model=env("CLIPFORGE_ANTHROPIC_MODEL", "claude-opus-5-5"),
        scorer=env("CLIPFORGE_SCORER", "cli"),
        anthropic_effort=env("CLIPFORGE_ANTHROPIC_EFFORT", "medium"),
        score_frames=int(env("CLIPFORGE_SCORE_FRAMES", "6")),
    )
