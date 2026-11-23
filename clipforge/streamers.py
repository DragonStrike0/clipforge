"""streamers/<login>.yaml: Twitch identity, consent, handles, facecam zone."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class BBox(BaseModel):
    x: int
    y: int
    w: int
    h: int


class Streamer(BaseModel):
    model_config = ConfigDict(extra="allow")

    nom: str
    twitch_login: str
    twitch_id: str | None = None
    accord: bool = False
    preuve_accord: str | None = None
    handles: dict[str, str | None] = {}
    layout: str = "facecam"
    facecam_bbox: BBox | None = None


def load_streamer(streamers_dir: Path, login: str) -> Streamer | None:
    path = streamers_dir / f"{login.lower()}.yaml"
    if not path.is_file():
        return None
    return Streamer(**(yaml.safe_load(path.read_text(encoding="utf-8")) or {}))
