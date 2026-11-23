"""Find what to clip: the VODs of a game / category whose moments viewers clipped most.

Twitch Helix "Get Clips" by game_id returns the most-viewed clips of the whole category
over a period, all channels together, with the VOD (video_id) each clip came from.
Grouping them by VOD ranks the lives that already went viral, in any language.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from clipforge.config import Settings
from clipforge.ingest.twitch_api import Helix

log = logging.getLogger("clipforge")


@dataclass
class VodPick:
    video_id: str
    channel: str
    channel_name: str
    broadcaster_id: str
    clip_views: int = 0
    clips: int = 0
    top_clip_titles: list[str] = field(default_factory=list)
    title: str | None = None
    duration: str | None = None
    language: str | None = None
    accessible: bool | None = None  # None = not checked
    reason: str | None = None

    @property
    def url(self) -> str:
        return f"https://www.twitch.tv/videos/{self.video_id}"


def game_id(helix: Helix, name: str) -> tuple[str, str]:
    data = helix.get("games", [("name", name)]).get("data", [])
    if not data:
        data = helix.get("search/categories", [("query", name), ("first", "5")]).get("data", [])
    if not data:
        raise ValueError(f"jeu / catégorie introuvable sur Twitch : {name}")
    return data[0]["id"], data[0]["name"]


def top_vods(helix: Helix, game: str, language: str | None, days: int = 7, limit_clips: int = 1000,
             top: int = 10) -> list[VodPick]:
    gid, gname = game_id(helix, game)
    end = datetime.now(timezone.utc)
    clips = helix.clips_by_game(gid, end - timedelta(days=days), end, limit=limit_clips)
    log.info("%s : %d clips sur %d jours", gname, len(clips), days)
    by_vod: dict[str, VodPick] = {}
    titles: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for c in clips:
        vid = c.get("video_id")
        if not vid or (language and not (c.get("language") or "").startswith(language)):
            continue
        pick = by_vod.setdefault(vid, VodPick(vid, c["broadcaster_name"].lower(), c["broadcaster_name"],
                                              c["broadcaster_id"]))
        pick.clip_views += int(c.get("view_count") or 0)
        pick.clips += 1
        titles[vid].append((int(c.get("view_count") or 0), c.get("title") or ""))
    picks = sorted(by_vod.values(), key=lambda p: -p.clip_views)[:top]
    for p in picks:
        p.top_clip_titles = [t for _, t in sorted(titles[p.video_id], reverse=True)[:3]]
        v = helix.video(p.video_id)
        if v:
            p.title, p.duration, p.language = v["title"], v["duration"], v.get("language")
            p.channel = v["user_login"]
        else:
            p.accessible, p.reason = False, "VOD supprimé ou expiré"
    return picks


def check_access(pick: VodPick, settings: Settings) -> VodPick:
    """Can yt-dlp read the VOD without an account? (subscriber-only VODs cannot)."""
    if pick.accessible is False:
        return pick
    import yt_dlp

    from clipforge.ingest.youtube import ydl_opts

    try:
        with yt_dlp.YoutubeDL(ydl_opts(settings) | {"skip_download": True}) as ydl:
            ydl.extract_info(pick.url, download=False, process=False)
        pick.accessible = True
    except Exception as e:  # yt-dlp raises DownloadError subclasses with a message
        msg = str(e)
        pick.accessible = False
        pick.reason = "réservé aux abonnés" if "subscriber" in msg.lower() else msg.splitlines()[0][:120]
    return pick


def save_streamer(pick: VodPick, streamers_dir: Path) -> Path:
    """Create streamers/<login>.yaml (consent unknown) if it does not exist."""
    path = streamers_dir / f"{pick.channel}.yaml"
    if path.exists():
        return path
    path.write_text(
        f"nom: {pick.channel_name}\n"
        f"twitch_login: {pick.channel}\n"
        f"twitch_id: \"{pick.broadcaster_id}\"\n"
        "login_verifie: true\n"
        "accord: false                   # true seulement avec l'accord du streamer ou une campagne qui l'autorise\n"
        "preuve_accord: null\n"
        "handles: {tiktok: null, instagram: null, youtube_shorts: null}\n"
        "layout: facecam\n"
        "facecam_bbox: null              # détection auto ; mesurer et fixer après le premier VOD\n",
        encoding="utf-8",
    )
    return path
