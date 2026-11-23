"""Twitch Helix API (free): app access token, users, VODs, clips.

Docs: https://dev.twitch.tv/docs/api/reference — Get Clips returns `video_id` and
`vod_offset` (seconds into the VOD where the clip starts; null when the VOD is
unavailable or not processed yet).
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Iterator

AUTH_URL = "https://id.twitch.tv/oauth2/token"
API_URL = "https://api.twitch.tv/helix"


class TwitchError(RuntimeError):
    pass


class Helix:
    def __init__(self, client_id: str | None = None, client_secret: str | None = None):
        self.client_id = client_id or os.environ.get("TWITCH_CLIENT_ID", "")
        self.client_secret = client_secret or os.environ.get("TWITCH_CLIENT_SECRET", "")
        if not (self.client_id and self.client_secret):
            raise TwitchError("TWITCH_CLIENT_ID / TWITCH_CLIENT_SECRET manquants dans .env")
        self._token: str | None = None
        self._token_exp = 0.0

    def _get_token(self) -> str:
        if self._token and time.time() < self._token_exp - 60:
            return self._token
        body = urllib.parse.urlencode({
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "grant_type": "client_credentials",
        }).encode()
        with urllib.request.urlopen(urllib.request.Request(AUTH_URL, data=body, method="POST"), timeout=30) as r:
            data = json.load(r)
        self._token = data["access_token"]
        self._token_exp = time.time() + data.get("expires_in", 3600)
        return self._token

    def get(self, path: str, params: list[tuple[str, str]]) -> dict:
        url = f"{API_URL}/{path}?{urllib.parse.urlencode(params)}"
        for attempt in range(3):
            req = urllib.request.Request(url, headers={
                "Client-Id": self.client_id,
                "Authorization": f"Bearer {self._get_token()}",
            })
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 401 and attempt == 0:
                    self._token = None
                    continue
                if e.code == 429:
                    time.sleep(2 + attempt * 3)
                    continue
                raise TwitchError(f"Helix {path} -> HTTP {e.code}: {e.read()[:300]!r}") from e
        raise TwitchError(f"Helix {path} : trop de tentatives")

    def _paginate(self, path: str, params: list[tuple[str, str]], limit: int) -> Iterator[dict]:
        cursor, n = None, 0
        while n < limit:
            p = params + [("first", "100")] + ([("after", cursor)] if cursor else [])
            data = self.get(path, p)
            for item in data.get("data", []):
                yield item
                n += 1
                if n >= limit:
                    return
            cursor = (data.get("pagination") or {}).get("cursor")
            if not cursor or not data.get("data"):
                return

    def users(self, logins: list[str]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for i in range(0, len(logins), 100):
            data = self.get("users", [("login", l) for l in logins[i : i + 100]])
            for u in data.get("data", []):
                out[u["login"]] = u
        return out

    def videos(self, user_id: str, limit: int = 20, video_type: str = "archive") -> list[dict]:
        return list(self._paginate("videos", [("user_id", user_id), ("type", video_type)], limit))

    def video(self, video_id: str) -> dict | None:
        data = self.get("videos", [("id", video_id)]).get("data", [])
        return data[0] if data else None

    def clips_by_game(self, game_id: str, started_at: datetime, ended_at: datetime, limit: int = 1000) -> list[dict]:
        """Most-viewed clips of a whole category (all channels), most viewed first."""
        def iso(d: datetime) -> str:
            return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        params = [("game_id", game_id), ("started_at", iso(started_at)), ("ended_at", iso(ended_at))]
        return list(self._paginate("clips", params, limit))

    def clips(self, broadcaster_id: str, started_at: datetime, ended_at: datetime, limit: int = 500) -> list[dict]:
        def iso(d: datetime) -> str:
            return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        params = [("broadcaster_id", broadcaster_id), ("started_at", iso(started_at)), ("ended_at", iso(ended_at))]
        return list(self._paginate("clips", params, limit))


def parse_duration(s: str) -> int:
    """Helix VOD duration like '3h8m33s' -> seconds."""
    total, num = 0, ""
    for ch in s:
        if ch.isdigit():
            num += ch
        else:
            total += int(num or 0) * {"h": 3600, "m": 60, "s": 1}[ch]
            num = ""
    return total


def vod_window(video: dict) -> tuple[datetime, datetime]:
    start = datetime.strptime(video["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return start, start + timedelta(seconds=parse_duration(video["duration"]) + 600)
