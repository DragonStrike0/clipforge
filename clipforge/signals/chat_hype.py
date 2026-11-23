"""Chat hype peaks from a TwitchDownloaderCLI chat JSON.

Per second: message count, hype-keyword hits, emote count. Summed over a sliding
5 s window and normalised against a rolling baseline (median / MAD over 10 min), so a
stream whose audience grows over the evening is compared with itself, not its start.
Chat reacts after the moment (stream delay + reading time): windows are shifted back.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from clipforge.models import Window

SOURCE = "chat_hype"

DEFAULT_KEYWORDS = [
    "w", "gg", "ahah", "ahaha", "mdr", "ptdr", "xptdr", "lol", "lmao", "kekw", "omg", "non", "nooon",
    "wtf", "quoi", "jsp", "pog", "poggers", "clip", "clippe", "insane", "incroyable", "jpp", "oskour",
]
_LAUGH = re.compile(r"^(a?h(a|e|i)){2,}h?$|^x?d+$|^(mdr+|ptdr+|lol+|kekw+)$")
_REPEAT = re.compile(r"(.)\1{2,}")


def _norm(token: str) -> str:
    return _REPEAT.sub(r"\1\1", token.lower().strip("!?.,:;()\"'"))


BOTS = {"nightbot", "streamelements", "streamlabs", "moobot", "fossabot", "wizebot", "sery_bot", "botrixoficial"}
# Greetings / goodbyes / raids: lots of messages, no moment (stream start and end, raids).
NOISE = re.compile(
    r"\b(bye+|bonne (soir[ée]e|nuit|journ[ée]e)|[àa] demain|merci (pour|du) (le )?live|salut|coucou|hello|"
    r"bonjour|bonsoir|raid|first|re+)\b",
    re.IGNORECASE,
)
_URL = re.compile(r"https?://|www\.")


def load_comments(path: Path) -> list[tuple[float, str, int]]:
    """(offset_seconds, text, emote_count) from TwitchDownloaderCLI JSON, without bot
    messages, links, and greeting / goodbye messages."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for c in data.get("comments", []):
        user = ((c.get("commenter") or {}).get("name") or "").lower()
        msg = c.get("message") or {}
        body = msg.get("body", "")
        if user in BOTS or user.endswith("bot") or _URL.search(body) or NOISE.search(body):
            continue
        frags = msg.get("fragments") or []
        emotes = sum(1 for f in frags if f.get("emoticon"))
        out.append((float(c.get("content_offset_seconds", 0)), body, emotes))
    return out


def per_second(comments: list[tuple[float, str, int]], duration: int, keywords: list[str]) -> np.ndarray:
    """Array (duration, 3): messages, keyword hits, emotes."""
    kw = {_norm(k) for k in keywords}
    arr = np.zeros((duration + 1, 3))
    for t, text, emotes in comments:
        i = int(t)
        if not 0 <= i <= duration:
            continue
        tokens = [_norm(x) for x in text.split()]
        arr[i, 0] += 1
        arr[i, 1] += 1 if any(x in kw or _LAUGH.match(x) for x in tokens) else 0
        arr[i, 2] += emotes
    return arr


def _rolling_median_mad(x: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    step = max(1, win // 10)
    centers = np.arange(0, len(x), step)
    med = np.empty(len(centers))
    mad = np.empty(len(centers))
    for k, c in enumerate(centers):
        seg = x[max(0, c - win // 2) : c + win // 2 + 1]
        med[k] = np.median(seg)
        mad[k] = np.median(np.abs(seg - med[k]))
    idx = np.arange(len(x))
    return np.interp(idx, centers, med), np.interp(idx, centers, mad)


def detect(
    comments: list[tuple[float, str, int]],
    duration: float,
    keywords: list[str] | None = None,
    window_s: int = 5,
    baseline_s: int = 600,
    z_threshold: float = 5.0,
    min_gap_s: int = 30,
    reaction_delay_s: float = 6.0,
    before_s: float = 25.0,
    after_s: float = 5.0,
    max_windows: int = 60,
    skip_edges_s: float = 300.0,
) -> list[Window]:
    """z_threshold 5 measured on a 4 h GTA VOD: about half of the peaks match a clip
    viewers made (3 -> 31 %, 6 -> 62 %). The first and last 5 minutes (intro, goodbyes)
    are ignored."""
    if not comments:
        return []
    d = int(duration)
    arr = per_second(comments, d, keywords or DEFAULT_KEYWORDS)
    kernel = np.ones(window_s)
    rate = np.convolve(arr[:, 0], kernel, mode="same")
    # Emote-only spam (dance emotes during music) weighs less than words.
    hype = np.convolve(arr[:, 1] + 0.25 * arr[:, 2], kernel, mode="same")

    def z(x: np.ndarray) -> np.ndarray:
        med, mad = _rolling_median_mad(x, baseline_s)
        return (x - med) / (1.4826 * mad + 1.0)

    score = z(rate) + z(hype)
    if d > 4 * skip_edges_s:
        e = int(skip_edges_s)
        score[:e] = score[-e:] = -np.inf
    order = np.argsort(-score)
    picked: list[int] = []
    for i in order:
        if score[i] < z_threshold or len(picked) >= max_windows:
            break
        if all(abs(int(i) - j) >= min_gap_s for j in picked):
            picked.append(int(i))
    if not picked:
        return []
    top = float(score[picked[0]])
    out = []
    for i in sorted(picked):
        moment = max(0.0, i - reaction_delay_s)
        out.append(Window(
            start=max(0.0, moment - before_s),
            end=min(float(d), moment + after_s),
            score_0_1=float(np.clip(score[i] / top, 0, 1)),
            source=SOURCE,
        ))
    return out
