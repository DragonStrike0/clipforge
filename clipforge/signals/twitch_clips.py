"""Clips viewers already made on Twitch, placed on the VOD timeline.

Each clip with `video_id == vod_id` and a `vod_offset` covers
[vod_offset, vod_offset + duration]. Overlapping clips are grouped: several clips on
the same moment is a strong signal, so the score grows with both views and count.
"""

from __future__ import annotations

import math

from clipforge.models import Window

SOURCE = "twitch_clips"


def to_windows(clips: list[dict], vod_id: str, min_views: int = 5) -> list[Window]:
    spans = sorted(
        (float(c["vod_offset"]), float(c["vod_offset"]) + float(c.get("duration") or 30), int(c.get("view_count") or 0))
        for c in clips
        if str(c.get("video_id")) == str(vod_id) and c.get("vod_offset") is not None
    )
    groups: list[list[tuple[float, float, int]]] = []
    for s in spans:
        if groups and s[0] <= max(x[1] for x in groups[-1]):
            groups[-1].append(s)
        else:
            groups.append([s])
    if not groups:
        return []
    # Views lead. A big streamer's VOD carries hundreds of 0-1 view clips (auto highlights,
    # personal saves): only clips someone else watched count towards "several clips here".
    # Measured on an 11 h VOD with 585 clips: counting every clip ranked dozens of 1-view groups
    # above the 905- and 689-view moments.
    raw = [math.log1p(sum(v for *_, v in g)) + 0.5 * math.log1p(sum(1 for *_, v in g if v >= min_views))
           for g in groups]
    top = max(raw) or 1.0
    return [
        Window(start=min(a for a, _, _ in g), end=max(b for _, b, _ in g), score_0_1=r / top, source=SOURCE)
        for g, r in zip(groups, raw)
    ]
