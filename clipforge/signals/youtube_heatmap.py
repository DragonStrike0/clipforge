"""YouTube "most replayed" heatmap from the yt-dlp info_dict.

The `heatmap` field is a list of {start_time, end_time, value (0-1)}. It is absent on
videos with too few views (roughly under 50k): the detector then returns nothing.
"""

from __future__ import annotations

import numpy as np

from clipforge.models import Window

SOURCE = "youtube_heatmap"


def detect(info: dict, percentile: float = 90.0) -> list[Window]:
    points = info.get("heatmap") or []
    if not points:
        return []
    values = np.array([p["value"] for p in points], dtype=float)
    threshold = float(np.percentile(values, percentile))
    vmax = float(values.max()) or 1.0
    windows: list[Window] = []
    for p in points:
        if p["value"] >= threshold:
            windows.append(
                Window(
                    start=float(p["start_time"]),
                    end=float(p["end_time"]),
                    score_0_1=min(1.0, p["value"] / vmax),
                    source=SOURCE,
                )
            )
    return windows
