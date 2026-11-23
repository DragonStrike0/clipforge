"""Merge signal windows into ranked, non-overlapping candidates."""

from __future__ import annotations

from clipforge.models import Candidate, Window

DEFAULT_WEIGHTS = {
    "twitch_clips": 1.0,
    "youtube_heatmap": 1.0,
    "chat_hype": 0.8,
    "audio_energy": 0.4,
}


def fuse(
    windows: list[Window],
    weights: dict[str, float] | None = None,
    top_n: int = 15,
    min_duration: float = 20.0,
    max_duration: float = 60.0,
    lead_in: float = 8.0,
    tail: float = 5.0,
    video_duration: float | None = None,
) -> list[Candidate]:
    """Overlapping windows are merged (scores add up per source, so agreement between
    sources ranks higher); each group is widened to include set-up and punchline."""
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    groups: list[list[Window]] = []
    for w in sorted(windows, key=lambda w: w.start):
        if groups and w.start <= max(x.end for x in groups[-1]):
            groups[-1].append(w)
        else:
            groups.append([w])

    candidates: list[Candidate] = []
    for g in groups:
        sources: dict[str, float] = {}
        for w in g:
            sources[w.source] = max(sources.get(w.source, 0.0), w.score_0_1)
        score = sum(weights.get(s, 0.5) * v for s, v in sources.items())
        best = max(g, key=lambda w: w.score_0_1 * weights.get(w.source, 0.5))
        peak = (best.start + best.end) / 2
        start = min(w.start for w in g) - lead_in
        end = max(w.end for w in g) + tail
        # Fit into [min_duration, max_duration] around the peak.
        if end - start > max_duration:
            start = max(start, peak - max_duration * 0.6)
            end = start + max_duration
        if end - start < min_duration:
            pad = (min_duration - (end - start)) / 2
            start, end = start - pad, end + pad
        if start < 0:
            start, end = 0.0, end - start
        if video_duration is not None and end > video_duration:
            start, end = max(0.0, start - (end - video_duration)), video_duration
        candidates.append(
            Candidate(id="", start=start, end=end, score=round(score, 4), sources=sources, peak=peak)
        )

    # Greedy pick by score, dropping candidates overlapping an already picked one.
    picked: list[Candidate] = []
    for c in sorted(candidates, key=lambda c: -c.score):
        if len(picked) >= top_n:
            break
        if all(c.end <= p.start or c.start >= p.end for p in picked):
            picked.append(c)
    for i, c in enumerate(picked, 1):
        c.id = f"c{i:02d}"
    return picked
