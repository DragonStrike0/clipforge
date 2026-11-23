"""Cut points that always fall between two words, on sentence boundaries when possible."""

from __future__ import annotations

from clipforge.models import Candidate, Word

SENTENCE_END = (".", "?", "!", "…")


def sentence_starts(words: list[Word], pause_s: float = 0.7) -> list[int]:
    """Indexes of words that begin a sentence (after punctuation or a long pause)."""
    idx = [0] if words else []
    for i in range(1, len(words)):
        prev = words[i - 1]
        if prev.text.strip().endswith(SENTENCE_END) or words[i].start - prev.end >= pause_s:
            idx.append(i)
    return idx


def sentence_ends(words: list[Word], pause_s: float = 0.7) -> list[int]:
    starts = sentence_starts(words, pause_s)
    return [s - 1 for s in starts[1:]] + ([len(words) - 1] if words else [])


def cut_before(words: list[Word], i: int, pad: float = 0.12) -> float:
    """A start time just before words[i], never inside words[i-1]."""
    t = words[i].start - pad
    if i > 0:
        t = max(t, (words[i - 1].end + words[i].start) / 2)
    return max(0.0, t)


def cut_after(words: list[Word], i: int, pad: float = 0.25) -> float:
    t = words[i].end + pad
    if i + 1 < len(words):
        t = min(t, (words[i].end + words[i + 1].start) / 2)
    return t


def refine(c: Candidate, words: list[Word], min_duration: float, max_duration: float) -> Candidate | None:
    """Move the candidate's edges to the closest sentence boundaries, keeping the duration
    inside [min_duration, max_duration]. Returns None if no speech fits."""
    if not words:
        return None
    starts, ends = sentence_starts(words), sentence_ends(words)
    best: tuple[float, int, int] | None = None
    for s in starts:
        for e in ends:
            if e < s:
                continue
            dur = words[e].end - words[s].start
            if not (min_duration <= dur <= max_duration):
                continue
            # Must keep the peak inside; prefer edges close to the fused window.
            if not (words[s].start <= c.peak <= words[e].end):
                continue
            cost = abs(words[s].start - c.start) + abs(words[e].end - c.end)
            if best is None or cost < best[0]:
                best = (cost, s, e)
    if best is None:
        # No sentence-aligned fit: fall back to word boundaries closest to the window.
        inside = [i for i, w in enumerate(words) if w.start >= c.start and w.end <= c.end]
        if not inside:
            return None
        s, e = inside[0], inside[-1]
        while e > s and words[e].end - words[s].start > max_duration:
            e -= 1
        if words[e].end - words[s].start < min_duration:
            return None
    else:
        _, s, e = best
    kept = words[s : e + 1]
    return c.model_copy(update={"start": cut_before(words, s), "end": cut_after(words, e), "words": kept})
