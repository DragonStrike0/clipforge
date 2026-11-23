"""Edit plan: which source ranges go into the clip, in which order.

Built from Claude's word indexes (hook strategy, cold open) plus dead-space removal:
a pause between two words longer than `max_gap_s` is shortened to `pad_s` on each side.
With `protect_game_audio`, a pause is only cut where ffmpeg silencedetect also hears
silence, so a loud game action between two sentences is kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from clipforge.edit.cuts import cut_after, cut_before
from clipforge.models import Word


@dataclass
class Piece:
    start: float  # source timeline (seconds)
    end: float
    kind: str = "main"  # main | cold_open

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class EditPlan:
    pieces: list[Piece]
    hook_text: str | None = None  # burned in from 0 to hook_s when set
    hook_s: float = 2.0
    notes: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return sum(p.duration for p in self.pieces)

    def to_output(self, t: float, kind: str | None = None) -> float | None:
        """Source time -> output time (first piece containing it, optionally of a kind)."""
        out = 0.0
        for p in self.pieces:
            if (kind is None or p.kind == kind) and p.start <= t <= p.end:
                return out + (t - p.start)
            out += p.duration
        return None

    def output_words(self, words: list[Word]) -> list[Word]:
        """Words re-timed on the output timeline, in playback order (cold open words twice)."""
        res: list[Word] = []
        out = 0.0
        for p in self.pieces:
            for w in words:
                if w.start >= p.start - 0.01 and w.end <= p.end + 0.01:
                    res.append(w.model_copy(update={"start": out + w.start - p.start, "end": out + min(w.end, p.end) - p.start}))
            out += p.duration
        return res


def remove_dead_space(
    words: list[Word],
    start: float,
    end: float,
    max_gap_s: float = 0.5,
    pad_s: float = 0.1,
    silent: list[tuple[float, float]] | None = None,
) -> list[Piece]:
    """Split [start, end] at long pauses between consecutive words."""
    inside = [w for w in words if w.start >= start - 0.01 and w.end <= end + 0.01]
    pieces: list[Piece] = []
    cur = start
    for a, b in zip(inside, inside[1:]):
        gap_a, gap_b = a.end + pad_s, b.start - pad_s
        if b.start - a.end <= max_gap_s or gap_b <= gap_a:
            continue
        if silent is not None:
            # Keep only the part of the pause that is really silent.
            spans = [(max(gap_a, s), min(gap_b, e)) for s, e in silent if min(gap_b, e) - max(gap_a, s) > 0.15]
            if not spans:
                continue
            gap_a, gap_b = spans[0][0], spans[-1][1]
        pieces.append(Piece(cur, gap_a))
        cur = gap_b
    pieces.append(Piece(cur, end))
    return [p for p in pieces if p.duration > 0.05]


def build_plan(
    words: list[Word],
    debut: int,
    fin: int,
    strategy: str,
    hook_text: str | None,
    cold_open: tuple[int, int] | None,
    min_s: float,
    max_s: float,
    max_gap_s: float = 0.5,
    pad_s: float = 0.1,
    silent: list[tuple[float, float]] | None = None,
) -> EditPlan:
    """Validate word indexes and build the plan. Raises ValueError when unusable."""
    n = len(words)
    if not (0 <= debut <= fin < n):
        raise ValueError(f"indexes de coupe invalides : {debut}..{fin} sur {n} mots")
    notes: list[str] = []
    # Over max: drop set-up words from the start; the punchline (end) is what matters.
    while debut < fin and words[fin].end - words[debut].start > max_s:
        debut += 1
    if cold_open and cold_open[0] < debut:
        cold_open = None  # its words were trimmed away with the set-up
    start, end = cut_before(words, debut), cut_after(words, fin)
    pieces = remove_dead_space(words, start, end, max_gap_s, pad_s, silent)

    co_piece = None
    if strategy == "cold_open" and cold_open:
        a, b = cold_open
        ok = debut <= a <= b <= fin and 0.6 <= words[b].end - words[a].start <= 3.5
        if ok:
            co_piece = Piece(cut_before(words, a, pad=0.08), cut_after(words, b, pad=0.15), kind="cold_open")
        else:
            notes.append("cold open invalide (hors du clip ou durée hors 0,6-3,5 s) : hook texte à la place")
            strategy = "texte"
    elif strategy == "cold_open":
        notes.append("cold open sans indexes : hook texte à la place")
        strategy = "texte"

    plan = EditPlan(pieces=([co_piece] if co_piece else []) + pieces, notes=notes)
    if strategy == "texte" and hook_text:
        plan.hook_text = " ".join(hook_text.split()[:8])
    if plan.duration < min_s:
        raise ValueError(f"clip trop court après coupes ({plan.duration:.1f} s < {min_s:.0f} s)")
    return plan
