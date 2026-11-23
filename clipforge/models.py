"""Shared data types."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Window(BaseModel):
    """A time range flagged by a signal detector (seconds, source video timeline)."""

    start: float
    end: float
    score_0_1: float = Field(ge=0, le=1)
    source: str

    @property
    def duration(self) -> float:
        return self.end - self.start


class Word(BaseModel):
    text: str
    start: float
    end: float
    probability: float = 1.0


class Candidate(BaseModel):
    """A fused moment, before and after refinement on word boundaries."""

    id: str
    start: float
    end: float
    score: float
    sources: dict[str, float] = {}
    peak: float  # time of the strongest signal inside the window
    words: list[Word] = []

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def text(self) -> str:
        return "".join(w.text for w in self.words).strip()
