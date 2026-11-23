"""Load campaigns/<id>.yaml. Everything campaign-specific lives there, never in code."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from clipforge.edit.captions import CaptionStyle

DEFAULT_TARGET = (20.0, 60.0)


class Campaign(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    nom: str = ""
    langue: str = "fr"  # or "auto": the source language (Twitch/YouTube metadata)
    plateformes: list[str] = []
    sources_autorisees: list[dict] = []
    duree_min: float | None = None
    duree_max: float | None = None
    duree_cible: tuple[float, float] | None = None
    profil_layout: str = "fit"
    style_sous_titres: CaptionStyle = CaptionStyle()
    credit_obligatoire: dict | str | None = None
    hashtags_obligatoires: list[str] = []
    watermark: bool = False
    hashtags_suggeres: list[str] = []
    seuil_score: int = 7  # clips scored below are rejected automatically
    silence_max_s: float = 0.5  # pauses longer than this are shortened
    silence_pad_s: float = 0.1  # kept on each side of a shortened pause
    proteger_audio_jeu: bool = True  # only cut pauses ffmpeg also hears as silent
    intro_effet: bool = True  # bounce + white flash + wink sound on the first frames
    wink_gain_db: float = -4.0  # wink level relative to full scale after loudness normalisation

    def target_duration(self) -> tuple[float, float]:
        """Clip length range: explicit duree_cible, else 20-60 s clamped by the rules."""
        lo, hi = self.duree_cible or DEFAULT_TARGET
        if self.duree_min is not None:
            lo = max(lo, self.duree_min)
        if self.duree_max is not None:
            hi = min(hi, self.duree_max)
        if lo > hi:
            raise ValueError(f"campagne {self.id}: durée cible impossible ({lo}-{hi} s)")
        return lo, hi

    def layout_mode(self) -> str:
        # Face-tracked podcast (jalon 4) is not built yet: safe "fit" layout.
        return {"podcast": "fit"}.get(self.profil_layout, self.profil_layout)

    def source_allowed(self, url: str) -> bool:
        if not self.sources_autorisees:
            return True
        return any(s.get("url") and s["url"].split("&")[0] in url for s in self.sources_autorisees)

    def credit_line(self, platform: str) -> str | None:
        c = self.credit_obligatoire
        if isinstance(c, str):
            return c
        if isinstance(c, dict) and c.get("handles"):
            handle = c["handles"].get(platform)
            template = (c.get("cta_exemples") or ["Follow {handle} for more."])[0]
            return template.format(handle=handle) if handle else None
        return None


def load_campaign(campaigns_dir: Path, campaign_id: str) -> Campaign:
    path = campaigns_dir / f"{campaign_id}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"campagne introuvable : {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Campaign(**data)
