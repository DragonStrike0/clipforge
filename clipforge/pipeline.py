"""End-to-end pipeline: ingest -> signals -> fusion -> transcription -> layout -> render.

Sources:
- YouTube: the whole video is downloaded once (heatmap + audio fallback need it).
- Twitch VOD: signals come from clips (Helix) and chat; only candidate windows are
  downloaded as segments, since VODs often run for many hours.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from clipforge import ffmpeg
from clipforge.cache import Job
from clipforge.campaigns.loader import Campaign
from clipforge.config import Settings
from clipforge.edit import captions, cuts, facecam, render
from clipforge.edit import intro as intro_mod
from clipforge.edit import plan as plan_mod
from clipforge.ingest import twitch, youtube
from clipforge.models import Candidate, Window, Word
from clipforge.signals import audio_energy, chat_hype, fusion, twitch_clips, youtube_heatmap
from clipforge.streamers import BBox, Streamer, load_streamer
from clipforge.transcribe import whisper

log = logging.getLogger("clipforge")

TRANSCRIBE_MARGIN_S = 20.0
RENDER_VERSION = 5  # bump when layout/caption code changes so cached clips are re-rendered


@dataclass
class RunOptions:
    top_n: int = 15
    clips: int = 3
    dry_run: bool = False
    score: bool = True  # False: no Claude call (cuts on sentences, no hook)
    heatmap_percentile: float = 90.0


@dataclass
class RunResult:
    job_dir: Path
    candidates: list[Candidate] = field(default_factory=list)
    clips: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)
    cost_usd: float = 0.0


# --------------------------------------------------------------------------- sources


class Source:
    """Where the video comes from; gives a local file covering any [start, end]."""

    kind = "?"
    title: str | None = None
    duration: float = 0.0
    streamer: Streamer | None = None
    channel: str | None = None
    language: str | None = None  # ISO 639-1 of the source when known

    def signals(self, opts: RunOptions) -> list[Window]:
        raise NotImplementedError

    def media(self, start: float, end: float) -> tuple[Path, float]:
        """(file, offset): the file's t=0 is `offset` on the source timeline."""
        raise NotImplementedError

    def context(self, start: float, end: float) -> dict:
        """Extra context for Claude about [start, end] (no video: text only)."""
        return {}


class YouTubeSource(Source):
    kind = "youtube"

    def __init__(self, job: Job, settings: Settings):
        self.job, self.settings = job, settings
        self.info = youtube.fetch_info(job, settings)
        self.title = self.info.get("title")
        self.channel = self.info.get("channel")
        self.language = (self.info.get("language") or "")[:2] or None
        self.duration = float(self.info.get("duration") or 0)
        self._file: Path | None = None

    def _source(self) -> Path:
        if self._file is None:
            self._file = youtube.download(self.job, self.settings)
        return self._file

    def signals(self, opts: RunOptions) -> list[Window]:
        windows = youtube_heatmap.detect(self.info, opts.heatmap_percentile)
        log.info("youtube_heatmap : %d fenêtres", len(windows))
        if not windows:
            wav = self.job.path("audio16k.wav")
            if not wav.is_file():
                ffmpeg.extract_audio(self._source(), wav)
            windows = audio_energy.detect(*ffmpeg.read_wav_mono(wav))
            log.info("audio_energy (repli) : %d fenêtres", len(windows))
        return windows

    def media(self, start: float, end: float) -> tuple[Path, float]:
        return self._source(), 0.0


class TwitchSource(Source):
    kind = "twitch"

    def __init__(self, job: Job, settings: Settings, vod: str):
        from clipforge.ingest.twitch_api import Helix

        self.job, self.settings, self.vod = job, settings, vod
        self.helix = Helix()
        info_path = job.path("twitch_video.json")
        if info_path.is_file():
            self.video = json.loads(info_path.read_text(encoding="utf-8"))
        else:
            self.video = self.helix.video(vod)
            if not self.video:
                raise RuntimeError(f"VOD Twitch {vod} introuvable (supprimé ou abonnés seulement ?)")
            info_path.write_text(json.dumps(self.video, ensure_ascii=False), encoding="utf-8")
        from clipforge.ingest.twitch_api import parse_duration

        self.title = self.video["title"]
        self.channel = self.video["user_login"]
        self.language = (self.video.get("language") or "")[:2] or None
        self.duration = float(parse_duration(self.video["duration"]))
        self.streamer = load_streamer(settings.streamers_dir, self.video["user_login"])

    def signals(self, opts: RunOptions) -> list[Window]:
        from clipforge.ingest.twitch_api import vod_window

        clips_path = self.job.path("twitch_clips.json")
        if clips_path.is_file():
            raw = json.loads(clips_path.read_text(encoding="utf-8"))
        else:
            a, b = vod_window(self.video)
            raw = self.helix.clips(self.video["user_id"], a, b, limit=1000)
            clips_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        windows = twitch_clips.to_windows(raw, self.vod)
        log.info("twitch_clips : %d clips -> %d fenêtres", len(raw), len(windows))

        max_h = float(os.environ.get("CLIPFORGE_CHAT_MAX_HOURS", "12"))
        if self.duration > max_h * 3600 and windows:
            log.info("VOD de %.0f h > %.0f h : chat ignoré, les clips viewers suffisent", self.duration / 3600, max_h)
            chat = False
        else:
            chat = twitch.download_chat(self.job, self.vod)
        if chat is False:
            pass
        elif chat is None:
            log.warning("TwitchDownloaderCLI absent : pas de signal chat_hype")
        else:
            hype = chat_hype.detect(chat_hype.load_comments(chat), self.duration)
            log.info("chat_hype : %d fenêtres", len(hype))
            windows += hype

        if not windows:
            audio = twitch.download_audio(self.job, self.settings, self.vod)
            wav = self.job.path("audio16k.wav")
            if not wav.is_file():
                ffmpeg.extract_audio(audio, wav)
            windows = audio_energy.detect(*ffmpeg.read_wav_mono(wav))
            log.info("audio_energy (repli) : %d fenêtres", len(windows))
        return windows

    def context(self, start: float, end: float) -> dict:
        a, b = start - TRANSCRIBE_MARGIN_S, end + TRANSCRIBE_MARGIN_S
        ctx: dict = {}
        clips_path = self.job.path("twitch_clips.json")
        if clips_path.is_file():
            clips = json.loads(clips_path.read_text(encoding="utf-8"))
            # Clips overlapping the window (a clip often starts a few seconds before it).
            near = [c for c in clips if str(c.get("video_id")) == self.vod and c.get("vod_offset") is not None
                    and float(c["vod_offset"]) <= b and float(c["vod_offset"]) + float(c.get("duration") or 30) >= a]
            ctx["clips_viewers"] = [
                {"titre": c.get("title"), "vues": c.get("view_count"),
                 "debut_s_dans_fenetre": round(float(c["vod_offset"]) - max(0.0, a), 1)}
                for c in sorted(near, key=lambda c: -int(c.get("view_count") or 0))[:8]
            ]
            ctx["audience"] = audience_rank(clips, self.vod, near)
        chat_path = self.job.path("chat.json")
        if chat_path.is_file():
            msgs = [(t, txt) for t, txt, _ in chat_hype.load_comments(chat_path) if a <= t <= b]
            step = max(1, len(msgs) // 40)
            ctx["chat"] = [f"{t - max(0.0, a):.0f}s {txt[:80]}" for t, txt in msgs[::step][:40]]
        return ctx

    def media(self, start: float, end: float) -> tuple[Path, float]:
        """A local file for [start, end]: an existing segment, else a fresh VOD segment,
        else (download failed) the viewer clip that covers the moment best."""
        seg_dir = self.job.path("segments", ".keep").parent
        # 1. Reuse a segment already on disk that covers [start - 1, end + 1] (the refined
        #    cut of a candidate is inside the window downloaded for its transcription).
        for seg in sorted(seg_dir.glob("*-*.mp4")):
            try:
                a0, b0 = (int(x) for x in seg.stem.split("-"))
            except ValueError:
                continue
            if a0 <= start - 1 and b0 >= end + 1 and seg.stat().st_size > 0:
                return seg, float(a0)
        # 2. Reuse a fallback clip already downloaded for this moment.
        fallbacks = self.job.read_json("fallback_clips.json") if self.job.path("fallback_clips.json").is_file() else {}
        for info in fallbacks.values():
            if info["offset"] <= start + 1 and info["offset"] + info["duration"] >= end - 1:
                return seg_dir / info["file"], float(info["offset"])
        a = max(0.0, start - TRANSCRIBE_MARGIN_S)
        b = min(self.duration, end + TRANSCRIBE_MARGIN_S)
        # 3. Download the VOD range, unless this range already failed (each try can take minutes).
        failed = self.job.read_json("failed_segments.json") if self.job.path("failed_segments.json").is_file() else []
        if not any(min(b, fb) - max(a, fa) > 0.5 * (b - a) for fa, fb in failed):
            try:
                seg = twitch.download_segment(self.job, self.settings, self.vod, a, b)
                return seg, float(int(a))
            except twitch.SegmentError as e:
                log.warning("%s ; repli sur le clip Twitch du moment", e)
                failed.append([a, b])
                self.job.write_json("failed_segments.json", failed)
        # 4. Fallback: the public viewer clip that covers [start, end] best.
        clips_path = self.job.path("twitch_clips.json")
        clips = json.loads(clips_path.read_text(encoding="utf-8")) if clips_path.is_file() else []
        clip = twitch.pick_clip(clips, self.vod, start, end)
        if clip is None:
            raise twitch.SegmentError(f"passage {a:.0f}-{b:.0f} indisponible et aucun clip viewer ne le couvre")
        path = twitch.download_clip(self.job, self.settings, clip)
        offset = float(clip["vod_offset"])
        fallbacks[clip["id"]] = {"file": path.name, "offset": offset, "duration": ffmpeg.duration(path),
                                 "title": clip.get("title"), "views": clip.get("view_count")}
        self.job.write_json("fallback_clips.json", fallbacks)
        log.info("clip viewer « %s » (%s vues) utilisé : %.0f-%.0f s du VOD", clip.get("title"),
                 clip.get("view_count"), offset, offset + fallbacks[clip["id"]]["duration"])
        return path, offset


def audience_rank(clips: list[dict], vod: str, near: list[dict]) -> dict:
    """How this moment ranks with the live's audience: its most-viewed viewer clip vs the
    other clips of the same VOD. Used by the scoring grid as the main calibration anchor."""
    views = sorted((int(c.get("view_count") or 0) for c in clips if str(c.get("video_id")) == vod), reverse=True)
    best = max((int(c.get("view_count") or 0) for c in near), default=0)
    if not views or best == 0:
        return {"rang_du_moment": None, "clips_du_live": len(views),
                "note": "aucun clip viewer vu sur ce moment (signal venu du chat ou de l'audio)"}
    rank = 1 + sum(1 for v in views if v > best)
    return {
        "vues_du_clip_le_plus_vu_ici": best,
        "rang_du_moment": rank,  # 1 = most-viewed clip of the whole live
        "clips_du_live": len(views),
        "vues_top3_du_live": views[:3],
    }


def open_source(job: Job, settings: Settings) -> Source:
    vod = twitch.vod_id(job.url)
    if vod:
        return TwitchSource(job, settings, vod)
    if "twitch.tv" in job.url:
        raise ValueError("URL Twitch non gérée : donner l'URL d'un VOD (twitch.tv/videos/<id>)")
    return YouTubeSource(job, settings)


# --------------------------------------------------------------------------- steps


def transcribe_window(job: Job, src: Source, start: float, end: float, language: str, settings: Settings) -> list[Word]:
    a, b = max(0.0, start - TRANSCRIBE_MARGIN_S), end + TRANSCRIBE_MARGIN_S
    name = f"transcripts/{whisper.TRANSCRIBER_VERSION}_{settings.whisper_model}_{language}_{a:.1f}-{b:.1f}.json"
    if job.path(name).is_file():
        return whisper.merge_subwords([Word(**w) for w in job.read_json(name)])
    media, offset = src.media(start, end)
    wav = media.with_suffix(".16k.wav")
    if not wav.is_file():
        ffmpeg.extract_audio(media, wav)
    samples, sr = ffmpeg.read_wav_mono(wav)
    words = whisper.transcribe_segment(samples, sr, a - offset, b - offset, language, settings)
    words = [w.model_copy(update={"start": round(w.start + offset, 3), "end": round(w.end + offset, 3)}) for w in words]
    job.write_json(name, [w.model_dump() for w in words])
    return whisper.merge_subwords(words)


def resolve_facecam(job: Job, src: Source, media: Path) -> BBox | None:
    if src.streamer and src.streamer.facecam_bbox:
        return src.streamer.facecam_bbox
    cached = job.path("facecam_auto.json")
    if cached.is_file():
        data = json.loads(cached.read_text(encoding="utf-8"))
        return BBox(**data) if data else None
    box = facecam.find_facecam(media)
    cached.write_text(json.dumps(box.model_dump() if box else None), encoding="utf-8")
    if box:
        log.info("facecam détectée automatiquement : %s (à recopier dans streamers/<login>.yaml si correct)", box.model_dump())
    else:
        log.info("pas de facecam stable détectée : layout gameplay plein cadre")
    return box


def credit_lines(campaign: Campaign, src: Source) -> dict[str, str | None]:
    out = {}
    for p in ("tiktok", "instagram", "youtube_shorts"):
        line = campaign.credit_line(p)
        if line is None and (src.streamer or src.channel):
            if src.streamer:
                handle = src.streamer.handles.get(p) or f"{src.streamer.nom} (twitch.tv/{src.streamer.twitch_login})"
            else:
                handle = f"{src.channel} (twitch.tv/{src.channel})"
            cta = ((campaign.credit_obligatoire or {}).get("cta_exemples") or ["Clip de {handle}"])[0] \
                if isinstance(campaign.credit_obligatoire, dict) else "Clip de {handle}"
            line = cta.format(handle=handle)
        out[p] = line
    return out


def clip_metadata(c: Candidate, campaign: Campaign, src: Source, url: str, layout: str) -> dict:
    return {
        "id": c.id,
        "score_signaux": c.score,
        "sources": c.sources,
        "source_url": url,
        "source_type": src.kind,
        "source_titre": src.title,
        "chaine": src.channel,
        "streamer": src.streamer.nom if src.streamer else None,
        "accord_streamer": src.streamer.accord if src.streamer else None,
        "debut_s": round(c.start, 3),
        "fin_s": round(c.end, 3),
        "duree_s": round(c.duration, 3),
        "layout": layout,
        "transcript": c.text,
        "campagne": campaign.id,
        # Jalon 2: score, hook, title and caption from Claude. For now: credit + hashtags.
        "description_par_plateforme": credit_lines(campaign, src),
        "hashtags_suggeres": getattr(campaign, "hashtags_suggeres", []),
        "hook": None,
        "statut": "a_revoir",
    }


def run(url: str, campaign: Campaign, settings: Settings, opts: RunOptions) -> RunResult:
    job = Job(settings.data_dir, url)
    result = RunResult(job_dir=job.dir)
    src = open_source(job, settings)

    if campaign.sources_autorisees and not campaign.source_allowed(url):
        result.warnings.append(f"source non listée dans sources_autorisees de la campagne {campaign.id}")
    if src.kind == "twitch":
        if src.streamer is None:
            result.warnings.append(f"aucune fiche streamers/{src.channel}.yaml : accord inconnu, ne pas publier sans accord")
        elif not src.streamer.accord:
            result.warnings.append(f"{src.streamer.nom} : accord: false, ne pas publier sans son accord")
    for w in result.warnings:
        log.warning(w)

    if job.done("signals"):
        windows = [Window(**w) for w in job.read_json("signals.json")]
    else:
        windows = src.signals(opts)
        job.write_json("signals.json", [w.model_dump() for w in windows])
        job.mark("signals", count=len(windows))

    lo, hi = campaign.target_duration()
    candidates = fusion.fuse(windows, top_n=opts.top_n, min_duration=lo, max_duration=hi, video_duration=src.duration)
    job.write_json("candidates.json", [c.model_dump() for c in candidates])
    log.info("%d candidats (durée cible %.0f-%.0f s)", len(candidates), lo, hi)
    layout = (src.streamer.layout if src.streamer else None) or campaign.layout_mode()
    hard_min = campaign.duree_min or 10.0
    lang = campaign.langue if campaign.langue != "auto" else (src.language or "en")
    log.info("langue de transcription : %s", lang)
    costs: list[dict] = job.read_json("costs.json") if job.path("costs.json").is_file() else []

    for c in candidates:
        if len(result.clips) >= opts.clips:
            break
        try:
            words = transcribe_window(job, src, c.start, c.end, lang, settings)
        except twitch.SegmentError as e:
            log.warning("%s ignoré : %s", c.id, e)
            result.rejected.append((c.id, f"vidéo indisponible : {e}"))
            continue
        refined = cuts.refine(c, words, lo, hi)
        if refined is None:
            log.info("%s ignoré : pas de phrase complète dans la durée cible", c.id)
            continue
        result.candidates.append(refined)
        if opts.dry_run:
            continue  # --dry-run: stop before the Claude call and the render

        score = None
        if opts.score:
            score, record = score_window(job, src, c, words, campaign, settings, (lo, hi))
            if record:
                costs.append(record)
                job.write_json("costs.json", costs)
            if score is None:
                result.rejected.append((c.id, "refusé par le modèle"))
                continue
            if score.score_0_10 < campaign.seuil_score:
                log.info("%s rejeté : %d/10 (%s)", c.id, score.score_0_10, score.raison_courte)
                result.rejected.append((c.id, f"{score.score_0_10}/10 : {score.raison_courte}"))
                continue
            try:
                plan = make_plan(src, words, score, campaign, c, hard_min, hi)
            except ValueError as e:
                log.info("%s : plan Claude inutilisable (%s), coupe par phrases", c.id, e)
                plan = make_plan(src, refined.words, None, campaign, c, hard_min, hi)
        else:
            plan = make_plan(src, refined.words, None, campaign, c, hard_min, hi)

        out = render_candidate(job, src, url, campaign, refined, words, plan, score, layout)
        result.clips.append(out)

    if not opts.dry_run:
        job.mark("render", clips=[p.name for p in result.clips])
    result.cost_usd = sum(r.get("cout_estime_usd", 0) for r in costs)
    if costs:
        log.info("coût Claude estimé pour cette vidéo : %.3f $ (%d appels)", result.cost_usd, len(costs))
    return result


def score_window(job: Job, src: Source, c: Candidate, words: list[Word], campaign: Campaign,
                 settings: Settings, target: tuple[float, float]):
    """Claude score for one candidate, cached on disk (re-runs cost nothing)."""
    from clipforge.score import claude

    win_start = words[0].start if words else c.start
    key = (f"scores/{claude.PROMPT_VERSION}_{settings.scorer}_{settings.anthropic_model}_{settings.anthropic_effort}"
           f"_img{settings.score_frames}_{c.start:.1f}-{c.end:.1f}.json")
    if job.path(key).is_file():
        data = job.read_json(key)
        return (claude.ScoreOut(**data["score"]) if data["score"] else None), None
    context = {
        "jeu": "GTA 6" if "gta" in (src.title or "").lower() else None,
        "streamer": src.streamer.nom if src.streamer else src.channel,
        "titre_du_live": src.title,
        "langue": campaign.langue if campaign.langue != "auto" else (src.language or "en"),
        "duree_cible_s": list(target),
        "pic_du_signal_s": round(c.peak - win_start, 1),
        "signaux": c.sources,
        **src.context(c.start, c.end),
    }
    frames = sample_frames(src, c, settings.score_frames)
    score, record = claude.score_candidate(words, win_start, context, settings.anthropic_model,
                                           settings.anthropic_effort, settings.scorer, frames)
    record["images"] = len(frames)
    record.update({"candidat": c.id, "fenetre": [c.start, c.end]})
    log.info("%s : %s/10, %.4f $ (%s)", c.id, score.score_0_10 if score else "refus",
             record["cout_estime_usd"], record["model"])
    job.write_json(key, {"score": score.model_dump() if score else None, "usage": record})
    return score, record


def frame_times(c: Candidate, n: int) -> list[float]:
    """n instants across the candidate window, always including the signal peak."""
    if n <= 0:
        return []
    times = [c.start + (c.end - c.start) * (k + 0.5) / n for k in range(n)]
    nearest = min(range(n), key=lambda k: abs(times[k] - c.peak))
    times[nearest] = c.peak
    return sorted(times)


def sample_frames(src: Source, c: Candidate, n: int) -> list[tuple[float, str]]:
    """(source time, base64 JPEG) frames for Claude; failures skip the frame, never the clip."""
    import base64

    media, offset = src.media(c.start, c.end)
    # The file may cover only part of the window (fallback clip): keep frames inside it.
    lo, hi = offset + 0.1, offset + max(0.2, ffmpeg.duration(media) - 0.1)
    out = []
    for t in sorted({min(max(t, lo), hi) for t in frame_times(c, n)}):
        try:
            out.append((t, base64.b64encode(ffmpeg.frame_jpeg(media, t - offset)).decode("ascii")))
        except ffmpeg.FFmpegError as e:
            log.warning("image ignorée : %s", e)
    return out


def make_plan(src: Source, words: list[Word], score, campaign: Campaign, c: Candidate,
              min_s: float, max_s: float) -> plan_mod.EditPlan:
    """Edit plan from Claude's indexes, or from the sentence-aligned words when score is None."""
    if score is None:
        debut, fin, strategy, hook, co = 0, len(words) - 1, "coupe_debut", None, None
    else:
        debut, fin, strategy, hook = score.debut_mot, score.fin_mot, score.strategie_hook, score.hook_text
        co = None
        if score.cold_open_debut_mot is not None and score.cold_open_fin_mot is not None:
            co = (score.cold_open_debut_mot, score.cold_open_fin_mot)
    silent = None
    if campaign.proteger_audio_jeu and 0 <= debut <= fin < len(words):
        media, offset = src.media(c.start, c.end)
        a = max(0.0, words[debut].start - offset - 1)
        b = words[fin].end - offset + 1
        silent = [(x + offset, y + offset) for x, y in ffmpeg.silences(media, a, b)]
    return plan_mod.build_plan(words, debut, fin, strategy, hook, co, min_s, max_s,
                               campaign.silence_max_s, campaign.silence_pad_s, silent)


def render_candidate(job: Job, src: Source, url: str, campaign: Campaign, refined: Candidate,
                     words: list[Word], plan: plan_mod.EditPlan, score, layout: str) -> Path:
    media, offset = src.media(refined.start, refined.end)
    cam = resolve_facecam(job, src, media) if layout == "facecam" else None
    used_layout = layout if (layout != "facecam" or cam) else "gameplay"

    clip_dir = job.path("clips", refined.id, ".keep").parent
    ass = clip_dir / "captions.ass"
    ass.write_text(captions.build_ass(plan.output_words(words), 0.0, plan.duration, campaign.style_sous_titres,
                                      hook_text=plan.hook_text, hook_s=plan.hook_s), encoding="utf-8")
    out = clip_dir / f"{refined.id}.mp4"
    meta_path = clip_dir / f"{refined.id}.json"

    main = [p for p in plan.pieces if p.kind == "main"]
    co = [p for p in plan.pieces if p.kind == "cold_open"]
    kept = [w for w in words if any(p.start - 0.01 <= w.start and w.end <= p.end + 0.01 for p in main)]
    span = refined.model_copy(update={"words": kept, "start": main[0].start, "end": main[-1].end})
    meta = clip_metadata(span, campaign, src, url, used_layout)
    meta.update({
        "duree_s": round(plan.duration, 3),
        "morceaux": [{"debut_s": round(p.start, 3), "fin_s": round(p.end, 3), "type": p.kind} for p in plan.pieces],
        "notes_montage": plan.notes,
        "facecam_bbox": cam.model_dump() if cam else None,
        "render_version": RENDER_VERSION,
        "fichier_source": media.name,  # VOD segment, or clip_<id>.mp4 when the clip fallback was used
        "cut_start_ms": int(main[0].start * 1000),
        "cut_end_ms": int(main[-1].end * 1000),
    })
    if score is not None:
        strategy = "cold_open" if co else ("texte" if plan.hook_text else "coupe_debut")
        hashtags = [h.lstrip("#") for h in score.hashtags]
        meta.update({
            "score": score.score_0_10,
            "raison": score.raison_courte,
            "standalone": score.standalone,
            "hook": {"strategie": strategy, "texte": score.hook_text,
                     "hook_start_ms": int((co[0].start if co else main[0].start) * 1000),
                     "incruste": plan.hook_text is not None},
            "titre": score.titre,
            "risques": score.risques,
            "description_par_plateforme": {
                p: " ".join(x for x in [score.description, credit, " ".join("#" + h for h in hashtags)] if x)
                for p, credit in meta["description_par_plateforme"].items()
            },
            "hashtags_suggeres": hashtags,
        })
    prev = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    same = all(prev.get(k) == meta.get(k) for k in ("morceaux", "layout", "facecam_bbox", "render_version", "hook"))
    if not (out.is_file() and same):
        log.info("rendu %s (%.1f s, %d morceaux, layout %s)", refined.id, plan.duration, len(plan.pieces), used_layout)
        wink = intro_mod.wink_sound(job.dir.parent.parent / "assets") if campaign.intro_effet else None
        render.render_pieces(media, [(p.start - offset, p.end - offset) for p in plan.pieces], out, ass,
                             layout=used_layout, facecam=cam, intro=campaign.intro_effet, wink_path=wink,
                             wink_gain_db=campaign.wink_gain_db)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
