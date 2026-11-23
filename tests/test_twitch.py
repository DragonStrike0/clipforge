import pytest
import json

import numpy as np

from clipforge import ffmpeg
from clipforge.edit import layout, render
from clipforge.ingest.twitch import vod_id
from clipforge.ingest.twitch_api import parse_duration
from clipforge.models import Word
from clipforge.signals import chat_hype, twitch_clips
from clipforge.streamers import BBox
from clipforge.transcribe.whisper import merge_subwords


def test_vod_id_and_duration():
    assert vod_id("https://www.twitch.tv/videos/1234567890") == "1234567890"
    assert vod_id("https://www.twitch.tv/somestreamer/video/123") == "123"
    assert vod_id("https://www.twitch.tv/somestreamer") is None
    assert parse_duration("4h17m40s") == 4 * 3600 + 17 * 60 + 40
    assert parse_duration("58s") == 58


def test_twitch_clips_grouping():
    clips = [
        {"video_id": "1", "vod_offset": 100, "duration": 30, "view_count": 50},
        {"video_id": "1", "vod_offset": 110, "duration": 30, "view_count": 10},  # same moment
        {"video_id": "1", "vod_offset": 900, "duration": 20, "view_count": 80},
        {"video_id": "2", "vod_offset": 50, "duration": 30, "view_count": 999},  # other VOD
        {"video_id": "1", "vod_offset": None, "duration": 30, "view_count": 999},  # not placed
    ]
    w = twitch_clips.to_windows(clips, "1")
    assert [(x.start, x.end) for x in w] == [(100, 140), (900, 920)]
    # Two watched clips on one moment get a bonus but views lead: close scores.
    assert abs(w[0].score_0_1 - w[1].score_0_1) < 0.05


def test_twitch_clips_unwatched_clips_do_not_outrank_views():
    noise = [{"video_id": "1", "vod_offset": 100 + i, "duration": 30, "view_count": 1} for i in range(40)]
    real = [{"video_id": "1", "vod_offset": 900, "duration": 30, "view_count": 900}]
    w = twitch_clips.to_windows(noise + real, "1")
    top = max(w, key=lambda x: x.score_0_1)
    assert top.start == 900


def _chat(path, comments):
    path.write_text(json.dumps({"comments": [
        {"content_offset_seconds": t, "message": {"body": b, "fragments": [{"text": b, "emoticon": None}]}}
        for t, b in comments
    ]}), encoding="utf-8")
    return path


def test_chat_hype_finds_burst(tmp_path):
    rng = np.random.default_rng(0)
    calm = [(float(t), "salut ça va") for t in rng.uniform(0, 1800, 900)]
    burst = [(float(t), "AHAHAHA MDR") for t in rng.uniform(1000, 1006, 120)]
    comments = chat_hype.load_comments(_chat(tmp_path / "chat.json", calm + burst))
    w = chat_hype.detect(comments, 1800)
    assert w, "aucun pic"
    top = max(w, key=lambda x: x.score_0_1)
    # Reaction delay: the moment is placed before the chat burst.
    assert top.start < 1000 <= top.end + 10


def test_chat_filters_bots_links_goodbyes(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"comments": [
        {"content_offset_seconds": 1, "commenter": {"name": "Nightbot"}, "message": {"body": "!prime"}},
        {"content_offset_seconds": 2, "commenter": {"name": "a"}, "message": {"body": "regarde https://x.y"}},
        {"content_offset_seconds": 3, "commenter": {"name": "b"}, "message": {"body": "bye bye à demain"}},
        {"content_offset_seconds": 4, "commenter": {"name": "c"}, "message": {"body": "PTDRRR"}},
    ]}), encoding="utf-8")
    assert [t for _, t, _ in chat_hype.load_comments(p)] == ["PTDRRR"]


def test_chat_hype_quiet_stream_has_no_peak():
    rng = np.random.default_rng(1)
    calm = [(float(t), "ok", 0) for t in rng.uniform(0, 1800, 900)]
    assert chat_hype.detect(calm, 1800) == []


def test_merge_subwords_elision():
    ws = [Word(text=" C", start=0, end=0.1), Word(text="'est", start=0.1, end=0.3), Word(text=" fou", start=0.4, end=0.6)]
    m = merge_subwords(ws)
    assert [w.text for w in m] == [" C'est", " fou"] and m[0].end == 0.3


def test_facecam_crop_stays_inside_bbox():
    box = BBox(x=36, y=298, w=408, h=226)
    w, h, x, y = layout.facecam_crop(box, 1920, 1080, 768)
    assert abs(w / h - 1080 / 768) < 0.02
    assert x >= box.x and y >= box.y and x + w <= box.x + box.w + 2 and y + h <= box.y + box.h + 2


def test_render_facecam_layout(fixture_video, tmp_path):
    out = render.render_clip(fixture_video, 1, 4, tmp_path / "fc.mp4", None, layout="facecam",
                             facecam=BBox(x=20, y=20, w=400, h=240))
    assert ffmpeg.video_size(out) == (1080, 1920)
    # No facecam found -> gameplay layout, still 9:16.
    out2 = render.render_clip(fixture_video, 1, 4, tmp_path / "gp.mp4", None, layout="facecam", facecam=None)
    assert ffmpeg.video_size(out2) == (1080, 1920)


def test_audience_rank():
    from clipforge.pipeline import audience_rank

    clips = [{"video_id": "1", "view_count": v} for v in (1769, 905, 689, 42, 1, 1)]
    near = [clips[1], clips[4]]
    r = audience_rank(clips, "1", near)
    assert r["rang_du_moment"] == 2 and r["vues_du_clip_le_plus_vu_ici"] == 905
    assert r["vues_top3_du_live"] == [1769, 905, 689]
    assert audience_rank(clips, "1", [])["rang_du_moment"] is None


def test_deadline_kills_grandchild_holding_stderr():
    """yt-dlp -> ffmpeg: after the timeout, an orphaned grandchild must not keep us waiting."""
    import sys
    import time

    from clipforge.ingest.twitch import _run_with_deadline

    child = "import time; time.sleep(60)"
    parent = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(60)"
    t0 = time.monotonic()
    err = _run_with_deadline([sys.executable, "-c", parent], timeout_s=2)
    assert "délai dépassé" in err
    assert time.monotonic() - t0 < 15


def test_pick_clip_prefers_overlap_then_views():
    from clipforge.ingest.twitch import pick_clip

    clips = [
        {"id": "big", "video_id": "1", "vod_offset": 125, "duration": 30, "view_count": 185000, "url": "u"},  # 18 s
        {"id": "small", "video_id": "1", "vod_offset": 110, "duration": 30, "view_count": 77, "url": "u"},    # 30 s
        {"id": "edge", "video_id": "1", "vod_offset": 141, "duration": 30, "view_count": 999999, "url": "u"}, # 2 s
        {"id": "other", "video_id": "2", "vod_offset": 115, "duration": 30, "view_count": 9, "url": "u"},
        {"id": "noofs", "video_id": "1", "vod_offset": None, "duration": 30, "view_count": 9, "url": "u"},
    ]
    # The much-viewed clip wins over a better-overlapping 77-view one; a 2 s overlap never counts.
    assert pick_clip(clips, "1", 113, 143)["id"] == "big"
    assert pick_clip(clips, "1", 500, 520) is None


def test_media_falls_back_to_clip_and_remembers(tmp_path, monkeypatch, fixture_video):
    import json
    import shutil

    from clipforge import pipeline
    from clipforge.cache import Job
    from clipforge.ingest import twitch

    job = Job(tmp_path, "https://www.twitch.tv/videos/1")
    job.write_json("twitch_clips.json", [
        {"id": "x", "video_id": "1", "vod_offset": 1000, "duration": 30, "view_count": 50, "url": "https://clip"},
    ])
    calls = {"segment": 0, "clip": 0}

    def fail_segment(*a, **k):
        calls["segment"] += 1
        raise twitch.SegmentError("vide")

    def fake_clip(job_, settings, clip, timeout_s=120):
        calls["clip"] += 1
        dst = job_.path("segments", f"clip_{clip['id']}.mp4")
        shutil.copy(fixture_video, dst)
        return dst

    monkeypatch.setattr(twitch, "download_segment", fail_segment)
    monkeypatch.setattr(twitch, "download_clip", fake_clip)
    src = object.__new__(pipeline.TwitchSource)
    src.job, src.settings, src.vod, src.duration = job, None, "1", 50000.0

    path, offset = src.media(1005, 1025)
    assert path.name == "clip_x.mp4" and offset == 1000.0
    # Second call (e.g. the render): reuses the clip, no new download, no new segment try.
    path2, _ = src.media(1008, 1020)
    assert path2 == path and calls == {"segment": 1, "clip": 1}
    assert json.loads(job.path("failed_segments.json").read_text())
    # A moment no clip covers: clear error, the pipeline skips that candidate.
    with pytest.raises(twitch.SegmentError):
        src.media(3000, 3020)
