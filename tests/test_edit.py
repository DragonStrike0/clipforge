from clipforge import ffmpeg
from clipforge.edit import captions, cuts, render
from clipforge.models import Candidate, Word


def _words(spec):
    """spec: list of (text, start, end)."""
    return [Word(text=" " + t, start=s, end=e) for t, s, e in spec]


SPEECH = _words([
    ("So", 1.0, 1.2), ("this", 1.3, 1.5), ("is", 1.6, 1.7), ("intro.", 1.8, 2.2),
    ("People", 3.0, 3.4), ("read", 3.5, 3.8), ("faces", 3.9, 4.3), ("fast.", 4.4, 4.9),
    ("Then", 5.5, 5.8), ("they", 5.9, 6.1), ("decide.", 6.2, 6.8),
    ("Next", 9.0, 9.3), ("topic", 9.4, 9.9),
])


def test_sentence_boundaries():
    assert cuts.sentence_starts(SPEECH) == [0, 4, 8, 11]
    assert cuts.sentence_ends(SPEECH) == [3, 7, 10, 12]


def test_refine_snaps_between_words():
    c = Candidate(id="c01", start=2.8, end=7.0, score=1, peak=4.0)
    r = cuts.refine(c, SPEECH, min_duration=3, max_duration=5)
    assert r is not None
    assert r.words[0].text.strip() == "People" and r.words[-1].text.strip() == "decide."
    # Cuts fall in the gaps, never inside a word.
    assert 2.2 <= r.start <= 3.0 and 6.8 <= r.end <= 9.0


def test_refine_none_when_too_short():
    c = Candidate(id="c01", start=0, end=3, score=1, peak=1.5)
    assert cuts.refine(c, SPEECH[:4], min_duration=10, max_duration=20) is None


def test_ass_groups_and_highlight():
    style = captions.CaptionStyle()
    groups = captions.group_words(SPEECH, style)
    assert all(1 <= len(g) <= style.max_words for g in groups)
    assert [w.text.strip() for w in groups[0]] == ["So", "this", "is", "intro."]
    ass = captions.build_ass(SPEECH, clip_start=2.8, clip_end=7.0, style=style)
    assert "PlayResY: 1920" in ass
    dialogues = [l for l in ass.splitlines() if l.startswith("Dialogue:")]
    # One event per word in range, each with exactly one highlighted word, times relative to the clip.
    assert len(dialogues) == 7
    assert all(l.count("\\c&H") == 1 for l in dialogues)
    assert dialogues[0].split(",")[1] == "0:00:00.20"


def test_render_9x16_with_captions(fixture_video, tmp_path):
    words = _words([("Hello", 1.0, 1.4), ("there", 1.5, 1.9), ("friend.", 2.0, 2.5)])
    ass = tmp_path / "captions.ass"
    ass.write_text(captions.build_ass(words, 0.5, 6.5, captions.CaptionStyle()), encoding="utf-8")
    out = render.render_clip(fixture_video, 0.5, 6.5, tmp_path / "clip.mp4", ass)
    assert ffmpeg.video_size(out) == (1080, 1920)
    assert abs(ffmpeg.duration(out) - 6.0) < 0.2
    streams = ffmpeg.probe(out)["streams"]
    v = next(s for s in streams if s["codec_type"] == "video")
    assert v["codec_name"] == "h264" and v["r_frame_rate"] == "30/1"
    assert any(s["codec_type"] == "audio" and s["codec_name"] == "aac" for s in streams)
