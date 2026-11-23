from types import SimpleNamespace

import pytest

from clipforge import ffmpeg
from clipforge.edit import plan, render
from clipforge.models import Word
from clipforge.score import claude


def W(t, s, e):
    return Word(text=" " + t, start=s, end=e)


# 0-3: set-up, long pause, 4-7: punchline.
WORDS = [W("Je", 0.0, 0.2), W("tente", 0.3, 0.6), W("le", 0.7, 0.8), W("saut.", 0.9, 1.4),
         W("Oh", 4.0, 4.3), W("non", 4.4, 4.8), W("la", 4.9, 5.0), W("voiture !", 5.1, 6.0)]


def test_dead_space_shortens_long_pause():
    pieces = plan.remove_dead_space(WORDS, 0.0, 6.2, max_gap_s=0.5, pad_s=0.1)
    assert len(pieces) == 2
    assert pieces[0].end == pytest.approx(1.5) and pieces[1].start == pytest.approx(3.9)
    assert sum(p.duration for p in pieces) == pytest.approx(6.2 - 2.4)


def test_dead_space_keeps_loud_game_audio():
    # silencedetect heard nothing silent in the pause: the game action is kept.
    assert len(plan.remove_dead_space(WORDS, 0.0, 6.2, silent=[])) == 1
    # Silence only in part of the pause: only that part is cut.
    pieces = plan.remove_dead_space(WORDS, 0.0, 6.2, silent=[(2.0, 3.0)])
    assert pieces[0].end == pytest.approx(2.0) and pieces[1].start == pytest.approx(3.0)


def test_cold_open_goes_first_and_words_retimed():
    p = plan.build_plan(WORDS, 0, 7, "cold_open", "hook", (6, 7), min_s=2, max_s=60)
    assert [x.kind for x in p.pieces][0] == "cold_open"
    assert p.hook_text is None  # cold open: no text overlay
    out = p.output_words(WORDS)
    assert [w.text.strip() for w in out[:2]] == ["la", "voiture !"]  # punchline first
    assert all(a.start <= b.start for a, b in zip(out, out[1:]))
    assert out[-1].end <= p.duration + 1e-6


def test_invalid_cold_open_falls_back_to_text_hook():
    p = plan.build_plan(WORDS, 0, 7, "cold_open", "Il rate tout", (7, 2), min_s=2, max_s=60)
    assert all(x.kind == "main" for x in p.pieces)
    assert p.hook_text == "Il rate tout" and p.notes


def test_plan_rejects_bad_indexes_and_short_clips():
    with pytest.raises(ValueError):
        plan.build_plan(WORDS, 5, 99, "coupe_debut", None, None, min_s=1, max_s=60)
    with pytest.raises(ValueError):
        plan.build_plan(WORDS, 4, 5, "coupe_debut", None, None, min_s=10, max_s=60)


def test_plan_trims_to_max_on_word_boundary():
    p = plan.build_plan(WORDS, 0, 7, "texte", "un hook de plus de huit mots vraiment trop long", None,
                        min_s=1, max_s=2.5)
    assert p.duration <= 2.5 + 0.3
    assert len(p.hook_text.split()) == 8
    # The set-up is dropped, the punchline kept.
    assert p.output_words(WORDS)[-1].text.strip() == "voiture !"


class _FakeMessages:
    def __init__(self, out, stop="end_turn"):
        self.out, self.stop, self.kwargs = out, stop, None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        usage = SimpleNamespace(input_tokens=3000, output_tokens=500,
                                cache_read_input_tokens=1000, cache_creation_input_tokens=0)
        return SimpleNamespace(model=kwargs["model"], usage=usage, stop_reason=self.stop,
                               stop_details=SimpleNamespace(category="cyber"), parsed_output=self.out)


def _fake_client(monkeypatch, out, stop="end_turn"):
    import anthropic

    msgs = _FakeMessages(out, stop)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: SimpleNamespace(beta=SimpleNamespace(messages=msgs)))
    return msgs


SCORE = claude.ScoreOut(score_0_10=8, raison_courte="fail drôle", standalone=True, strategie_hook="cold_open",
                        debut_mot=0, fin_mot=7, cold_open_debut_mot=6, cold_open_fin_mot=7,
                        hook_text="Il rate le saut", titre="Le saut raté", description="d",
                        hashtags=["gta6"], risques=[])


def test_score_candidate_request_and_cost(monkeypatch):
    msgs = _fake_client(monkeypatch, SCORE)
    out, rec = claude.score_candidate(WORDS, 0.0, {"jeu": "GTA 6"}, "claude-opus-5-5", "medium", backend="api")
    assert out.score_0_10 == 8
    k = msgs.kwargs
    assert k["output_format"] is claude.ScoreOut and k["fallbacks"] == "default"
    assert k["output_config"] == {"effort": "medium"}
    assert "0 | 0.0 | Je" in k["messages"][0]["content"][-1]["text"]
    # 3000*4 + 1000*4*0.05 + 500*20 = 22200 -> per million
    assert rec["cout_estime_usd"] == pytest.approx(0.0222)


def test_score_candidate_refusal(monkeypatch):
    _fake_client(monkeypatch, None, stop="refusal")
    out, rec = claude.score_candidate(WORDS, 0.0, {}, "claude-opus-5-5", "medium", backend="api")
    assert out is None and rec["refus"] == "cyber"


def test_render_pieces_reorders_and_concats(fixture_video, tmp_path):
    out = render.render_pieces(fixture_video, [(20.0, 21.0), (5.0, 8.0), (12.0, 14.0)], tmp_path / "p.mp4")
    assert abs(ffmpeg.duration(out) - 6.0) < 0.2
    assert ffmpeg.video_size(out) == (1080, 1920)


def test_score_candidate_cli_uses_minimal_flags(monkeypatch):
    import json
    import subprocess

    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["input"] = cmd, kw["input"]
        out = {"type": "result", "structured_output": SCORE.model_dump(), "stop_reason": "end_turn", "total_cost_usd": 0.01,
               "usage": {"input_tokens": 2, "output_tokens": 300, "cache_creation_input_tokens": 1500},
               "modelUsage": {"claude-sonnet-5-5": {}}, "session_id": "s", "is_error": False}
        return SimpleNamespace(stdout='{"type": "system"}\n' + json.dumps(out) + "\n", stderr="", returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr("shutil.which", lambda n: "claude")
    out, rec = claude.score_candidate(WORDS, 0.0, {}, "claude-sonnet-5-5", "medium", backend="cli")
    assert out.score_0_10 == 8 and rec["backend"].startswith("cli")
    cmd = seen["cmd"]
    for flag in ("--tools", "--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands"):
        assert flag in cmd
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert "0 | 0.0 | Je" in seen["input"]


def test_frames_go_between_context_and_transcript():
    blocks = claude.build_content(WORDS, 100.0, {"jeu": "GTA 6"}, frames=[(103.5, "QUJD")])
    kinds = [b["type"] for b in blocks]
    assert kinds == ["text", "text", "text", "image", "text"]
    assert blocks[2]["text"] == "Image à t=3.5 s"  # same clock as the transcript
    assert blocks[3]["source"]["media_type"] == "image/jpeg"


def test_frame_times_include_peak():
    from clipforge.models import Candidate
    from clipforge.pipeline import frame_times

    c = Candidate(id="c", start=100, end=160, score=1, peak=131.0)
    ts = frame_times(c, 6)
    assert len(ts) == 6 and 131.0 in ts and all(100 <= t <= 160 for t in ts)
    assert frame_times(c, 0) == []


def test_frame_jpeg(fixture_video):
    jpg = ffmpeg.frame_jpeg(fixture_video, 5.0, width=320)
    assert jpg[:2] == bytes([0xFF, 0xD8])  # JPEG magic number


def test_render_with_intro_and_two_pass_loudness(fixture_video, tmp_path):
    from clipforge.edit import intro

    wink = intro.wink_sound(tmp_path)
    assert abs(ffmpeg.duration(wink) - intro.WINK_DURATION_S) < 0.05
    out = render.render_pieces(fixture_video, [(8.0, 14.0), (19.0, 22.0)], tmp_path / "i.mp4",
                               intro=True, wink_path=wink)
    assert ffmpeg.video_size(out) == (1080, 1920)
    assert abs(ffmpeg.duration(out) - 9.0) < 0.2
    # First frame is the white flash.
    import subprocess
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-frames:v", "1", "-vf", "scale=8:8,format=gray",
                          "-f", "rawvideo", "-"], capture_output=True).stdout
    assert sum(raw) / len(raw) > 200


def test_loudnorm_filter_linear_when_measured():
    m = {"input_i": "-20.1", "input_tp": "-5.0", "input_lra": "4.0", "input_thresh": "-30.5", "target_offset": "0.2"}
    f = render.loudnorm_filter(m, -14.0)
    assert "linear=true" in f and "measured_I=-20.1" in f
    assert "linear" not in render.loudnorm_filter(None, -14.0)
