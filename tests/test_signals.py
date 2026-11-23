from clipforge import ffmpeg
from clipforge.models import Window
from clipforge.signals import audio_energy, fusion, youtube_heatmap


def test_heatmap_absent_is_ignored():
    assert youtube_heatmap.detect({}) == []
    assert youtube_heatmap.detect({"heatmap": None}) == []


def test_heatmap_peaks_above_percentile():
    info = {"heatmap": [{"start_time": i * 10, "end_time": i * 10 + 10, "value": v}
                        for i, v in enumerate([0.1, 0.2, 1.0, 0.3, 0.9, 0.1, 0.2, 0.1, 0.1, 0.2])]}
    w = youtube_heatmap.detect(info, percentile=80)
    assert [(x.start, x.end) for x in w] == [(20, 30), (40, 50)]
    assert w[0].score_0_1 == 1.0


def test_audio_energy_finds_bursts(fixture_video, tmp_path):
    wav = ffmpeg.extract_audio(fixture_video, tmp_path / "a.wav")
    samples, sr = ffmpeg.read_wav_mono(wav)
    w = audio_energy.detect(samples, sr, smooth_s=2, window_s=10, min_gap_s=5)
    centres = [(x.start + x.end) / 2 for x in w]
    assert any(9 <= c <= 13 for c in centres), centres
    assert max(w, key=lambda x: x.score_0_1).score_0_1 == 1.0


def test_fusion_merges_and_ranks_agreement():
    ws = [
        Window(start=100, end=110, score_0_1=0.8, source="youtube_heatmap"),
        Window(start=105, end=115, score_0_1=0.9, source="audio_energy"),  # overlaps -> merged
        Window(start=500, end=510, score_0_1=0.9, source="youtube_heatmap"),
    ]
    cands = fusion.fuse(ws, top_n=5, min_duration=20, max_duration=60, video_duration=1000)
    assert len(cands) == 2
    top = cands[0]
    assert set(top.sources) == {"youtube_heatmap", "audio_energy"}
    assert top.start <= 100 - 5 and top.end >= 115
    assert all(20 <= c.duration <= 60 for c in cands)


def test_fusion_respects_video_bounds():
    ws = [Window(start=0, end=5, score_0_1=1, source="audio_energy"),
          Window(start=95, end=100, score_0_1=1, source="audio_energy")]
    for c in fusion.fuse(ws, min_duration=20, max_duration=60, video_duration=100):
        assert c.start >= 0 and c.end <= 100
