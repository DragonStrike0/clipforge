"""Real transcription on 20 s of speech. Run: CLIPFORGE_TEST_WAV=<16 kHz mono wav> pytest -m slow"""

import os
from pathlib import Path

import pytest

from clipforge import ffmpeg
from clipforge.config import get_settings
from clipforge.transcribe import whisper


@pytest.mark.slow
def test_whisper_word_timestamps():
    wav = Path(os.environ.get("CLIPFORGE_TEST_WAV", ""))
    if not wav.is_file():
        pytest.skip("définir CLIPFORGE_TEST_WAV (ex. data/jobs/<hash>/audio16k.wav)")
    lang = os.environ.get("CLIPFORGE_TEST_LANG", "fr")
    samples, sr = ffmpeg.read_wav_mono(wav)
    words = whisper.transcribe_segment(samples, sr, 60, 80, lang, get_settings())
    assert len(words) > 10
    assert all(60 <= w.start <= w.end <= 81 for w in words)
    assert all(a.start <= b.start for a, b in zip(words, words[1:]))
