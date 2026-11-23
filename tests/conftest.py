import shutil
from pathlib import Path

import pytest

from clipforge import ffmpeg


@pytest.fixture(scope="session")
def fixture_video(tmp_path_factory) -> Path:
    """A 30 s 16:9 test video with loud bursts at 10-12 s and 20-21 s (generated, no download)."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg absent")
    out = tmp_path_factory.mktemp("fx") / "fixture.mp4"
    audio = (
        "aevalsrc='0.03*sin(2*PI*220*t)+if(between(t,10,12),0.6,0)*sin(2*PI*440*t)"
        "+if(between(t,20,21),0.4,0)*sin(2*PI*330*t)':s=16000:d=30"
    )
    ffmpeg.run([
        "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=25:duration=30",
        "-f", "lavfi", "-i", audio,
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(out),
    ])
    return out
