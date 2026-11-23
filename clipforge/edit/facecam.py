"""Find the streamer's webcam overlay when streamers/<login>.yaml has no facecam_bbox.

A webcam overlay is static: the streamer's face is detected again and again at the same
spot, while faces in the game move around. Faces are detected on frames sampled across
the segment (OpenCV Haar cascade, bundled with opencv: no model download), clustered by
position, and the most frequent cluster wins. The webcam box is that face box widened.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from clipforge.streamers import BBox


def _detect_faces(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    import cv2

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h = gray.shape[0]
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(h // 20, h // 20))
    return [tuple(int(v) for v in f) for f in faces]


def sample_frames(video: Path, n: int = 24) -> tuple[list[np.ndarray], tuple[int, int]]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    frames = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (k + 0.5) / n))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    return frames, size


def find_facecam(video: Path, n_frames: int = 24, min_share: float = 0.3) -> BBox | None:
    frames, (W, H) = sample_frames(video, n_frames)
    dets = [f for fr in frames for f in _detect_faces(fr)]
    if not dets or not frames:
        return None
    # Cluster detections whose centres are within half a face width.
    clusters: list[list[tuple[int, int, int, int]]] = []
    for d in dets:
        cx, cy = d[0] + d[2] / 2, d[1] + d[3] / 2
        for c in clusters:
            m = np.median(np.array(c), axis=0)
            if abs(cx - (m[0] + m[2] / 2)) < m[2] / 2 and abs(cy - (m[1] + m[3] / 2)) < m[3] / 2:
                c.append(d)
                break
        else:
            clusters.append([d])
    best = max(clusters, key=len)
    if len(best) < max(2, min_share * len(frames)):
        return None  # no stable face: probably no webcam (gameplay-only stream)
    x, y, w, h = np.median(np.array(best), axis=0)
    # Webcam frame ~ 2.6x face width, 2.2x face height, face slightly above centre.
    bw, bh = w * 2.6, h * 2.2
    bx, by = x + w / 2 - bw / 2, y + h * 0.45 - bh / 2
    bx, by = max(0.0, bx), max(0.0, by)
    bw, bh = min(bw, W - bx), min(bh, H - by)
    return BBox(x=int(bx), y=int(by), w=int(bw) // 2 * 2, h=int(bh) // 2 * 2)
