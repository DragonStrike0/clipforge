"""9:16 layouts as ffmpeg filter graphs (input label [0:v], output label [v]).

- fit: the whole 16:9 frame scaled to the width, centred on a blurred, zoomed copy.
- crop: centre crop to 9:16.
- facecam: webcam zone on top (40 % of the height), gameplay below (60 %).
  The webcam zone is widened to the top panel's aspect ratio so nothing is stretched.
Face-tracked podcast mode comes in jalon 4.
"""

from __future__ import annotations

from clipforge.streamers import BBox

W, H = 1080, 1920
TOP_SHARE = 0.4


def _even(v: float) -> int:
    return max(2, int(v) // 2 * 2)


def facecam_crop(bbox: BBox, src_w: int, src_h: int, top_h: int) -> tuple[int, int, int, int]:
    """Crop inside bbox to the top panel aspect (W/top_h): 'cover', never reaching outside
    the webcam zone (outside are the overlay border, chat, alerts)."""
    aspect = W / top_h
    cx, cy = bbox.x + bbox.w / 2, bbox.y + bbox.h / 2
    w, h = float(bbox.w), float(bbox.h)
    if w / h > aspect:
        w = h * aspect
    else:
        h = w / aspect
    w, h = min(w, src_w), min(h, src_h)
    x = min(max(0.0, cx - w / 2), src_w - w)
    y = min(max(0.0, cy - h / 2), src_h - h)
    return _even(w), _even(h), _even(x), _even(y)


def filter_graph(
    mode: str = "fit",
    fps: int = 30,
    fg_y_offset: int = -120,
    facecam: BBox | None = None,
    src_size: tuple[int, int] = (1920, 1080),
) -> str:
    if mode == "facecam" and facecam is None:
        mode = "gameplay"
    if mode == "crop":
        return (
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
            f"fps={fps},setsar=1[v]"
        )
    if mode in ("fit", "gameplay"):
        return (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
            f"gblur=sigma=30,eq=brightness=-0.08[bgb];"
            f"[fg]scale={W}:-2[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2+({fg_y_offset if mode == 'fit' else 0}),fps={fps},setsar=1[v]"
        )
    if mode == "facecam":
        sw, sh = src_size
        top_h = _even(H * TOP_SHARE)
        bot_h = H - top_h
        cw, ch, cx, cy = facecam_crop(facecam, sw, sh, top_h)
        # Gameplay: full source height, centred crop to the bottom panel aspect.
        gw = _even(min(sw, sh * W / bot_h))
        gx = _even((sw - gw) / 2)
        return (
            f"[0:v]split=2[a][b];"
            f"[a]crop={cw}:{ch}:{cx}:{cy},scale={W}:{top_h}[cam];"
            f"[b]crop={gw}:{sh}:{gx}:0,scale={W}:{bot_h}[game];"
            f"[cam][game]vstack=inputs=2,fps={fps},setsar=1[v]"
        )
    raise ValueError(f"layout inconnu : {mode}")
