"""ASS subtitles from word timings: 2-4 words per line, active word highlighted.

Rendered by ffmpeg's libass (`ass` filter). Times are relative to the clip start.
The default bottom margin keeps text above the TikTok / Reels / Shorts UI (bottom ~25%).
"""

from __future__ import annotations

from pydantic import BaseModel

from clipforge.models import Word


class CaptionStyle(BaseModel):
    font: str = "Arial"
    size: int = 78
    bold: bool = True
    primary: str = "FFFFFF"  # RGB hex
    highlight: str = "FFD400"
    outline_color: str = "000000"
    outline: int = 6
    shadow: int = 0
    margin_v: int = 620  # px from the bottom on a 1920 px canvas
    uppercase: bool = False
    max_words: int = 4
    min_words: int = 2
    max_chars: int = 26
    # Hook text (0-2 s): dark box at the seam between facecam and gameplay.
    hook_size: int = 64
    hook_color: str = "FFFFFF"
    hook_box: str = "111111"
    hook_margin_top: int = 700


def _ass_color(rgb: str, alpha: str = "00") -> str:
    r, g, b = rgb[0:2], rgb[2:4], rgb[4:6]
    return f"&H{alpha}{b}{g}{r}".upper()


def _ts(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


def group_words(words: list[Word], style: CaptionStyle, pause_s: float = 0.5) -> list[list[Word]]:
    groups: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur:
            text_len = len("".join(x.text for x in cur + [w]).strip())
            gap = w.start - cur[-1].end
            ends_sentence = cur[-1].text.strip().endswith((".", "?", "!", ",", "…"))
            full = len(cur) >= style.max_words or text_len > style.max_chars
            if full or ((gap >= pause_s or ends_sentence) and len(cur) >= style.min_words):
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def build_ass(
    words: list[Word],
    clip_start: float,
    clip_end: float,
    style: CaptionStyle,
    hook_text: str | None = None,
    hook_s: float = 2.0,
) -> str:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{style.font},{style.size},{_ass_color(style.primary)},{_ass_color(style.highlight)},{_ass_color(style.outline_color)},&H80000000,{-1 if style.bold else 0},0,0,0,100,100,0,0,1,{style.outline},{style.shadow},2,60,60,{style.margin_v},1
Style: Hook,{style.font},{style.hook_size},{_ass_color(style.hook_color)},{_ass_color(style.hook_color)},{_ass_color(style.hook_box)},{_ass_color(style.hook_box)},-1,0,0,0,100,100,0,0,3,18,0,8,70,70,{style.hook_margin_top},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    hl = _ass_color(style.highlight)
    lines: list[str] = []
    if hook_text:
        lines.append(f"Dialogue: 1,{_ts(0)},{_ts(hook_s)},Hook,,0,0,0,,{_escape(hook_text)}")
    inside = [w for w in words if w.end > clip_start and w.start < clip_end]
    groups = group_words(inside, style)
    for gi, g in enumerate(groups):
        # The line stays on screen until the next group starts (no flicker in short gaps).
        g_end = groups[gi + 1][0].start if gi + 1 < len(groups) else g[-1].end + 0.3
        g_end = min(g_end, g[-1].end + 0.8, clip_end)
        for i, w in enumerate(g):
            start = w.start
            end = g[i + 1].start if i + 1 < len(g) else g_end
            text = ""
            for j, x in enumerate(g):
                t = _escape(x.text.strip())
                if style.uppercase:
                    t = t.upper()
                # Whisper marks word starts with a leading space; tokens without one
                # continue the previous word ("C'" + "est" -> "C'est").
                sep = " " if j > 0 and x.text.startswith(" ") else ""
                text += sep + (f"{{\\c{hl}}}{t}{{\\r}}" if j == i else t)
            lines.append(
                f"Dialogue: 0,{_ts(start - clip_start)},{_ts(end - clip_start)},Cap,,0,0,0,,{text}"
            )
    return header + "\n".join(lines) + "\n"
