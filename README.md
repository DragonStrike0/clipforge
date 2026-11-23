# ClipForge

A Claude skill and a Python command-line tool: it turns Twitch VODs and YouTube videos into vertical 9:16 clips for TikTok, Reels and Shorts. Nothing is ever posted: every clip waits for human review.

```
clipforge discover --game "Grand Theft Auto VI" --lang en     # which lives went viral, which VODs are downloadable
clipforge run https://www.twitch.tv/videos/<id> -c gta6-en    # scored, captioned, ready-to-review clips
```

## What it does

1. **Finds the moments**:
   - Twitch: clips viewers made, ranked by views, and chat hype peaks.
   - YouTube: the "most replayed" heatmap.
   - Fallback: audio energy.

   For Twitch, only the candidate windows are downloaded, never the whole VOD. If a window cannot be downloaded (far into a very long VOD, or a subscriber-only VOD), the public viewer clip of that moment is used instead.
2. **Transcribes** them locally with faster-whisper, with word-level timestamps (GPU if available).
3. **Scores** each moment with Claude, out of 10. Claude gets the transcript, 6 frames, the viewer clips and their audience rank, and a chat sample. It returns strict JSON: score, reason, cut and hook (as word indexes), title, description, hashtags and risks. Moments under the threshold (default 7) are dropped.
4. **Edits**:
   - Hook: start on the strongest line, a cold open, or text on screen.
   - Pauses: those over 0.5 s are shortened, but only where ffmpeg also hears silence.
   - Layout: facecam on top, gameplay below (zone per streamer, or detected).
   - Captions: word by word, active word highlighted.
   - Intro: a bounce, a white flash and a synthesised "wink" sound.
   - Sound: two-pass loudness normalisation to -14 LUFS, H.264/AAC at 30 fps.
5. **Writes** one `.mp4`, one `.json` of metadata and the `.ass` captions per clip, for review.

## Setup

Requirements, all free:
- Python 3.12, `ffmpeg` and `ffprobe` on the PATH, Node.js.
- TwitchDownloaderCLI for Twitch chat.
- Optional: an NVIDIA GPU.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[cuda,dev]"   # Windows: .venv\Scripts\pip ; drop "cuda" without an NVIDIA GPU
cp .env.example .env                     # then fill in your own values
.venv/bin/python -m pytest
```

Scoring:
- `CLIPFORGE_SCORER=cli` (default) runs `claude -p` on your logged-in Claude account.
- `CLIPFORGE_SCORER=api` uses `ANTHROPIC_API_KEY`.

The Twitch signals need a free Twitch application: `TWITCH_CLIENT_ID` and `TWITCH_CLIENT_SECRET` from dev.twitch.tv.

### As a Claude skill

Put this folder in your skills directory, for example `~/.claude/skills/clipforge`. Claude reads `SKILL.md` and drives the commands.

## Configuration

- `campaigns/<id>.yaml`:
  - language (`auto` = the source's);
  - target duration;
  - score threshold;
  - caption style;
  - layout;
  - intro;
  - credit line and hashtags;
  - allowed sources.
- `streamers/<login>.yaml`: Twitch identity, consent, social handles, facecam box.
- `.env`: secrets and machine settings; see `.env.example`.

## Rules it follows

- It never posts, uploads or schedules anything.
- It never bypasses access controls: subscriber-only VODs are reported, not downloaded.
- It never fakes views or engagement.
- Clip only content you are allowed to clip: a campaign that lists the source, or the creator's consent. Each clip's metadata carries the consent state and the risks Claude flagged.
