---
name: clipforge
description: Turns Twitch VODs and YouTube videos into ready-to-post vertical 9:16 clips (TikTok, Reels, Shorts). Finds the moments viewers already clipped or hyped in chat, transcribes locally with word timings, has Claude score each moment and pick the hook, cuts dead air, lays out facecam on top / gameplay below, burns word-by-word captions, adds a bounce + flash + "wink" intro, and normalises audio. Use when the user wants to clip a stream or video, find viral moments in a VOD, make shorts or TikToks from a live, or find which streams in a game or category are worth clipping. Nothing is ever posted: every clip waits for human review.
---

# ClipForge

Self-hosted pipeline: VOD in, scored 9:16 clips out, with a JSON of metadata each (score, reason, hook, title, description, hashtags, risks). It never publishes anything.

All commands run from this skill's folder, with its virtual environment: `.venv/Scripts/clipforge` on Windows, `.venv/bin/clipforge` on Linux and macOS. They are shortened to `clipforge` below.

## Before the first run

1. Check the tools and install what is missing (all free):
   - Python 3.12, `ffmpeg` and `ffprobe` on the PATH, Node.js (JavaScript runtime that yt-dlp needs for YouTube).
   - Twitch chat: TwitchDownloaderCLI (release of `lay295/TwitchDownloader` on GitHub) on the PATH, in `tools/`, or at `CLIPFORGE_TWITCHDL`.
   - NVIDIA GPU optional; without one, set `CLIPFORGE_WHISPER_MODEL=small`.
2. Install the package: `python -m venv .venv` then `pip install -e ".[cuda,dev]"` (drop `cuda` without an NVIDIA GPU).
3. Copy `.env.example` to `.env`. The person fills in their own values: a Twitch application (`TWITCH_CLIENT_ID`, `TWITCH_CLIENT_SECRET`, free at dev.twitch.tv) and, only for `CLIPFORGE_SCORER=api`, an Anthropic API key. Never ask them to paste secrets in the chat, never print `.env`, never commit it.
4. Scoring backend: `CLIPFORGE_SCORER=cli` (default) calls `claude -p` on the logged-in Claude account, no API key; `api` uses `ANTHROPIC_API_KEY`.
5. Run `python -m pytest` to check the setup.

## Workflow

1. **Find what to clip**:
   `clipforge discover --game "Grand Theft Auto VI" --lang en --days 7`
   This ranks the VODs of a game or category by the views of their clips, all channels together. It also says which VODs can be downloaded (subscriber-only VODs cannot). `--save` creates `streamers/<login>.yaml` for each downloadable VOD, with `accord: false` until the streamer agrees.
2. **Preview, no Claude call**:
   `clipforge run <vod-url> -c gta6-en --dry-run`
   This lists the candidate moments with their transcripts.
3. **Make the clips**:
   `clipforge run <vod-url> -c gta6-en --clips 3`
   Only moments Claude scores at or above `seuil_score` (default 7/10) are rendered. Use `--no-score` to render without Claude (sentence-aligned cuts, no hook).
4. **Review** each clip in `data/jobs/<hash>/clips/<id>/` before anything is posted. Each clip has:
   - `<id>.mp4`;
   - `<id>.json` with the score, reason, hook, description per platform and `risques`;
   - `captions.ass`.

   Tell the person:
   - which clips carry risks (`langage`, `droits`, `spoil`, `infos_perso`, `contenu_sexuel`);
   - that streamer consent is required unless a campaign authorises the source.
5. Re-running the same command skips finished steps (download, signals, transcripts, scores, renders). Cached scores cost nothing.

## Profiles

- `campaigns/<id>.yaml` holds everything campaign-specific:
  - language (`auto` = the source's);
  - target duration;
  - score threshold;
  - caption style;
  - layout;
  - intro effect;
  - credit and hashtags;
  - allowed sources.

  Never hard-code these. `gta6-en.yaml` is the global English GTA 6 profile.
- `streamers/<login>.yaml` holds the Twitch identity, consent (`accord`), handles, and the facecam box (`facecam_bbox`, else auto-detected).

## How it decides

- **Signals**:
  - Twitch: clips viewers made, placed on the VOD timeline; views lead, and 0-1 view clips are ignored.
  - Chat hype: rolling z-score of messages and laugh words; bots, links and goodbyes are filtered out; skipped for VODs over 12 h.
  - YouTube: the "most replayed" heatmap.
  - Fallback: audio energy.
- **Transcription**: faster-whisper, local, word timestamps, voice activity detection. Only the candidate windows are transcribed.
- **Download**: Twitch VODs are never downloaded whole, only each candidate window (with a time limit). When a window cannot be downloaded (far into a very long VOD, or a subscriber-only VOD), the public viewer clip covering that moment is used instead; `fichier_source` in the clip's JSON says which.
- **Scoring**: Claude gets 6 frames, the numbered transcript, the viewer clips and their audience rank, and a chat sample. It returns strict JSON with word indexes, so every cut falls between two words.
- **Edit**:
  - hook (start on the strongest line, a cold open, or text on screen for 0-2 s);
  - pauses over 0.5 s shortened, only where ffmpeg also hears silence, so loud game action is kept;
  - two-pass loudness normalisation to -14 LUFS, with a limiter.

## Guardrails

- Never publish, upload or schedule posts. The output stops at files for human review.
- Never bypass access controls (subscriber-only VODs, logins, DRM) or a site's anti-bot measures.
- Never buy or fake views or engagement, and never automate account creation.
- Clip only sources a campaign allows or whose creator agreed. When `accord: false`, say so with every clip.
- Do not change what a streamer meant when cutting.
