"""Clip scoring and hook by Claude (Anthropic API), strict JSON validated by pydantic.

Claude reads the numbered words of a candidate window and returns word INDEXES for the
cut and the cold open, never free timestamps: every cut is between two words by
construction, and the code still validates the indexes (range, order, durations).
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel, Field

from clipforge.models import Word

log = logging.getLogger("clipforge")

PROMPT_VERSION = "p5"  # bump when SYSTEM or the schema changes: cached scores are redone

Risk = Literal["langage", "droits", "spoil", "infos_perso", "contenu_sexuel"]
HookStrategy = Literal["coupe_debut", "cold_open", "texte"]

# $ per million tokens (input, output). Cache reads 5 % of input, cache writes 125 %.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5": (5.0, 25.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-opus-4-8": (5.0, 25.0),
}


class ScoreOut(BaseModel):
    score_0_10: int = Field(description="0 à 10 selon la grille")
    raison_courte: str = Field(description="une phrase")
    standalone: bool = Field(description="compréhensible sans avoir vu le live")
    strategie_hook: HookStrategy
    debut_mot: int = Field(description="index du premier mot du clip")
    fin_mot: int = Field(description="index du dernier mot du clip")
    cold_open_debut_mot: int | None = Field(description="cold_open seulement : premier mot de la chute montrée en tête")
    cold_open_fin_mot: int | None = Field(description="cold_open seulement : dernier mot de la chute montrée en tête")
    hook_text: str = Field(description="8 mots max, dans la langue du clip, fidèle au contenu")
    titre: str
    description: str
    hashtags: list[str]
    risques: list[Risk]


SYSTEM = """Tu es monteur de clips courts (TikTok, Reels, Shorts) pour des streamers. Tu évalues un moment candidat extrait d'un live et tu décides comment le couper.

Entrée : le contexte (jeu, streamer, titre du live, signaux qui ont repéré le moment : clips faits par les viewers avec leurs titres, messages du chat), quelques images du live prises à des instants donnés (en secondes depuis le début de la fenêtre, même repère que la transcription ; webcam du streamer et jeu), puis la transcription numérotée, un mot par ligne : `index | secondes depuis le début de la fenêtre | mot`. Les images montrent l'action du jeu que la parole ne dit pas : sers-t'en pour juger le moment et placer la mise en place et la chute. Entre deux images tu ne vois rien : ne suppose pas d'action qu'aucun indice ne montre.

Public visé : des fans du jeu et du streamer qui scrollent, sans avoir vu ce live. Ils connaissent le jeu et le streamer, pas ce qui s'est passé avant dans le live.

Grille de score (0-10) :
- Haut : drame, surprise, gros rire, exploit ou fail spectaculaire, bug drôle, histoire complète avec mise en place et chute, réaction forte, opinion tranchée.
- Bas : discussion plate, menu ou personnalisation sans enjeu, vote du chat, contexte manquant, silence, lecture de dons/abonnements, sujet sensible.
- 7 ou plus : ce public comprend l'enjeu dans le clip lui-même et a envie de regarder jusqu'au bout.

Repère d'audience (`audience` dans le contexte) : les clips faits par les viewers pendant le live sont la meilleure preuve que le moment a plu. `rang_du_moment` = place du clip le plus vu de ce moment parmi tous les clips du live (1 = le plus vu).
- Rang 1 à 3 : le moment vaut au moins 7, sauf défaut précis que tu nommes dans `raison_courte` (incompréhensible même avec les images et la transcription, chute absente de la fenêtre, risque grave).
- Rang 4 à 10 : un bon indice ; 7 si le moment se comprend seul.
- Sans clip vu (signal du chat ou de l'audio) : juge sur le contenu seul.
Ce repère ne remonte jamais un moment plat, une lecture de dons ou un vote du chat : il corrige seulement ce que tu ne peux pas voir (l'action entre les images, l'ambiance du live).

Découpe :
- `debut_mot` / `fin_mot` : le clip garde la mise en place nécessaire et se termine juste après la chute ou la réaction. Durée cible indiquée dans le contexte. Ne commence pas au milieu d'une phrase.
- Hook (l'enjeu doit être compris dans les 2 premières secondes), choisis UNE stratégie :
  - `coupe_debut` : le clip démarre directement sur la phrase la plus forte (débute `debut_mot` dessus).
  - `cold_open` : 1 à 2 s de la chute (`cold_open_debut_mot`..`cold_open_fin_mot`, à l'intérieur du clip) sont montrées en tête, puis le clip reprend à `debut_mot`.
  - `texte` : le début reste tel quel, `hook_text` est incrusté de 0 à 2 s.
  Mets `cold_open_debut_mot` et `cold_open_fin_mot` à null sauf pour `cold_open`.
- `hook_text` : 8 mots maximum, vrai et fidèle à ce qui se passe. Pas de promesse que le clip ne tient pas, pas de rage bait.
- Ne change jamais le sens de ce que dit le streamer.

Langue : `hook_text`, `titre`, `description` et `hashtags` sont écrits dans la langue `langue` du contexte (code ISO : en = anglais, fr = français, es = espagnol...), celle du public du clip, même si ces instructions sont en français. `raison_courte` reste en français.

Métadonnées : `titre` court, `description` d'une ou deux phrases, `hashtags` pertinents (sans le #). `risques` : `langage` (insultes, grossièretés fortes), `droits` (musique protégée audible, contenu d'un tiers), `spoil` (révèle l'histoire du jeu), `infos_perso` (nom réel, adresse, numéro, infos privées), `contenu_sexuel` (nudité, strip-club, allusions sexuelles appuyées : souvent limité ou retiré par TikTok/Instagram/YouTube)."""


def format_words(words: list[Word], window_start: float) -> str:
    return "\n".join(f"{i} | {w.start - window_start:.1f} | {w.text.strip()}" for i, w in enumerate(words))


def build_user_message(words: list[Word], window_start: float, context: dict) -> str:
    return (
        "## Contexte\n"
        + json.dumps(context, ensure_ascii=False, indent=1)
        + "\n\n## Transcription\n"
        + format_words(words, window_start)
    )


def build_content(words: list[Word], window_start: float, context: dict,
                  frames: list[tuple[float, str]] | None = None) -> list[dict]:
    """Message content blocks: context, labelled JPEG frames (t, base64), transcript."""
    blocks: list[dict] = [{"type": "text", "text": "## Contexte\n" + json.dumps(context, ensure_ascii=False, indent=1)}]
    if frames:
        blocks.append({"type": "text", "text": "## Images du live"})
        for t, b64 in frames:
            blocks.append({"type": "text", "text": f"Image à t={t - window_start:.1f} s"})
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
    blocks.append({"type": "text", "text": "## Transcription\n" + format_words(words, window_start)})
    return blocks


def estimate_cost(model: str, usage) -> float:
    pin, pout = PRICES.get(model, PRICES["claude-opus-5-5"])
    inp = getattr(usage, "input_tokens", 0) or 0
    out = getattr(usage, "output_tokens", 0) or 0
    cr = getattr(usage, "cache_read_input_tokens", 0) or 0
    cw = getattr(usage, "cache_creation_input_tokens", 0) or 0
    return (inp * pin + cr * pin * 0.05 + cw * pin * 1.25 + out * pout) / 1_000_000


class ScoreError(RuntimeError):
    pass


def score_candidate(words: list[Word], window_start: float, context: dict, model: str, effort: str,
                    backend: str = "cli", frames: list[tuple[float, str]] | None = None
                    ) -> tuple[ScoreOut | None, dict]:
    """Returns (result or None if refused, usage record).

    backend "cli": the `claude` command line in print mode, billed to the logged-in
    Claude subscription (no API key). backend "api": Anthropic API with ANTHROPIC_API_KEY.
    `frames`: (source time, base64 JPEG) shown to Claude with the transcript."""
    content = build_content(words, window_start, context, frames)
    if backend == "cli":
        return score_candidate_cli(content, model, effort)
    import anthropic

    client = anthropic.Anthropic()
    response = client.beta.messages.parse(
        model=model,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # on a safety refusal, the API retries on a fallback model
        system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        output_config={"effort": effort},
        messages=[{"role": "user", "content": content}],
        output_format=ScoreOut,
    )
    served = response.model
    usage = response.usage
    record = {
        "model": served,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
        "cout_estime_usd": round(estimate_cost(served, usage), 5),
        "stop_reason": response.stop_reason,
        "request_id": getattr(response, "_request_id", None),
    }
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        record["refus"] = getattr(details, "category", None) if details else None
        return None, record
    if response.parsed_output is None:
        raise ScoreError(f"réponse sans JSON exploitable (stop_reason={response.stop_reason})")
    return response.parsed_output, record


# --------------------------------------------------------------------------- subscription (CLI)


def score_candidate_cli(content: list[dict], model: str, effort: str,
                        timeout_s: int = 300) -> tuple[ScoreOut | None, dict]:
    """Score through `claude -p`, which uses the user's logged-in Claude account.

    Measured: with the default setup the CLI loads ~150k tokens of tools / plugins / skills
    per call; the flags below bring it to ~1.5k. No tools, no MCP, no skills, no settings,
    no session saved, empty working folder (no CLAUDE.md picked up). The message goes in
    as stream-json so it can carry images (~500 tokens per 768 px frame)."""
    import shutil
    import subprocess
    import tempfile

    exe = shutil.which("claude")
    if not exe:
        raise ScoreError("commande `claude` introuvable : installer Claude Code et s'y connecter (claude), "
                         "ou mettre CLIPFORGE_SCORER=api avec ANTHROPIC_API_KEY")
    schema = json.dumps(ScoreOut.model_json_schema())
    with tempfile.TemporaryDirectory(prefix="clipforge_cc_") as tmp:
        sys_file = f"{tmp}/system.txt"
        with open(sys_file, "w", encoding="utf-8") as f:
            f.write(SYSTEM)
        cmd = [exe, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--json-schema", schema, "--tools", "",
               "--system-prompt-file", sys_file, "--no-session-persistence", "--strict-mcp-config",
               "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands", "--setting-sources", "",
               "--model", model, "--effort", effort]
        msg = {"type": "user", "message": {"role": "user", "content": content}}
        proc = subprocess.run(cmd, input=json.dumps(msg) + "\n", cwd=tmp,
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
    results = []
    for line in proc.stdout.splitlines():
        if line.startswith("{"):
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "result":
                results.append(ev)
    if not results:
        raise ScoreError(f"`claude -p` a échoué (code {proc.returncode}) : {(proc.stderr or proc.stdout)[-500:]}")
    data = results[-1]
    usage = data.get("usage", {})
    record = {
        "model": next(iter(data.get("modelUsage", {})), model),
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
        "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0),
        # Subscription: nothing is billed per call; this is the list-price equivalent.
        "cout_estime_usd": round(float(data.get("total_cost_usd") or 0), 5),
        "backend": "cli (abonnement)",
        "stop_reason": data.get("stop_reason"),
        "request_id": data.get("session_id"),
    }
    if data.get("is_error"):
        raise ScoreError(f"`claude -p` erreur : {str(data.get('result'))[:400]}")
    out = data.get("structured_output")
    if out is None:
        record["refus"] = data.get("terminal_reason")
        return None, record
    return ScoreOut(**out), record
