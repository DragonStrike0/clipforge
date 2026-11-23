"""`clipforge` command line."""

from __future__ import annotations

import logging

import typer

from clipforge.campaigns.loader import load_campaign
from clipforge.config import get_settings
from clipforge.pipeline import RunOptions, run as run_pipeline

app = typer.Typer(add_completion=False, help="ClipForge : VOD / podcast -> clips verticaux 9:16.")


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(levelname)s %(message)s")


@app.command()
def run(
    url: str = typer.Argument(..., help="URL YouTube (Twitch au jalon 3)"),
    campaign: str = typer.Option(..., "--campaign", "-c", help="id de campaigns/<id>.yaml"),
    clips: int = typer.Option(3, help="nombre de clips à rendre"),
    top_n: int = typer.Option(15, "--top", help="candidats gardés après fusion"),
    dry_run: bool = typer.Option(False, "--dry-run", help="signaux + transcription, s'arrête avant l'appel Claude et le rendu"),
    no_score: bool = typer.Option(False, "--no-score", help="sans Claude : coupes sur les phrases, pas de hook ni de rejet"),
) -> None:
    """Télécharge, détecte les moments forts, transcrit, note avec Claude et rend les clips."""
    settings = get_settings()
    camp = load_campaign(settings.campaigns_dir, campaign)
    res = run_pipeline(url, camp, settings,
                       RunOptions(top_n=top_n, clips=clips, dry_run=dry_run, score=not no_score))
    for w in res.warnings:
        typer.secho(f"ATTENTION : {w}", fg="yellow")
    typer.echo(f"Dossier du job : {res.job_dir}")
    for c in res.candidates:
        typer.echo(f"  {c.id}  {c.start:8.1f}-{c.end:8.1f} s  signaux={c.score:.2f}  {c.text[:70]}")
    for cid, why in res.rejected:
        typer.secho(f"  rejeté {cid} : {why}", fg="red")
    for p in res.clips:
        typer.secho(f"  clip : {p}", fg="green")
    if res.cost_usd:
        typer.echo(f"Coût Claude estimé (cumul de la vidéo) : {res.cost_usd:.3f} $")


@app.command()
def discover(
    game: str = typer.Option("Grand Theft Auto VI", "--game", "-g", help="jeu ou catégorie Twitch"),
    lang: str = typer.Option("en", "--lang", help="langue des clips (en, fr, es...) ; vide = toutes"),
    days: int = typer.Option(7, help="période analysée"),
    top: int = typer.Option(10, help="nombre de VODs affichés"),
    save: bool = typer.Option(False, "--save", help="créer streamers/<login>.yaml pour les VODs accessibles"),
) -> None:
    """Classe les VODs d'un jeu selon les vues de leurs clips, et teste s'ils sont téléchargeables."""
    from clipforge.discover import check_access, save_streamer, top_vods
    from clipforge.ingest.twitch_api import Helix

    settings = get_settings()
    picks = top_vods(Helix(), game, lang or None, days=days, top=top)
    if not picks:
        typer.echo("Aucun VOD trouvé (clips sans VOD, ou langue trop restrictive).")
        raise typer.Exit(1)
    for i, p in enumerate(picks, 1):
        check_access(p, settings)
        state = "OK" if p.accessible else f"bloqué ({p.reason})"
        typer.secho(f"{i:2d}. {p.channel_name:<18} {p.clip_views:>8} vues / {p.clips:>3} clips  "
                    f"{p.duration or '?':>10}  {state}", fg="green" if p.accessible else "red")
        typer.echo(f"    {p.url}  {(p.title or '')[:70]}")
        for t in p.top_clip_titles:
            typer.echo(f"      - {t[:80]}")
        if save and p.accessible:
            save_streamer(p, settings.streamers_dir)
    typer.echo("Rappel : sans campagne qui l'autorise, demander l'accord du streamer avant de publier.")


if __name__ == "__main__":
    app()
