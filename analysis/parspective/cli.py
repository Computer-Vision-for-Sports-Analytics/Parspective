"""Command-line interface.

python -m parspective record --hand right             # record with the webcam + analyze
python -m parspective analyze putt.mp4 --hand right   # analyze an existing video
"""

from __future__ import annotations

import sys
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer

from .config import load_config
from .result import AnalysisResult

app = typer.Typer(add_completion=False, help="Parspective Mobile: single-camera putting analysis.")


class HandOption(str, Enum):
    right = "right"
    left = "left"


@app.callback()
def _main() -> None:
    """Parspective Mobile: single-camera putting analysis."""


def _tilt_report(result: AnalysisResult) -> list[str]:
    summary = result.shoulder_tilt_summary
    if summary is None:
        return []
    lines = ["", "Shoulder tilt (degrees; + = lead shoulder lower)"]
    if any(s.shoulder_tilt for s in result.strokes):
        lines.append(
            f"{'Stroke':<8}{'Address':>9}{'Top':>8}{'Impact':>8}{'Rock':>8}{'Change':>8}"
            f"{'Max':>7}  Rating"
        )
        for s in result.strokes:
            st = s.shoulder_tilt
            if st is None:
                lines.append(f"{s.index:<8}{'not measured':>18}")
                continue
            lines.append(
                f"{s.index:<8}{st.address_deg:>+9.1f}{st.top_deg:>+8.1f}{st.impact_deg:>+8.1f}"
                f"{st.rock_deg:>+8.1f}{st.change_deg:>+8.1f}{st.max_abs_deg:>7.1f}  {st.rating}"
            )
        lines.append("")
        lines.extend(
            f"  {s.index}. {s.shoulder_tilt.message}" for s in result.strokes if s.shoulder_tilt
        )
        lines.append("")
    lines.append(summary.message)
    if summary.over_threshold_pct is not None:
        lines.append(
            f"(|tilt| >= {summary.threshold_deg:.0f}° in {summary.over_threshold_pct:.0f}% of "
            f"the video; provisional steady limit ±{summary.max_change_deg:.0f}° change.)"
        )
    return lines


def format_report(result: AnalysisResult) -> str:
    """Human-readable tempo and shoulder-tilt report for the terminal."""
    v = result.video
    lines = [
        f"{v.filename}: {result.hand}-handed, {v.frame_count} frames, "
        f"{v.duration_ms / 1000:.1f} s, {v.fps:.1f} fps "
        f"(pose found in {result.pose.detection_rate:.0%} of frames)",
        "",
    ]
    if result.strokes:
        lines.append(
            f"{'Stroke':<8}{'Backswing':>11}{'Forward':>10}{'Total':>9}{'Tempo':>9}  Rating"
        )
        for s in result.strokes:
            t = s.tempo
            lines.append(
                f"{s.index:<8}{t.backswing_ms / 1000:>10.2f}s{t.forward_swing_ms / 1000:>9.2f}s"
                f"{t.total_ms / 1000:>8.2f}s{t.ratio:>7.2f}:1  {t.rating.replace('_', ' ')}"
            )
        lines.append("")
        for s in result.strokes:
            lines.append(f"  {s.index}. {s.tempo.message}")
        lines.append("")
    lines.append(result.tempo_summary.message)
    target = result.tempo_target
    lines.append(
        f"(Provisional target {target.ratio:.1f}:1 +/- {target.tolerance:.1f}; "
        f"consistent if ratio SD <= {target.consistency_max_ratio_sd:.2f}.)"
    )
    lines.extend(_tilt_report(result))
    if result.warnings:
        lines.append("")
        lines.extend(f"Warning: {w}" for w in result.warnings)
    return "\n".join(lines)


@app.command()
def analyze(
    video: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Putting video.")],
    hand: Annotated[HandOption, typer.Option(help="Golfer's handedness.")] = HandOption.right,
    out_dir: Annotated[
        Path | None,
        typer.Option(help="Folder for result.json and overlay.mp4 [default: results/<video name>]"),
    ] = None,
    out: Annotated[
        Path | None, typer.Option(help="Write the result JSON here instead of OUT_DIR.")
    ] = None,
    overlay: Annotated[
        Path | None, typer.Option(help="Write the overlay MP4 here instead of OUT_DIR.")
    ] = None,
    no_overlay: Annotated[
        bool, typer.Option("--no-overlay", help="Skip the overlay video (faster).")
    ] = False,
    landmarks_csv: Annotated[
        Path | None, typer.Option(help="Write per-frame pose landmarks as CSV here.")
    ] = None,
    config: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="Alternative metrics.yaml.")
    ] = None,
    model: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="Explicit .task model file.")
    ] = None,
) -> None:
    """Analyze one putting video and report stroke tempo and shoulder tilt.

    By default the result JSON and overlay video are written to results/<video name>/.
    """
    _analyze_and_report(
        video, hand, out_dir, out, overlay, no_overlay, landmarks_csv, config, model
    )


def _analyze_and_report(
    video: Path,
    hand: HandOption,
    out_dir: Path | None,
    out: Path | None,
    overlay: Path | None,
    no_overlay: bool,
    landmarks_csv: Path | None,
    config: Path | None,
    model: Path | None,
) -> Path | None:
    """Run the analysis, write the outputs and print the report. Returns the overlay path."""
    from .pipeline import analyze as run

    out_dir = out_dir or Path("results") / video.stem
    out = out or out_dir / "result.json"
    overlay = None if no_overlay else (overlay or out_dir / "overlay.mp4")
    for path in (out, overlay):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    result = run(
        video,
        hand=hand.value,
        config=load_config(config),
        overlay_path=overlay,
        landmarks_csv=landmarks_csv,
        model_path=model,
    )
    out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    typer.echo(format_report(result))
    typer.echo(f"\nResult JSON: {out}")
    if overlay:
        typer.echo(f"Overlay video: {overlay}")
    return overlay


def _open_file(path: Path) -> None:
    """Open a file with the default app (the video player, for the overlay)."""
    import os
    import subprocess

    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(path)], check=False)


@app.command()
def record(
    hand: Annotated[HandOption, typer.Option(help="Golfer's handedness.")] = HandOption.right,
    seconds: Annotated[float, typer.Option(help="How long to record.")] = 6.0,
    camera: Annotated[int, typer.Option(help="Camera number (try 1 if 0 fails).")] = 0,
    video: Annotated[
        Path | None,
        typer.Option(help="Where to save the recording [default: samples/my_putt.mp4]"),
    ] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option(help="Folder for result.json and overlay.mp4 [default: results/<video name>]"),
    ] = None,
    no_overlay: Annotated[
        bool, typer.Option("--no-overlay", help="Skip the overlay video (faster).")
    ] = False,
    no_open: Annotated[
        bool, typer.Option("--no-open", help="Don't open the overlay video when done.")
    ] = False,
    config: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="Alternative metrics.yaml.")
    ] = None,
) -> None:
    """Record a putt with the webcam, then analyze it: everything in one command.

    Back into view: once your whole body is visible, a 3-second countdown starts on its
    own, then it records. Tempo and shoulder tilt are reported and the overlay video opens.
    """
    from . import camera as cam

    if not cam.ask_permission():
        typer.echo("Camera access not allowed. Nothing was recorded.")
        raise typer.Exit()
    try:
        saved = cam.capture_putt(video or cam.DEFAULT_OUTPUT, seconds, camera)
    except RuntimeError as error:
        typer.echo(str(error))
        raise typer.Exit(1) from error
    if saved is None:
        typer.echo("Quit. Nothing was recorded.")
        raise typer.Exit()

    typer.echo(f"Saved your putt to {saved}. Analyzing...\n")
    overlay = _analyze_and_report(saved, hand, out_dir, None, None, no_overlay, None, config, None)
    if overlay and not no_open:
        _open_file(overlay)


if __name__ == "__main__":
    app()
