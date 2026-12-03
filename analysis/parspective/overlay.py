"""Overlay video: skeleton, stroke phase, tempo and shoulder tilt.

Left panel: current phase and tempo for each completed stroke. Right panel: live shoulder
tilt and each stroke's tilt result. The shoulder line is red at or above the tilt threshold.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .metrics import TiltSeries
from .pose import (
    CONNECTIONS,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PoseSequence,
)
from .result import AnalysisResult, Stroke
from .smoothing import LandmarkSmoother

# BGR colours
_GREEN = (0, 200, 0)
_RED = (0, 0, 255)
_YELLOW = (0, 220, 255)
_WHITE = (255, 255, 255)
_AMBER = (0, 165, 255)
_PANEL = (32, 32, 32)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _phase_label(stroke: Stroke, t_ms: float) -> str | None:
    p = stroke.phases
    if p.takeaway.time_ms <= t_ms < p.top.time_ms:
        return "Backswing"
    if p.top.time_ms <= t_ms < p.impact.time_ms:
        return "Forward swing"
    end = p.finish.time_ms if p.finish else p.impact.time_ms + 300
    if p.impact.time_ms <= t_ms < end:
        return "Follow-through"
    if p.address.time_ms <= t_ms < p.takeaway.time_ms:
        return "Address"
    return None


def _draw_skeleton(frame: np.ndarray, lms: np.ndarray, scale: float) -> None:
    h, w = frame.shape[:2]
    if np.isnan(lms[0, 0]):
        return
    pts = {i: (int(lms[i, 0] * w), int(lms[i, 1] * h)) for i in range(11, 29)}
    thick = max(2, int(4 * scale))
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], _GREEN, thick, cv2.LINE_AA)
    for pt in pts.values():
        cv2.circle(frame, pt, max(3, int(7 * scale)), _RED, -1, cv2.LINE_AA)
    mid = (
        (pts[LEFT_WRIST][0] + pts[RIGHT_WRIST][0]) // 2,
        (pts[LEFT_WRIST][1] + pts[RIGHT_WRIST][1]) // 2,
    )
    cv2.circle(frame, mid, max(4, int(9 * scale)), _YELLOW, -1, cv2.LINE_AA)


def _draw_shoulder_line(frame: np.ndarray, lms: np.ndarray, colour: tuple, scale: float) -> None:
    h, w = frame.shape[:2]
    if np.isnan(lms[LEFT_SHOULDER, 0]) or np.isnan(lms[RIGHT_SHOULDER, 0]):
        return
    a = (int(lms[LEFT_SHOULDER, 0] * w), int(lms[LEFT_SHOULDER, 1] * h))
    b = (int(lms[RIGHT_SHOULDER, 0] * w), int(lms[RIGHT_SHOULDER, 1] * h))
    cv2.line(frame, a, b, colour, max(3, int(6 * scale)), cv2.LINE_AA)


def _draw_panel(
    frame: np.ndarray, lines: list[tuple[str, tuple]], scale: float, right: bool = False
) -> None:
    if not lines:
        return
    fs, th = 0.9 * scale, max(1, int(2 * scale))
    pad, gap = int(14 * scale), int(12 * scale)
    sizes = [cv2.getTextSize(text, _FONT, fs, th)[0] for text, _ in lines]
    line_h = max(s[1] for s in sizes) + gap
    w = max(s[0] for s in sizes) + 2 * pad
    h = line_h * len(lines) + pad
    x0 = frame.shape[1] - pad - w if right else pad
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, pad), (x0 + w, pad + h), _PANEL, -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, dst=frame)  # opaque enough over windows
    y = pad + line_h
    for text, colour in lines:
        cv2.putText(frame, text, (x0 + pad, y), _FONT, fs, colour, th, cv2.LINE_AA)
        y += line_h


def _hud_lines(result: AnalysisResult, t_ms: float) -> list[tuple[str, tuple]]:
    lines: list[tuple[str, tuple]] = []
    for s in result.strokes:
        label = _phase_label(s, t_ms)
        if label:
            lines.append((f"Stroke {s.index}: {label}", _WHITE))
    for s in result.strokes:
        if s.phases.impact.time_ms <= t_ms:
            tempo = s.tempo
            colour = _GREEN if tempo.rating == "in_range" else _AMBER
            lines.append(
                (
                    f"{s.index}. Tempo {tempo.ratio:.1f}:1  "
                    f"({tempo.backswing_ms / 1000:.2f}s back / "
                    f"{tempo.forward_swing_ms / 1000:.2f}s fwd)",
                    colour,
                )
            )
    last_impact = max((s.phases.impact.time_ms for s in result.strokes), default=None)
    summary = result.tempo_summary
    if last_impact is not None and t_ms >= last_impact and summary.consistency:
        colour = _GREEN if summary.consistency == "consistent" else _AMBER
        lines.append(
            (
                f"{summary.consistency.capitalize()}: avg {summary.ratio.mean:.1f}:1 "
                f"(+/-{summary.ratio.sd:.2f})",
                colour,
            )
        )
    return lines


def _tilt_colour(result: AnalysisResult, tilt_deg: float) -> tuple:
    summary = result.shoulder_tilt_summary
    threshold = summary.threshold_deg if summary else 5.0
    return _RED if abs(tilt_deg) >= threshold else _GREEN


def _tilt_lines(
    result: AnalysisResult, tilt: TiltSeries | None, t_ms: float
) -> list[tuple[str, tuple]]:
    """Right panel: live shoulder tilt, then each stroke's tilt change once it's finished."""
    if tilt is None:
        return []
    now = tilt.at(t_ms)
    lines = [(f"Shoulder tilt {now:+.1f} deg", _tilt_colour(result, now))]
    done = [s for s in result.strokes if s.shoulder_tilt and s.phases.impact.time_ms <= t_ms]
    for s in done:
        st = s.shoulder_tilt
        colour = _GREEN if st.rating == "steady" else _AMBER
        lines.append((f"{s.index}. Change {st.change_deg:+.1f} deg ({st.rating})", colour))
    measured = [s for s in result.strokes if s.shoulder_tilt]
    if len(measured) > 1 and len(done) == len(measured):
        steady = sum(s.shoulder_tilt.rating == "steady" for s in measured)
        colour = _GREEN if steady == len(measured) else _AMBER
        lines.append((f"Steady in {steady} of {len(measured)} strokes", colour))
    return lines


def render_overlay(
    video_path: str | Path,
    seq: PoseSequence,
    result: AnalysisResult,
    out_path: str | Path,
    tilt: TiltSeries | None = None,
) -> None:
    """Re-decode the video and write an H.264 MP4 with skeleton, tempo and tilt annotations."""
    import imageio_ffmpeg

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    writer = None
    smoother = LandmarkSmoother(alpha=0.5)
    try:
        idx = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if writer is None:
                h, w = frame.shape[:2]
                writer = imageio_ffmpeg.write_frames(
                    str(out_path),
                    (w, h),
                    pix_fmt_in="bgr24",
                    pix_fmt_out="yuv420p",
                    fps=seq.fps,
                    codec="libx264",
                    macro_block_size=2,
                    output_params=["-movflags", "+faststart"],
                )
                writer.send(None)  # start the generator
            scale = frame.shape[0] / 1080
            if idx < seq.frame_count:

                t_ms = float(seq.timestamps_ms[idx])
                smoothed_landmarks = smoother.smooth(seq.landmarks[idx])
                _draw_skeleton(frame, smoothed_landmarks, scale)
                if tilt is not None:
                    colour = _tilt_colour(result, tilt.at(t_ms))
                    _draw_shoulder_line(frame, smoothed_landmarks, colour, scale)
                _draw_panel(frame, _hud_lines(result, t_ms), scale)
                _draw_panel(frame, _tilt_lines(result, tilt, t_ms), scale, right=True)

            writer.send(np.ascontiguousarray(frame))
            idx += 1
    finally:
        video.release()
        if writer is not None:
            writer.close()
