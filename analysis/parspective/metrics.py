"""Stroke metrics: tempo (US 06) and shoulder tilt (US 05).

Tempo ratio = backswing time (takeaway -> top) / forward-swing time (top -> impact).
A ratio near 2:1 is the commonly taught target.

Shoulder tilt = angle of the line between the shoulders from horizontal, measured in pixels
so the video's aspect ratio doesn't distort it (Vadin's US 05 definition). It's signed so
that + means the lead shoulder is lower, for either hand. It's measured on every frame from
the same pose data as tempo, so one run gives both.

All targets and thresholds are provisional (open-questions Q4/Q5) and live in metrics.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from .config import ShoulderTiltConfig, SignalConfig, TempoConfig
from .phases import StrokePhases
from .pose import LEFT_SHOULDER, RIGHT_SHOULDER, PoseSequence
from .result import (
    ShoulderTilt,
    ShoulderTiltSummary,
    Stat,
    Tempo,
    TempoSummary,
    TempoTarget,
)
from .trajectory import Hand, _odd_window


def stroke_tempo(stroke: StrokePhases, config: TempoConfig) -> Tempo:
    backswing, forward = stroke.backswing_ms, stroke.forward_swing_ms
    ratio = backswing / forward
    lo = config.target_ratio - config.target_tolerance
    hi = config.target_ratio + config.target_tolerance
    target = f"target {config.target_ratio:.1f}:1"

    if ratio < lo:
        rating = "low"
        message = (
            f"Tempo {ratio:.1f}:1. The backswing is quick compared with the forward swing "
            f"({target}). Try a slower, smoother takeaway."
        )
    elif ratio > hi:
        rating = "high"
        message = (
            f"Tempo {ratio:.1f}:1. The forward swing is quick compared with the backswing "
            f"({target}). Try not to rush or hit at the ball."
        )
    else:
        rating = "in_range"
        message = f"Tempo {ratio:.1f}:1 is within the {lo:.1f}-{hi:.1f}:1 target band."

    return Tempo(
        backswing_ms=round(backswing, 1),
        forward_swing_ms=round(forward, 1),
        total_ms=round(backswing + forward, 1),
        transition_ms=round(stroke.transition_ms, 1),
        ratio=round(ratio, 3),
        rating=rating,
        message=message,
    )


def _stat(values: list[float], digits: int) -> Stat:
    arr = np.asarray(values, dtype=float)
    sd = round(float(arr.std(ddof=1)), digits) if len(arr) > 1 else None
    return Stat(
        mean=round(float(arr.mean()), digits),
        sd=sd,
        min=round(float(arr.min()), digits),
        max=round(float(arr.max()), digits),
    )


def tempo_summary(tempos: list[Tempo], config: TempoConfig) -> TempoSummary:
    """Consistency across all strokes in the video."""
    n = len(tempos)
    if n == 0:
        return TempoSummary(
            stroke_count=0,
            message="No complete putting stroke was found, so tempo couldn't be measured.",
        )

    ratio = _stat([t.ratio for t in tempos], 3)
    summary = TempoSummary(
        stroke_count=n,
        ratio=ratio,
        backswing_ms=_stat([t.backswing_ms for t in tempos], 1),
        forward_swing_ms=_stat([t.forward_swing_ms for t in tempos], 1),
        total_ms=_stat([t.total_ms for t in tempos], 1),
        message="",
    )
    if n == 1:
        summary.message = (
            "One stroke measured. Record several strokes in a row to see how repeatable "
            "your tempo is."
        )
    elif ratio.sd <= config.consistency_max_ratio_sd:
        summary.consistency = "consistent"
        summary.message = (
            f"Consistent: {n} strokes averaged {ratio.mean:.1f}:1 "
            f"(varied by +/-{ratio.sd:.2f})."
        )
    else:
        summary.consistency = "variable"
        summary.message = (
            f"Variable: {n} strokes ranged from {ratio.min:.1f}:1 to {ratio.max:.1f}:1 "
            f"(+/-{ratio.sd:.2f}). Aim to repeat the same rhythm every stroke."
        )
    return summary


def tempo_target(config: TempoConfig) -> TempoTarget:
    return TempoTarget(
        ratio=config.target_ratio,
        tolerance=config.target_tolerance,
        consistency_max_ratio_sd=config.consistency_max_ratio_sd,
    )


# ----------------------------------------------------------------------------------------
# Shoulder tilt (US 05)
# ----------------------------------------------------------------------------------------


def shoulder_tilt_deg(
    landmarks: np.ndarray, width: int, height: int, hand: Hand = "right"
) -> np.ndarray:
    """Raw tilt per frame in degrees (NaN where a shoulder is missing).

    Normalized coordinates are scaled to pixels first: x and y are fractions of different
    lengths, so an unscaled angle would be wrong on any non-square video. The result is
    folded into -90..90, + when the lead shoulder (left for a right-handed golfer) is lower.
    """
    ls, rs = landmarks[:, LEFT_SHOULDER], landmarks[:, RIGHT_SHOULDER]
    dx = (ls[:, 0] - rs[:, 0]) * width
    dy = (ls[:, 1] - rs[:, 1]) * height  # image y grows downward
    deg = (np.degrees(np.arctan2(dy, dx)) + 90.0) % 180.0 - 90.0
    return deg if hand == "right" else -deg


@dataclass
class TiltSeries:
    """Smoothed shoulder tilt on an even time grid."""

    t_ms: np.ndarray
    tilt_deg: np.ndarray
    valid: np.ndarray  #: False inside shoulder-tracking gaps longer than max_gap_ms
    frames_measured: int

    def at(self, time_ms: float) -> float:
        return float(np.interp(time_ms, self.t_ms, self.tilt_deg))

    def window(self, start_ms: float, end_ms: float) -> np.ndarray:
        return (self.t_ms >= start_ms) & (self.t_ms <= end_ms)


def shoulder_tilt_series(seq: PoseSequence, hand: Hand, signal: SignalConfig) -> TiltSeries | None:
    """Tilt for the whole video, cleaned like the hand signal: gaps filled, then smoothed.

    Returns None if the shoulders were visible in fewer than two frames.
    """
    t = np.asarray(seq.timestamps_ms, dtype=float)
    if len(t) < 2:
        return None
    lms = seq.landmarks
    raw = shoulder_tilt_deg(lms, seq.width, seq.height, hand)
    ok = (
        (lms[:, LEFT_SHOULDER, 3] >= signal.min_visibility)
        & (lms[:, RIGHT_SHOULDER, 3] >= signal.min_visibility)
        & np.isfinite(raw)
    )
    if ok.sum() < 2:
        return None
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        return None

    t_u = np.arange(t[0], t[-1] + dt / 2, dt)
    t_ok = t[ok]
    tilt = np.interp(t_u, t_ok, raw[ok])
    idx = np.clip(np.searchsorted(t_ok, t_u), 1, len(t_ok) - 1)
    nearest = np.minimum(np.abs(t_u - t_ok[idx - 1]), np.abs(t_ok[idx] - t_u))
    valid = nearest <= signal.max_gap_ms / 2

    window = _odd_window(signal.smoothing_window_ms, dt, signal.smoothing_polyorder)
    if len(t_u) >= window:
        tilt = savgol_filter(tilt, window, signal.smoothing_polyorder)
    return TiltSeries(t_ms=t_u, tilt_deg=tilt, valid=valid, frames_measured=int(ok.sum()))


def stroke_shoulder_tilt(
    stroke: StrokePhases, series: TiltSeries, config: ShoulderTiltConfig
) -> ShoulderTilt | None:
    """Tilt at address, top and impact. None if the shoulders were lost mid-stroke."""
    span = series.window(stroke.takeaway_ms, stroke.impact_ms)
    if not span.any() or not series.valid[span].all():
        return None
    address = series.at(stroke.takeaway_ms)
    top = series.at(stroke.top_ms)
    impact = series.at(stroke.impact_ms)
    rock, change = top - address, impact - address
    max_abs = float(np.max(np.abs(series.tilt_deg[span])))
    limit = config.max_change_deg

    if abs(change) <= limit:
        rating = "steady"
        message = (
            f"Shoulders rocked {rock:+.1f}° in the backswing and returned to within "
            f"{abs(change):.1f}° of their address tilt at impact."
        )
    else:
        rating = "shifted"
        message = (
            f"At impact the shoulders were {change:+.1f}° away from their address tilt "
            f"(limit ±{limit:.0f}°). Try to rock them back to where they started."
        )
    return ShoulderTilt(
        address_deg=round(address, 1),
        top_deg=round(top, 1),
        impact_deg=round(impact, 1),
        rock_deg=round(rock, 1),
        change_deg=round(change, 1),
        max_abs_deg=round(max_abs, 1),
        rating=rating,
        message=message,
    )


def shoulder_tilt_summary(
    series: TiltSeries | None, tilts: list[ShoulderTilt], config: ShoulderTiltConfig
) -> ShoulderTiltSummary:
    """Whole-video tilt (as Vadin's script printed it) plus steadiness across strokes."""
    common = {"threshold_deg": config.threshold_deg, "max_change_deg": config.max_change_deg}
    if series is None:
        return ShoulderTiltSummary(
            frames_measured=0,
            message="The shoulders weren't visible, so shoulder tilt couldn't be measured.",
            **common,
        )

    abs_tilt = np.abs(series.tilt_deg[series.valid])
    n = len(tilts)
    steady = sum(t.rating == "steady" for t in tilts)
    summary = ShoulderTiltSummary(
        frames_measured=series.frames_measured,
        mean_abs_deg=round(float(abs_tilt.mean()), 1),
        max_abs_deg=round(float(abs_tilt.max()), 1),
        over_threshold_pct=round(float((abs_tilt >= config.threshold_deg).mean() * 100), 1),
        steady_count=steady,
        stroke_count=n,
        rock_deg=_stat([t.rock_deg for t in tilts], 1) if n else None,
        change_deg=_stat([t.change_deg for t in tilts], 1) if n else None,
        message="",
        **common,
    )
    if n == 0:
        summary.message = (
            f"Shoulder tilt averaged {summary.mean_abs_deg:.1f}° (max "
            f"{summary.max_abs_deg:.1f}°), but no complete stroke was measured."
        )
    else:
        summary.message = (
            f"Shoulders steady in {steady} of {n} strokes (back within "
            f"±{config.max_change_deg:.0f}° of address at impact). Tilt averaged "
            f"{summary.mean_abs_deg:.1f}°, max {summary.max_abs_deg:.1f}°."
        )
    return summary
