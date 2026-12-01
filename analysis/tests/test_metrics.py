import pytest

from parspective.config import TempoConfig
from parspective.metrics import stroke_tempo, tempo_summary
from parspective.phases import StrokePhases

CFG = TempoConfig()


def phases(backswing_ms: float, forward_ms: float, transition_ms: float = 0.0) -> StrokePhases:
    return StrokePhases(
        address_ms=0,
        takeaway_ms=500,
        top_ms=500 + backswing_ms,
        impact_ms=500 + backswing_ms + forward_ms,
        finish_ms=None,
        transition_ms=transition_ms,
        address_position_sw=0,
        backswing_length_sw=0.6,
    )


def test_tempo_fields():
    t = stroke_tempo(phases(900, 450, 120), CFG)
    assert t.backswing_ms == 900
    assert t.forward_swing_ms == 450
    assert t.total_ms == 1350
    assert t.transition_ms == 120
    assert t.ratio == pytest.approx(2.0)
    assert t.rating == "in_range"


@pytest.mark.parametrize(
    ("back", "fwd", "rating"),
    [(900, 450, "in_range"), (800, 600, "low"), (1000, 400, "high"), (880, 400, "in_range")],
)
def test_rating_against_target_band(back, fwd, rating):
    assert stroke_tempo(phases(back, fwd), CFG).rating == rating


def test_summary_no_strokes():
    s = tempo_summary([], CFG)
    assert s.stroke_count == 0 and s.ratio is None and s.consistency is None


def test_summary_single_stroke_has_no_consistency_verdict():
    s = tempo_summary([stroke_tempo(phases(900, 450), CFG)], CFG)
    assert s.stroke_count == 1
    assert s.ratio.sd is None
    assert s.consistency is None
    assert "several strokes" in s.message


def test_summary_consistent():
    tempos = [stroke_tempo(phases(b, f), CFG) for b, f in [(900, 450), (880, 450), (920, 455)]]
    s = tempo_summary(tempos, CFG)
    assert s.consistency == "consistent"
    assert s.ratio.mean == pytest.approx(2.0, abs=0.05)
    assert s.ratio.sd <= CFG.consistency_max_ratio_sd


def test_summary_variable():
    tempos = [stroke_tempo(phases(b, f), CFG) for b, f in [(900, 450), (700, 520), (1000, 380)]]
    s = tempo_summary(tempos, CFG)
    assert s.consistency == "variable"
    assert s.ratio.min < 1.5 < 2.5 < s.ratio.max


# ---------------------------------------------------------------------------------------
# Shoulder tilt (US 05)
# ---------------------------------------------------------------------------------------
import numpy as np  # noqa: E402

from parspective.config import ShoulderTiltConfig  # noqa: E402
from parspective.metrics import (  # noqa: E402
    TiltSeries,
    shoulder_tilt_deg,
    shoulder_tilt_summary,
    stroke_shoulder_tilt,
)
from parspective.pose import LEFT_SHOULDER, RIGHT_SHOULDER  # noqa: E402

TILT = ShoulderTiltConfig()


def _shoulders(left_xy, right_xy):
    lms = np.full((1, 33, 4), np.nan)
    lms[0, LEFT_SHOULDER] = (*left_xy, 0.0, 1.0)
    lms[0, RIGHT_SHOULDER] = (*right_xy, 0.0, 1.0)
    return lms


def _series(fn, end_ms=3000.0, dt=10.0):
    t = np.arange(0.0, end_ms, dt)
    return TiltSeries(t_ms=t, tilt_deg=fn(t), valid=np.ones(len(t), bool), frames_measured=len(t))


def test_level_shoulders_have_zero_tilt():
    assert shoulder_tilt_deg(_shoulders((0.55, 0.5), (0.45, 0.5)), 1920, 1080)[0] == 0


def test_tilt_is_measured_in_pixels():
    # 100 px across and 100 px down is 45 degrees, although the normalized deltas differ.
    lms = _shoulders((0.5 + 100 / 1920, 0.5 + 100 / 1080), (0.5, 0.5))
    assert shoulder_tilt_deg(lms, 1920, 1080)[0] == pytest.approx(45)


def test_tilt_sign_follows_the_lead_shoulder():
    lms = _shoulders((0.55, 0.52), (0.45, 0.5))  # left shoulder lower in the image
    right = shoulder_tilt_deg(lms, 1920, 1080, "right")[0]
    left = shoulder_tilt_deg(lms, 1920, 1080, "left")[0]
    assert right > 0
    assert left == pytest.approx(-right)


def test_missing_shoulder_gives_nan():
    assert np.isnan(shoulder_tilt_deg(_shoulders((np.nan, np.nan), (0.45, 0.5)), 1920, 1080)[0])


def test_stroke_tilt_steady():
    # takeaway 500 ms, top 1400 ms, impact 1850 ms: rock from -2 to +6, back to -1.
    series = _series(lambda t: np.interp(t, [500, 1400, 1850], [-2.0, 6.0, -1.0]))
    st = stroke_shoulder_tilt(phases(900, 450), series, TILT)
    assert (st.address_deg, st.top_deg, st.impact_deg) == (-2.0, 6.0, -1.0)
    assert st.rock_deg == 8.0
    assert st.change_deg == 1.0
    assert st.max_abs_deg == 6.0
    assert st.rating == "steady"


def test_stroke_tilt_shifted_when_shoulders_dont_return():
    series = _series(lambda t: np.interp(t, [500, 1400, 1850], [-2.0, 6.0, 3.0]))
    st = stroke_shoulder_tilt(phases(900, 450), series, TILT)
    assert st.change_deg == 5.0
    assert st.rating == "shifted"
    assert "limit" in st.message


def test_stroke_tilt_skipped_when_shoulders_lost_mid_stroke():
    series = _series(lambda t: np.zeros_like(t))
    series.valid[(series.t_ms > 1000) & (series.t_ms < 1200)] = False
    assert stroke_shoulder_tilt(phases(900, 450), series, TILT) is None


def test_tilt_summary():
    series = _series(lambda t: np.where(t < 1500, 2.0, 6.0))
    steady = stroke_shoulder_tilt(phases(900, 450), _series(lambda t: np.zeros_like(t)), TILT)
    shifted = stroke_shoulder_tilt(
        phases(900, 450), _series(lambda t: np.interp(t, [500, 1850], [0.0, 5.0])), TILT
    )
    s = shoulder_tilt_summary(series, [steady, shifted], TILT)
    assert s.stroke_count == 2
    assert s.steady_count == 1
    assert s.max_abs_deg == 6.0
    assert s.over_threshold_pct == pytest.approx(50, abs=1)
    assert "1 of 2" in s.message


def test_tilt_summary_without_shoulders():
    s = shoulder_tilt_summary(None, [], TILT)
    assert s.frames_measured == 0
    assert s.mean_abs_deg is None
    assert "couldn't be measured" in s.message
