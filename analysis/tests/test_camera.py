"""Webcam capture: auto-start when the whole body is in view (no real camera needed)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from parspective.camera import (
    BODY_PARTS,
    DEFAULT_MODEL,
    BodyDetector,
    missing_body_parts,
    record_putt,
)

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "putt.mp4"


def _body(**overrides):
    """33 landmarks, all visible and inside the frame; override some by index."""
    lms = [(0.5, 0.5, 0.99)] * 33
    for i, value in overrides.items():
        lms[int(i.lstrip("i"))] = value
    return lms


class FakeCamera:
    def __init__(self):
        self.reads = 0

    def read(self):
        self.reads += 1
        return True, np.zeros((48, 64, 3), np.uint8)


class FakeDetector:
    """Nobody in view for the first ``hidden`` frames, then the whole body."""

    def __init__(self, hidden: int):
        self.calls = 0
        self.hidden = hidden

    def __call__(self, frame):
        self.calls += 1
        return None if self.calls <= self.hidden else _body()


def no_key(frame, text="", color=None):
    return 255


def test_whole_body_visible():
    assert missing_body_parts(_body()) == []


def test_nobody_in_view():
    assert missing_body_parts(None) == list(BODY_PARTS)


def test_feet_hidden_by_low_visibility():
    assert missing_body_parts(_body(i27=(0.5, 0.95, 0.2))) == ["feet"]


def test_feet_cut_off_at_the_bottom_edge():
    assert missing_body_parts(_body(i28=(0.5, 1.02, 0.9))) == ["feet"]


def test_several_parts_missing():
    assert missing_body_parts(_body(i0=(0.5, -0.1, 0.9), i15=(0.5, 0.5, 0.1))) == [
        "head",
        "hands",
    ]


def test_recording_starts_on_its_own_once_in_view(tmp_path):
    out = tmp_path / "putt.mp4"
    detector = FakeDetector(hidden=5)
    saved = record_putt(
        FakeCamera(),
        out,
        countdown_seconds=0,
        record_seconds=0.05,
        show=no_key,
        detector=detector,
        hold_seconds=0,
    )
    assert saved == out
    assert out.stat().st_size > 0
    assert detector.calls == 6  # 5 frames with nobody, then the first full-body frame


def test_quit_before_anyone_steps_in(tmp_path):
    def press_q(frame, text="", color=None):
        return ord("q")

    out = tmp_path / "putt.mp4"
    assert record_putt(FakeCamera(), out, show=press_q, detector=FakeDetector(99)) is None
    assert not out.exists()


def test_space_still_starts_without_a_detector(tmp_path):
    def press_space(frame, text="", color=None):
        return ord(" ")

    out = tmp_path / "putt.mp4"
    saved = record_putt(
        FakeCamera(), out, countdown_seconds=0, record_seconds=0.05, show=press_space
    )
    assert saved == out


@pytest.mark.skipif(
    not (SAMPLE.is_file() and DEFAULT_MODEL.is_file()), reason="needs sample video + model"
)
def test_real_detector_sees_the_whole_golfer():
    video = cv2.VideoCapture(str(SAMPLE))
    ok, frame = video.read()
    video.release()
    assert ok
    detector = BodyDetector()
    try:
        assert missing_body_parts(detector(frame)) == []
        assert missing_body_parts(detector(np.zeros_like(frame))) == list(BODY_PARTS)
    finally:
        detector.close()
