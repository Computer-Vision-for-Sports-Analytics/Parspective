"""Webcam capture: auto-start in full view, auto-stop out of stance (no real camera needed)."""

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from parspective.camera import (
    BODY_PARTS,
    DEFAULT_MODEL,
    BodyDetector,
    StanceTracker,
    missing_body_parts,
    record_putt,
    wrists_together,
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
    assert detector.calls >= 6  # 5 frames with nobody, then the first full-body frame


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


def _arms(wrist_gap, visibility=0.99):
    """A body with 0.2-wide shoulders and the wrists ``wrist_gap`` apart."""
    return _body(
        i11=(0.6, 0.3, 0.99),
        i12=(0.4, 0.3, 0.99),
        i15=(0.5 + wrist_gap / 2, 0.6, visibility),
        i16=(0.5 - wrist_gap / 2, 0.6, 0.99),
    )


def test_wrists_together():
    assert wrists_together(_arms(0.05), 1280, 720) is True
    assert wrists_together(_arms(0.25), 1280, 720) is False
    assert wrists_together(_arms(0.25, visibility=0.1), 1280, 720) is None  # can't tell
    assert wrists_together(None, 1280, 720) is False  # walked out of view


def _track(*observations):
    tracker = StanceTracker(stance_hold=0.5, release_hold=1.0)
    for now, together in observations:
        tracker.update(together, now)
    return tracker


def test_wrists_apart_before_the_first_stance_dont_stop_it():
    tracker = _track((0, False), (10, False))
    assert not tracker.in_stance and not tracker.released


def test_regripping_doesnt_stop_it():
    tracker = _track((0, True), (1, True), (2, False), (2.8, False), (2.9, True), (5, True))
    assert tracker.in_stance and not tracker.wrists_apart and not tracker.released


def test_getting_out_of_stance_stops_it():
    tracker = _track((0, True), (1, True), (2, False), (2.9, False))
    assert tracker.wrists_apart and not tracker.released
    tracker.update(False, 3.0)
    assert tracker.released


def test_hidden_wrists_keep_the_last_known_state():
    assert not _track((0, True), (1, True), (2, None), (9, None)).released
    assert _track((0, True), (1, True), (2, False), (3, None)).released


def test_recording_stops_out_of_stance_and_drops_the_walk_away(tmp_path):
    class Camera(FakeCamera):
        """100 fps. Frame brightness says what the golfer is doing."""

        def read(self):
            time.sleep(0.01)
            self.reads += 1
            apart = 60 <= self.reads < 70 or self.reads >= 120  # a regrip, then done
            return True, np.full((48, 64, 3), 200 if apart else 0, np.uint8)

    def detector(frame):
        return _arms(0.25 if frame.mean() > 100 else 0.05)

    out = tmp_path / "putt.mp4"
    camera = Camera()
    saved = record_putt(
        camera,
        out,
        countdown_seconds=0,
        record_seconds=20,  # only so a bug can't hang the test
        show=no_key,
        detector=detector,
        hold_seconds=0,
        stance=StanceTracker(stance_hold=0.1, release_hold=0.4),
    )
    assert saved == out
    assert 130 < camera.reads < 400  # kept going through the regrip, stopped by itself
    video = cv2.VideoCapture(str(out))
    bright = []
    while (read := video.read())[0]:
        bright.append(read[1].mean() > 100)
    video.release()
    assert sum(bright[:80]) == 10  # the regrip is in the video, with no frames missing
    assert 115 <= len(bright) <= 130  # the walk away isn't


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
