"""PUTTR camera: record your putts with your laptop's webcam.

User story: As a PUTTR user, I want to be able to allow the app to access my camera
so that I can record the data from my putt.

Run it from the repo root:
    python -m parspective record --hand right             # record AND analyze, one command
    python analysis/parspective/camera.py                 # record only
    python analysis/parspective/camera.py --seconds 30    # also stop after 30 s at most

What happens:
  1. It asks you to allow camera access
  2. A preview window opens. Back into view until your whole body is visible: the screen
     tells you what it can't see yet (for example your feet).
  3. Once your whole body has been in view for a moment, a 3-second countdown starts on
     its own, then it records. SPACE starts it manually; Q quits.
  4. Putt as many times as you like. Recording stops when you get out of your stance, i.e.
     your wrists come apart for a moment. SPACE or Q also stops it.
  5. The video is saved to samples/my_putt.mp4, ready for the analysis:
         python -m parspective analyze samples/my_putt.mp4 --hand right
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "samples" / "my_putt.mp4"
# The fast "lite" pose model is plenty for checking that someone is in frame and in stance.
DEFAULT_MODEL = PROJECT_ROOT / "analysis" / "models" / "pose_landmarker_lite.task"
COUNTDOWN_SECONDS = 3
FULL_BODY_HOLD_SECONDS = 1.0  # in full view this long before the countdown starts
WINDOW_NAME = "PUTTR camera (SPACE = start/stop, Q = quit)"

# Stance = wrists close together. The distance is in shoulder widths, so it doesn't depend on
# how far away the golfer is. In our sample putts it never goes above 0.5.
WRISTS_APART_SW = 0.8
STANCE_HOLD_SECONDS = 0.5  # wrists together this long = in stance
RELEASE_HOLD_SECONDS = 1.0  # wrists apart this long = done (ignores a quick regrip)

# Body parts that must be in view, as MediaPipe pose landmark indices.
BODY_PARTS = {
    "head": (0,),
    "shoulders": (11, 12),
    "hands": (15, 16),
    "hips": (23, 24),
    "knees": (25, 26),
    "feet": (27, 28),
}
MIN_VISIBILITY = 0.6  # MediaPipe's confidence that a landmark is visible
EDGE_MARGIN = 0.01  # landmarks this close to the frame edge count as cut off

_GREEN, _RED, _YELLOW = (0, 200, 0), (0, 0, 255), (0, 255, 255)


def ask_permission() -> bool:
    """Ask the user to allow camera access. Returns True if they said yes."""
    answer = input("PUTTR would like to use your camera to record your putt. Allow? [y/n] ")
    return answer.strip().lower() in ("y", "yes")


# Asks for 720p, if the camera can't do it OpenCV uses the closest size it can.
def open_camera(index: int = 0) -> cv2.VideoCapture:
    """Open the webcam. Camera 0 is usually the laptop's built-in one."""
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open camera {index}. Things to check:\n"
            "  - Close other apps using the camera (Zoom, Teams, a browser tab).\n"
            "  - Windows: Settings > Privacy & security > Camera > turn on\n"
            "    'Let desktop apps access your camera'.\n"
            "  - Mac: System Settings > Privacy & Security > Camera > turn on your terminal app.\n"
            "  - Try another camera with --camera 1."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return camera


class BodyDetector:
    """Runs MediaPipe pose on live frames. Call it with a BGR frame.

    Returns a list of (x, y, visibility) for the 33 landmarks, or None if nobody is found.
    """

    def __init__(self, model_path: Path = DEFAULT_MODEL):
        import mediapipe as mp  # imported here: heavy, and only needed for auto-start/stop

        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Pose model not found at {model_path}. Run: python scripts/download_models.py"
            )
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self._mp = mp
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._start = time.monotonic()
        self._last_ts = -1

    def __call__(self, frame) -> list[tuple[float, float, float]] | None:
        # VIDEO mode needs strictly increasing millisecond timestamps.
        ts = max(self._last_ts + 1, int((time.monotonic() - self._start) * 1000))
        self._last_ts = ts
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts)
        if not result.pose_landmarks:
            return None
        return [(lm.x, lm.y, lm.visibility) for lm in result.pose_landmarks[0]]

    def close(self) -> None:
        self._landmarker.close()


def missing_body_parts(
    landmarks: list[tuple[float, float, float]] | None,
    min_visibility: float = MIN_VISIBILITY,
    margin: float = EDGE_MARGIN,
) -> list[str]:
    """Names of the body parts that aren't fully in view. Empty means the whole body is."""
    if landmarks is None:
        return list(BODY_PARTS)
    missing = []
    for part, indices in BODY_PARTS.items():
        for i in indices:
            x, y, visibility = landmarks[i]
            inside = margin <= x <= 1 - margin and margin <= y <= 1 - margin
            if visibility < min_visibility or not inside:
                missing.append(part)
                break
    return missing


def wrists_together(
    landmarks: list[tuple[float, float, float]] | None, width: int, height: int
) -> bool | None:
    """Whether the wrists are close together, as in a putting stance.

    None means we can't tell (a wrist or shoulder is hidden). Nobody in view counts as apart.
    """
    if landmarks is None:
        return False
    if any(landmarks[i][2] < MIN_VISIBILITY for i in (11, 12, 15, 16)):
        return None

    def distance(a: int, b: int) -> float:
        (xa, ya, _), (xb, yb, _) = landmarks[a], landmarks[b]
        return math.hypot((xa - xb) * width, (ya - yb) * height)

    return distance(15, 16) < WRISTS_APART_SW * distance(11, 12)


class StanceTracker:
    """Notices when the golfer takes their stance, and when they get out of it again.

    Wrists that are apart before the first stance don't count, so there's no rush to get
    into position once recording starts.
    """

    def __init__(
        self,
        stance_hold: float = STANCE_HOLD_SECONDS,
        release_hold: float = RELEASE_HOLD_SECONDS,
    ):
        self.stance_hold = stance_hold
        self.release_hold = release_hold
        self.in_stance = False  # has taken a stance; stays True once it is
        self.released = False  # got out of the stance: stop recording
        self._together: bool | None = None
        self._since = 0.0  # when the wrists last came together or apart

    @property
    def wrists_apart(self) -> bool:
        """The wrists are apart after a stance, though maybe only for a quick regrip."""
        return self.in_stance and self._together is False

    def update(self, together: bool | None, now: float) -> None:
        """Feed one observation. None (can't tell) keeps the last known state."""
        if together is not None and together != self._together:
            self._together, self._since = together, now
        held = now - self._since
        if self._together and held >= self.stance_hold:
            self.in_stance = True
        elif self.wrists_apart and held >= self.release_hold:
            self.released = True


# draw on a copy so the text never ends up in the saved video
def show_frame(frame, text: str = "", color=_YELLOW) -> int:
    """Show a frame in the preview window, with optional text. Returns the key pressed."""
    if text:
        frame = frame.copy()
        cv2.putText(frame, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 7)
        cv2.putText(frame, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
    cv2.imshow(WINDOW_NAME, frame)
    return cv2.waitKey(1) & 0xFF


def read_frame(camera):
    ok, frame = camera.read()
    if not ok:
        raise RuntimeError("The camera stopped sending video.")
    return frame


def wait_until_in_view(
    camera,
    detector=None,
    show=show_frame,
    hold_seconds: float = FULL_BODY_HOLD_SECONDS,
) -> bool:
    """Preview until the whole body has been in view for ``hold_seconds`` (or SPACE).

    Without a detector it falls back to waiting for SPACE. Returns False if Q was pressed.
    """
    visible_since = None
    while True:
        frame = read_frame(camera)
        if detector is None:
            text, color = "Press SPACE to record", _YELLOW
        else:
            missing = missing_body_parts(detector(frame))
            now = time.monotonic()
            if not missing:
                visible_since = visible_since if visible_since is not None else now
                if now - visible_since >= hold_seconds:
                    return True
                text, color = "Whole body in view - hold still", _GREEN
            else:
                visible_since = None
                if len(missing) == len(BODY_PARTS):
                    text = "Step into view"
                else:
                    text = f"Step back: can't see {', '.join(missing)}"
                color = _RED
        key = show(frame, text, color)
        if key == ord("q"):
            return False
        if key == ord(" "):
            return True


def record_putt(
    camera,
    output_path: Path,
    countdown_seconds: float = COUNTDOWN_SECONDS,
    record_seconds: float | None = None,
    show=show_frame,
    detector=None,
    hold_seconds: float = FULL_BODY_HOLD_SECONDS,
    stance: StanceTracker | None = None,
) -> Path | None:
    """Wait until the golfer is in full view, count down, then record and save the putts.

    Recording goes on for any number of putts, until the golfer gets out of their stance,
    SPACE or Q is pressed, or ``record_seconds`` (if given) is up. Without a detector the
    stance can't be seen, so only the other two stop it.

    Returns the saved video's path, or None if the user pressed Q.
    """
    # 1) Preview: wait until the whole body is in view (or SPACE).
    if not wait_until_in_view(camera, detector, show, hold_seconds):
        return None

    # 2) Countdown. No pose detection here, so counting frames measures the camera's real
    #    frame rate, which the saved video needs for correct timing (tempo depends on it).
    start = time.monotonic()
    frames = 0
    while (elapsed := time.monotonic() - start) < countdown_seconds:
        frame = read_frame(camera)
        frames += 1
        if show(frame, f"Get ready... {int(countdown_seconds - elapsed) + 1}") == ord("q"):
            return None
    elapsed = time.monotonic() - start
    fps = frames / elapsed if frames > 1 and elapsed > 0 else 30.0

    # 3) Record until the golfer gets out of their stance. Pose detection runs on a background
    #    thread, on the newest frame whenever it's free, so it doesn't hold up the recording:
    #    dropped frames would make the saved video play too fast and spoil the tempo.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = read_frame(camera)
    height, width = frame.shape[:2]
    stance = stance or StanceTracker()
    worker = ThreadPoolExecutor(max_workers=1)
    detection: Future | None = None
    detection_time = 0.0
    # Frames with the wrists apart wait here: written if the golfer was only regripping,
    # dropped if they were done, so walking away isn't analyzed as part of a putt.
    pending = []
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    start = time.monotonic()
    try:
        while record_seconds is None or time.monotonic() - start < record_seconds:
            now = time.monotonic()
            if detector is not None:
                if detection is not None and detection.done():
                    stance.update(
                        wrists_together(detection.result(), width, height), detection_time
                    )
                    detection = None
                    if stance.released:
                        break
                if detection is None:
                    detection, detection_time = worker.submit(detector, frame), now

            pending.append(frame)
            if not stance.wrists_apart:
                for waiting in pending:
                    writer.write(waiting)
                pending.clear()

            if detector is None:
                hint = "press SPACE to stop"
            elif stance.in_stance:
                hint = "take your hands apart to stop"
            else:
                hint = "take your stance"
            if show(frame, f"REC {now - start:.1f}s - {hint}", _RED) in (ord("q"), ord(" ")):
                break
            frame = read_frame(camera)
    finally:
        worker.shutdown()  # waits for the last detection, so the detector is safe to close
        writer.release()
    return output_path


def capture_putt(
    out: Path = DEFAULT_OUTPUT,
    seconds: float | None = None,
    camera_index: int = 0,
    model: Path = DEFAULT_MODEL,
) -> Path | None:
    """Open the webcam, wait for the whole body, count down and record until the golfer is done.

    ``seconds`` is an optional time limit; see :func:`record_putt` for what else stops it.
    Returns the saved path, or None if the user quit. Raises RuntimeError if the camera
    can't be opened or stops sending video. Ask for permission before calling this.
    """
    try:
        detector = BodyDetector(model)
    except (FileNotFoundError, ImportError) as error:
        print(f"Auto-start and auto-stop are off ({error}). Press SPACE to start and stop.")
        detector = None
    try:
        camera = open_camera(camera_index)
        try:
            return record_putt(camera, out, record_seconds=seconds, detector=detector)
        finally:
            camera.release()
            cv2.destroyAllWindows()
    finally:
        if detector:
            detector.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Record your putts with your webcam.")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default: 0)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="where to save the video")
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="stop after this long at most (default: no limit, stops when you leave your stance)",
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, help="pose model used for auto-start/stop"
    )
    args = parser.parse_args()

    if not ask_permission():
        print("Camera access not allowed. Nothing was recorded.")
        return 0

    try:
        saved = capture_putt(args.out, args.seconds, args.camera, args.model)
    except RuntimeError as error:
        print(error)
        return 1

    if saved is None:
        print("Quit. Nothing was saved.")
    else:
        print(f"Saved your putts to {saved}")
        print(f"Analyze it with: python -m parspective analyze {args.out.as_posix()} --hand right")
    return 0


if __name__ == "__main__":
    sys.exit(main())
