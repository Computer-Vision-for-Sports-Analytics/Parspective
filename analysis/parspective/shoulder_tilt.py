import csv
import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# establish root for file location
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# model location
MODEL_PATH = REPO_ROOT / "analysis" / "models" / "pose_landmarker_full.task"

# locates the video to run the shoulder tilt calcs on
VIDEO_PATH = REPO_ROOT / "samples" / "putt.mp4"

# where to put the annotated version of the video
OUTPUT_PATH = REPO_ROOT / "results" / "shoulder_tilt_annotated.mp4"

# mediapipe has many body landmarks, we use 11 and 12 since we only care about shoulders
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12


# keeps result between -90 and 90 degrees relative to horizontal
def normalize_horizontal_angle(angle_deg: float) -> float:
    while angle_deg > 90.0:
        angle_deg -= 180.0
    while angle_deg < -90.0:
        angle_deg += 180.0
    return angle_deg


""" compute_shoulder_tilt_deg
Mediapipe gives x and y positions normalized between 0.0 and 1.0
Mult by frame width/height converts to real pixel distances
math.atan2 computes the angle of the line connecting shoulders
math.degrees converts radians to degrees
"""


def compute_shoulder_tilt_deg(
    left_xy: tuple[float, float],
    right_xy: tuple[float, float],
    frame_width: int,
    frame_height: int,
) -> float:
    # compute shoulder tilt angle in degrees using pixel scaled coordinates
    dx = (left_xy[0] - right_xy[0]) * frame_width
    dy = (left_xy[1] - right_xy[1]) * frame_height
    raw_deg = math.degrees(math.atan2(dy, dx))
    return normalize_horizontal_angle(raw_deg)


def analyze_video_shoulder_tilt(
    video_path: str | Path,
    model_path: str | Path,
    output_path: str | Path | None = None,
    ema_alpha: float = 0.25,
    tilt_threshold_deg: float = 5.0,
) -> list[dict]:
    # links to the model path since mediapipe expects a
    # string path rather than a path object
    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,  # be sure mediapipe tracks across frames
        num_poses=1,  # tracks one person
        min_pose_detection_confidence=0.5,  #
        min_pose_presence_confidence=0.5,  # all basic detection thresholds
        min_tracking_confidence=0.5,  #
    )

    video_path_obj = Path(video_path)
    cap = cv2.VideoCapture(str(video_path_obj))  # opens video file, checks this executed
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path_obj}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # checks fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # checks width
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # checks height

    writer = None
    if output_path:
        """
        When output path is provided, create any missing parent folders
        Then prepares an mp4 matching the fps, height, width
        """
        output_path_obj = Path(output_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path_obj), fourcc, fps, (width, height))

    # initalized the list that stores per frame measurements
    records: list[dict] = []
    smoothed_tilt: float | None = None
    frame_idx = 0
    last_timestamp_ms = -1

    # reads each image frame from the video, breaks once no more frames
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            # video mode requires strictly increasing timestamps in milliseconds
            pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamp_ms = int(pos_msec) if pos_msec > 0 else int((frame_idx / fps) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            """
            flips frame colors from OpenCV BGR order to normal RGB order for Mediapipe
            packages RGB pixel array into Mediapipe image object
            runs pose detection on the frame at certain timestamp and returns body joints
            """
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            raw_tilt = None
            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                # set landmarks to preset shoulder markers
                l_sh = landmarks[LEFT_SHOULDER]
                r_sh = landmarks[RIGHT_SHOULDER]

                # set visibility of shoulders
                l_vis = getattr(l_sh, "visibility", 1.0)
                r_vis = getattr(r_sh, "visibility", 1.0)

                # only compute new tilt if both shoulders are visible
                if l_vis >= 0.5 and r_vis >= 0.5:
                    raw_tilt = compute_shoulder_tilt_deg(
                        (l_sh.x, l_sh.y), (r_sh.x, r_sh.y), width, height
                    )
                    if smoothed_tilt is None:
                        smoothed_tilt = raw_tilt
                    else:
                        # make single frame post jitter look steadier by blending raw tilt with smoothed tilt
                        # smaller ema_alpha smooths heavily, larger reacts faster to quick shifts
                        smoothed_tilt = ema_alpha * raw_tilt + (1.0 - ema_alpha) * smoothed_tilt

                    # convert shoulder coordinates into pixel postitions
                    lx, ly = int(l_sh.x * width), int(l_sh.y * height)
                    rx, ry = int(r_sh.x * width), int(r_sh.y * height)

                    # color line red if smoothed tilt >= tilt_threshold, green otherwise
                    is_tilted = abs(smoothed_tilt) >= tilt_threshold_deg
                    line_color = (0, 0, 255) if is_tilted else (0, 200, 0)

                    # draws dots and a connecting line, writed tilt in left corner
                    cv2.line(frame_bgr, (rx, ry), (lx, ly), line_color, 3)
                    cv2.circle(frame_bgr, (lx, ly), 6, (255, 200, 0), -1)
                    cv2.circle(frame_bgr, (rx, ry), 6, (255, 200, 0), -1)
                    cv2.putText(
                        frame_bgr,
                        f"Shoulder Tilt: {smoothed_tilt:+.1f} deg",
                        (24, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        line_color,
                        2,
                    )

            # append dictionary with frame number, timestamp,raw tilt,and smoothed tilt to records
            records.append(
                {
                    "frame": frame_idx,
                    "timestamp_ms": timestamp_ms,
                    "raw_tilt_deg": raw_tilt,
                    "smoothed_tilt_deg": smoothed_tilt,
                }
            )

            if writer is not None:
                writer.write(frame_bgr)

            frame_idx += 1

    cap.release()  # clean video file cleanly
    if writer is not None:
        writer.release()  # same as cap.release

    # collects all analytics and prints them to the terminal
    valid = [r["smoothed_tilt_deg"] for r in records if r["smoothed_tilt_deg"] is not None]
    if valid:
        arr = np.array(valid, dtype=float)
        abs_arr = np.abs(arr)
        print(f"Frames analyzed with visible shoulders: {len(valid)} / {len(records)}")
        print(f"Signed mean tilt:   {arr.mean():+.2f} deg")
        print(f"Mean abs tilt:      {abs_arr.mean():.2f} deg")
        print(f"Max abs tilt:       {abs_arr.max():.2f} deg")
        print(
            f"Time >= {tilt_threshold_deg:.1f} deg: {(abs_arr >= tilt_threshold_deg).mean() * 100:.1f}%"
        )

    # set csv path for saving data to csv file
    csv_dir = Path(output_path).parent if output_path else REPO_ROOT / "results"
    csv_path = csv_dir / "shoulder_tilt_log.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # set fields for csv file organization and write to file
    fieldnames = ["frame", "timestamp_ms", "raw_tilt_deg", "smoothed_tilt_deg"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Saved CSV log to: {csv_path}")

    return records  # returns records to other code can use per frame data


if __name__ == "__main__":
    print("VIDEO_PATH:", VIDEO_PATH, "| Exists:", VIDEO_PATH.exists())
    print("MODEL_PATH:", MODEL_PATH, "| Exists:", MODEL_PATH.exists())
    analyze_video_shoulder_tilt(VIDEO_PATH, MODEL_PATH, OUTPUT_PATH)
