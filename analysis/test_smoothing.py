import numpy as np

from parspective.pose import extract_pose
from parspective.smoothing import LandmarkSmoother


VIDEO_PATH = "../samples/putt.mp4"
MODEL_PATH = "models/pose_landmarker_lite.task"

START_TIME = 0.0
END_TIME = 2.0

ALPHAS = [0.3, 0.5, 0.7, 1.0]

# Shoulders, elbows, wrists, hips, knees, ankles
JOINTS = [11, 12, 13, 14, 15, 16,
          23, 24, 25, 26, 27, 28]


def calculate_jitter(landmarks, width, height, valid):
    coordinates = landmarks[:, JOINTS, :2].copy()

    # Convert normalized coordinates to pixels
    coordinates[:, :, 0] *= width
    coordinates[:, :, 1] *= height

    # Calculate movement between consecutive frames
    differences = np.diff(coordinates, axis=0)
    distances = np.linalg.norm(differences, axis=2)

    return np.mean(distances[valid])


def main():
    print("Extracting pose landmarks...")

    seq = extract_pose(VIDEO_PATH, model_path=MODEL_PATH)

    raw = seq.landmarks

    # Select the stationary portion of the video
    mask = (
        (seq.timestamps_ms >= START_TIME * 1000)
        & (seq.timestamps_ms <= END_TIME * 1000)
    )

    if mask.sum() < 2:
        print("Not enough frames in the selected time range.")
        return

    selected = raw[mask][:, JOINTS]

    # Only evaluate visible, valid landmarks
    visible = (
        (selected[:, :, 3] >= 0.5)
        & np.isfinite(selected[:, :, :3]).all(axis=2)
    )

    valid = visible[1:] & visible[:-1]

    if not valid.any():
        print("No valid landmark pairs found.")
        return

    baseline = calculate_jitter(
        raw[mask], seq.width, seq.height, valid
    )

    print("\nSKELETON SMOOTHING EVALUATION")
    print("-" * 50)
    print(f"Time range: {START_TIME} - {END_TIME} seconds")
    print(f"Frames evaluated: {mask.sum()}")
    print(f"Valid landmark pairs: {valid.sum()}")
    print(f"Original displacement: {baseline:.3f} pixels")
    print()

    print(f"{'Alpha':<10}{'Displacement':<20}{'Reduction'}")
    print("-" * 50)

    for alpha in ALPHAS:
        smoother = LandmarkSmoother(alpha=alpha)

        smoothed = np.array([
            smoother.smooth(frame) for frame in raw
        ])

        jitter = calculate_jitter(
            smoothed[mask], seq.width, seq.height, valid
        )

        reduction = (
            (baseline - jitter) / baseline * 100
            if baseline > 0 else 0
        )

        print(
            f"{alpha:<10.1f}"
            f"{jitter:<20.3f}"
            f"{reduction:.2f}%"
        )


if __name__ == "__main__":
    main()