"""Temporal smoothing of MediaPipe pose landmarks."""

import numpy as np


class LandmarkSmoother:
    def __init__(self, alpha: float = 0.5):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        self.alpha = alpha
        self.previous = None

    def smooth(self, landmarks: np.ndarray) -> np.ndarray:
        smoothed = landmarks.copy()

        if self.previous is not None:
            valid = (
                np.isfinite(landmarks[:, :3]).all(axis=1)
                & np.isfinite(self.previous[:, :3]).all(axis=1)
            )

            smoothed[valid, :3] = (
                self.alpha * landmarks[valid, :3]
                + (1 - self.alpha) * self.previous[valid, :3]
            )

        self.previous = smoothed.copy()

        return smoothed

    def reset(self):
        self.previous = None