"""MediaPipe pose estimation for shooter arm orientation."""

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

# MediaPipe landmark indices for arms
_ARM_LANDMARKS = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
}


@dataclass
class PoseResult:
    """Pose estimation result with arm landmark positions."""

    landmarks: dict[str, tuple[int, int]]  # name -> (x, y) in full-frame pixels
    visibilities: dict[str, float]  # name -> visibility score [0, 1]


class PoseEstimator:
    """Estimates body pose using MediaPipe, focused on arm orientation."""

    def __init__(self, config: dict) -> None:
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=config.get("model_complexity", 1),
            smooth_landmarks=True,
            min_detection_confidence=config.get("min_detection_confidence", 0.5),
            min_tracking_confidence=config.get("min_tracking_confidence", 0.5),
        )
        self._bbox_padding = config.get("bbox_padding", 0.2)

    def estimate(
        self, frame: np.ndarray, bbox: tuple[int, int, int, int]
    ) -> PoseResult | None:
        """Estimate pose for a detected person.

        Args:
            frame: Full BGR frame.
            bbox: Bounding box (x1, y1, x2, y2) of the detected object/person.

        Returns:
            PoseResult with arm landmarks, or None if detection fails.
        """
        h, w = frame.shape[:2]

        # Expand bbox with padding to give MediaPipe more context
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        pad_x = int(bw * self._bbox_padding)
        pad_y = int(bh * self._bbox_padding)

        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(w, x2 + pad_x)
        crop_y2 = min(h, y2 + pad_y)

        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop.size == 0:
            return None

        # MediaPipe expects RGB
        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb_crop)

        if result.pose_landmarks is None:
            return None

        crop_h, crop_w = crop.shape[:2]
        landmarks: dict[str, tuple[int, int]] = {}
        visibilities: dict[str, float] = {}

        for name, idx in _ARM_LANDMARKS.items():
            lm = result.pose_landmarks.landmark[idx]
            # Map from crop-relative normalized coords to full-frame pixels
            px = int(lm.x * crop_w) + crop_x1
            py = int(lm.y * crop_h) + crop_y1
            landmarks[name] = (px, py)
            visibilities[name] = lm.visibility

        return PoseResult(landmarks=landmarks, visibilities=visibilities)
