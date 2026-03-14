"""Threat vector computation from weapon detection + pose estimation."""

import math
from dataclasses import dataclass

import numpy as np

from .detector import Detection
from .pose_estimator import PoseResult


@dataclass
class ThreatVector:
    """Computed threat direction from a detected weapon."""

    origin: tuple[int, int]  # Estimated muzzle point (x, y)
    direction_rad: float  # Aim angle in radians from positive x-axis
    cone_half_angle_rad: float  # Half-width of threat cone
    range_pixels: int  # How far the cone extends
    confidence: float  # Combined detection + pose confidence


class ThreatVectorEstimator:
    """Computes aim direction and threat cone from weapon + pose data."""

    def __init__(self, config: dict) -> None:
        self.cone_half_angle = math.radians(
            config.get("cone_angle_degrees", 30.0)
        )
        self.cone_range = config.get("cone_range_pixels", 400)
        self.min_arm_length = config.get("min_arm_length_pixels", 50)

    def compute(
        self, detection: Detection, pose: PoseResult
    ) -> ThreatVector | None:
        """Compute threat vector from a weapon detection and associated pose.

        Determines which arm is holding the weapon (wrist closest to weapon bbox
        center), then computes the aim direction as shoulder → wrist vector.

        Returns:
            ThreatVector with aim direction and cone, or None if unreliable.
        """
        bbox_cx = (detection.bbox[0] + detection.bbox[2]) / 2
        bbox_cy = (detection.bbox[1] + detection.bbox[3]) / 2

        # Determine which arm is holding the weapon
        left_wrist = pose.landmarks.get("left_wrist")
        right_wrist = pose.landmarks.get("right_wrist")
        if left_wrist is None or right_wrist is None:
            return None

        left_dist = math.hypot(left_wrist[0] - bbox_cx, left_wrist[1] - bbox_cy)
        right_dist = math.hypot(right_wrist[0] - bbox_cx, right_wrist[1] - bbox_cy)

        if left_dist < right_dist:
            wrist = np.array(left_wrist, dtype=float)
            shoulder = np.array(pose.landmarks.get("left_shoulder", (0, 0)), dtype=float)
            side = "left"
        else:
            wrist = np.array(right_wrist, dtype=float)
            shoulder = np.array(pose.landmarks.get("right_shoulder", (0, 0)), dtype=float)
            side = "right"

        # Arm vector: shoulder → wrist (aim direction)
        arm_vec = wrist - shoulder
        arm_length = float(np.linalg.norm(arm_vec))

        if arm_length < self.min_arm_length:
            return None

        direction = float(np.arctan2(arm_vec[1], arm_vec[0]))

        # Origin: edge of weapon bbox in aim direction
        origin = self._bbox_edge_point(detection.bbox, direction)

        # Confidence: detection confidence * min wrist/shoulder visibility
        vis_wrist = pose.visibilities.get(f"{side}_wrist", 0.0)
        vis_shoulder = pose.visibilities.get(f"{side}_shoulder", 0.0)
        confidence = detection.confidence * min(vis_wrist, vis_shoulder)

        return ThreatVector(
            origin=origin,
            direction_rad=direction,
            cone_half_angle_rad=self.cone_half_angle,
            range_pixels=self.cone_range,
            confidence=confidence,
        )

    @staticmethod
    def _bbox_edge_point(
        bbox: tuple[int, int, int, int], direction_rad: float
    ) -> tuple[int, int]:
        """Find the point on the bbox edge in the given direction from center."""
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        dx = math.cos(direction_rad)
        dy = math.sin(direction_rad)

        half_w = (bbox[2] - bbox[0]) / 2
        half_h = (bbox[3] - bbox[1]) / 2

        # Find intersection with bbox edges using parametric ray
        t_candidates = []
        if abs(dx) > 1e-6:
            t_candidates.append(half_w / abs(dx))
        if abs(dy) > 1e-6:
            t_candidates.append(half_h / abs(dy))

        t = min(t_candidates) if t_candidates else 0
        return (int(cx + dx * t), int(cy + dy * t))
