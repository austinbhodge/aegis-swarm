"""OpenCV visualization utilities for the CV pipeline."""

import math
import time

import cv2
import numpy as np

from .detector import Detection
from .pose_estimator import PoseResult
from .threat_vector import ThreatVector

# Skeleton connections: (landmark_a, landmark_b)
_SKELETON_CONNECTIONS = [
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "right_shoulder"),
]


class Visualizer:
    """Draws detection overlays, pose skeletons, and threat cones on frames."""

    def __init__(self, config: dict) -> None:
        self.bbox_color = tuple(config.get("bbox_color", [0, 0, 255]))
        self.bbox_thickness = config.get("bbox_thickness", 2)
        self.cone_color = tuple(config.get("cone_color", [0, 0, 255]))
        self.cone_alpha = config.get("cone_alpha", 0.3)
        self.skeleton_color = tuple(config.get("skeleton_color", [0, 255, 0]))
        self.show_confidence = config.get("show_confidence", True)
        self.show_fps = config.get("show_fps", True)

    def draw_detections(
        self, frame: np.ndarray, detections: list[Detection]
    ) -> np.ndarray:
        """Draw bounding boxes with class labels and confidence scores."""
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), self.bbox_color, self.bbox_thickness)

            label = det.class_name
            if self.show_confidence:
                label += f" {det.confidence:.2f}"

            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), self.bbox_color, -1)
            cv2.putText(
                frame, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
            )

        return frame

    def draw_pose(
        self, frame: np.ndarray, pose: PoseResult
    ) -> np.ndarray:
        """Draw arm skeleton on the frame."""
        for a_name, b_name in _SKELETON_CONNECTIONS:
            a = pose.landmarks.get(a_name)
            b = pose.landmarks.get(b_name)
            if a is not None and b is not None:
                cv2.line(frame, a, b, self.skeleton_color, 2, cv2.LINE_AA)

        for point in pose.landmarks.values():
            cv2.circle(frame, point, 4, self.skeleton_color, -1, cv2.LINE_AA)

        return frame

    def draw_threat_cone(
        self, frame: np.ndarray, threat: ThreatVector
    ) -> np.ndarray:
        """Draw a semi-transparent threat cone."""
        ox, oy = threat.origin
        r = threat.range_pixels
        angle = threat.direction_rad
        half = threat.cone_half_angle_rad

        # Compute the two boundary points of the cone
        angle_left = angle - half
        angle_right = angle + half
        p_left = (int(ox + r * math.cos(angle_left)), int(oy + r * math.sin(angle_left)))
        p_right = (int(ox + r * math.cos(angle_right)), int(oy + r * math.sin(angle_right)))

        # Fill the cone as a triangle (origin + two boundary endpoints)
        triangle = np.array([(ox, oy), p_left, p_right], dtype=np.int32)

        overlay = frame.copy()
        cv2.fillPoly(overlay, [triangle], self.cone_color)
        cv2.addWeighted(overlay, self.cone_alpha, frame, 1.0 - self.cone_alpha, 0, frame)

        # Draw cone boundary lines (solid)
        cv2.line(frame, (ox, oy), p_left, self.cone_color, 1, cv2.LINE_AA)
        cv2.line(frame, (ox, oy), p_right, self.cone_color, 1, cv2.LINE_AA)

        return frame

    def draw_status(
        self, frame: np.ndarray, fps: float, threat_count: int
    ) -> np.ndarray:
        """Draw status bar with FPS and threat count."""
        h, w = frame.shape[:2]

        if self.show_fps:
            cv2.putText(
                frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
            )

        # Threat count
        color = (0, 0, 255) if threat_count > 0 else (0, 255, 0)
        status = f"THREATS: {threat_count}" if threat_count > 0 else "CLEAR"
        cv2.putText(
            frame, status, (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
        )

        # Timestamp
        ts = time.strftime("%H:%M:%S")
        cv2.putText(
            frame, ts, (w - 120, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA,
        )

        return frame

    def render(
        self,
        frame: np.ndarray,
        results: list[tuple[Detection, PoseResult | None, ThreatVector | None]],
        fps: float,
        threat_count: int,
    ) -> np.ndarray:
        """Render all overlays onto the frame.

        Args:
            frame: BGR frame to annotate (will be modified in place).
            results: List of (detection, pose, threat) tuples from the pipeline.
            fps: Current frames per second.
            threat_count: Number of active threats.

        Returns:
            Annotated frame.
        """
        detections = [r[0] for r in results]
        frame = self.draw_detections(frame, detections)

        for _, pose, threat in results:
            if pose is not None:
                frame = self.draw_pose(frame, pose)
            if threat is not None:
                frame = self.draw_threat_cone(frame, threat)

        frame = self.draw_status(frame, fps, threat_count)
        return frame
