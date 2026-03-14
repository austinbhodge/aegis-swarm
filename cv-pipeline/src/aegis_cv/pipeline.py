"""Main CV pipeline orchestrator."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Add shared module to path
_project_root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_project_root / "shared"))

from aegis_core.config import load_config

from .detector import WeaponDetector


class Pipeline:
    """Orchestrates the CV pipeline: capture → detect → pose → threat → visualize."""

    def __init__(self, args) -> None:
        config_path = Path(args.config)
        self.config = load_config(config_path)
        self.display = args.display
        self.serve = args.serve

        # Override source from CLI args
        if args.source:
            self.config.setdefault("source", {})["type"] = args.source
        if args.source_path:
            self.config.setdefault("source", {})["path"] = args.source_path

        # Initialize components
        self.detector = WeaponDetector(self.config.get("detector", {}))
        self.pose_estimator = None
        self.threat_estimator = None
        self.visualizer = None
        self.server = None

        # Lazy import optional components
        try:
            from .pose_estimator import PoseEstimator

            self.pose_estimator = PoseEstimator(self.config.get("pose", {}))
        except ImportError:
            pass

        try:
            from .threat_vector import ThreatVectorEstimator

            self.threat_estimator = ThreatVectorEstimator(
                self.config.get("threat", {})
            )
        except ImportError:
            pass

        try:
            from .visualizer import Visualizer

            self.visualizer = Visualizer(self.config.get("visualizer", {}))
        except ImportError:
            pass

    def _open_capture(self) -> cv2.VideoCapture:
        """Open the video source based on config."""
        source_config = self.config.get("source", {})
        source_type = source_config.get("type", "webcam")
        source_path = source_config.get("path", 0)

        if source_type == "webcam":
            cap = cv2.VideoCapture(int(source_path))
        elif source_type in ("file", "rtsp"):
            cap = cv2.VideoCapture(str(source_path))
        else:
            raise ValueError(f"Unknown source type: {source_type}")

        width = source_config.get("width")
        height = source_config.get("height")
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source_type} ({source_path})")

        return cap

    def _process_frame(
        self, frame: np.ndarray
    ) -> list[tuple]:
        """Run detection, pose estimation, and threat vector on a single frame.

        Returns:
            List of (detection, pose_result_or_none, threat_vector_or_none) tuples.
        """
        detections = self.detector.detect(frame)
        results = []

        for det in detections:
            pose = None
            threat = None

            if self.pose_estimator is not None:
                pose = self.pose_estimator.estimate(frame, det.bbox)

            if pose is not None and self.threat_estimator is not None:
                threat = self.threat_estimator.compute(det, pose)

            results.append((det, pose, threat))

        return results

    def run(self) -> None:
        """Main pipeline loop."""
        cap = self._open_capture()
        frame_server = None

        if self.serve:
            try:
                from .server import FrameServer

                frame_server = FrameServer(self.config.get("server", {}))
                frame_server.start()
            except ImportError:
                print("Warning: server module not available, --serve disabled")

        print("Aegis CV Pipeline running. Press 'q' to quit.")
        fps = 0.0
        prev_time = time.perf_counter()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = self._process_frame(frame)

                # Calculate FPS
                current_time = time.perf_counter()
                fps = 1.0 / max(current_time - prev_time, 1e-6)
                prev_time = current_time

                # Visualize
                annotated = frame
                if self.visualizer is not None:
                    threat_count = sum(1 for _, _, t in results if t is not None)
                    annotated = self.visualizer.render(
                        frame, results, fps, threat_count
                    )

                # Stream to dashboard
                if frame_server is not None:
                    threat_count = sum(1 for _, _, t in results if t is not None)
                    frame_server.set_frame(annotated, threat_count=threat_count, fps=fps)

                # Display locally
                if self.display:
                    cv2.imshow("Aegis CV Pipeline", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            cap.release()
            if self.display:
                cv2.destroyAllWindows()
            if frame_server is not None:
                frame_server.stop()
