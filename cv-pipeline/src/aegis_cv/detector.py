"""YOLOv8 weapon detection wrapper."""

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    """A single object detection result."""

    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str


class WeaponDetector:
    """Wraps YOLOv8 for weapon detection on video frames."""

    def __init__(self, config: dict) -> None:
        self.confidence_threshold = config.get("confidence_threshold", 0.5)
        self.iou_threshold = config.get("iou_threshold", 0.45)
        self.input_size = config.get("input_size", 640)
        self.target_classes: list[int] | None = config.get("target_classes")

        device = config.get("device", "auto")
        if device == "auto":
            device = None  # ultralytics auto-selects CUDA if available

        model_path = config.get("model_path", "yolov8n.pt")
        self.model = YOLO(model_path)
        self._device = device

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run detection on a single frame.

        Args:
            frame: BGR image as numpy array (H, W, 3).

        Returns:
            List of Detection objects for target classes above confidence threshold.
        """
        results = self.model.predict(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.input_size,
            device=self._device,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results or len(results) == 0:
            return detections

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        names = result.names  # {class_id: class_name}

        for i in range(len(boxes)):
            class_id = int(boxes.cls[i].item())

            # Filter to target classes if specified
            if self.target_classes is not None and class_id not in self.target_classes:
                continue

            confidence = float(boxes.conf[i].item())
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()

            detections.append(
                Detection(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    confidence=confidence,
                    class_id=class_id,
                    class_name=names.get(class_id, str(class_id)),
                )
            )

        return detections
