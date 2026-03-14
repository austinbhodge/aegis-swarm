"""Tests for the weapon detector."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from aegis_cv.detector import Detection, WeaponDetector


@pytest.fixture
def default_config() -> dict:
    return {
        "model_path": "yolov8n.pt",
        "confidence_threshold": 0.5,
        "iou_threshold": 0.45,
        "device": "cpu",
        "input_size": 640,
        "target_classes": [43],
    }


class TestDetection:
    def test_dataclass_fields(self) -> None:
        det = Detection(
            bbox=(10, 20, 100, 200),
            confidence=0.95,
            class_id=43,
            class_name="knife",
        )
        assert det.bbox == (10, 20, 100, 200)
        assert det.confidence == 0.95
        assert det.class_id == 43
        assert det.class_name == "knife"


class TestWeaponDetector:
    @patch("aegis_cv.detector.YOLO")
    def test_init_loads_model(self, mock_yolo_cls: MagicMock, default_config: dict) -> None:
        WeaponDetector(default_config)
        mock_yolo_cls.assert_called_once_with("yolov8n.pt")

    @patch("aegis_cv.detector.YOLO")
    def test_detect_empty_frame(self, mock_yolo_cls: MagicMock, default_config: dict) -> None:
        mock_model = MagicMock()
        mock_model.predict.return_value = []
        mock_yolo_cls.return_value = mock_model

        detector = WeaponDetector(default_config)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)
        assert detections == []

    @patch("aegis_cv.detector.YOLO")
    def test_detect_filters_by_target_classes(
        self, mock_yolo_cls: MagicMock, default_config: dict
    ) -> None:
        """Detections not in target_classes should be filtered out."""
        import torch

        mock_result = MagicMock()
        mock_result.names = {0: "person", 43: "knife"}
        mock_boxes = MagicMock()
        mock_boxes.__len__ = lambda _: 2
        mock_boxes.cls = torch.tensor([0.0, 43.0])
        mock_boxes.conf = torch.tensor([0.9, 0.8])
        mock_boxes.xyxy = torch.tensor([[10.0, 20.0, 100.0, 200.0], [50.0, 60.0, 150.0, 250.0]])
        mock_result.boxes = mock_boxes

        mock_model = MagicMock()
        mock_model.predict.return_value = [mock_result]
        mock_yolo_cls.return_value = mock_model

        detector = WeaponDetector(default_config)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)

        # Only class 43 (knife) should pass through
        assert len(detections) == 1
        assert detections[0].class_id == 43
        assert detections[0].class_name == "knife"

    @patch("aegis_cv.detector.YOLO")
    def test_detect_no_filter_when_target_classes_none(
        self, mock_yolo_cls: MagicMock
    ) -> None:
        """When target_classes is None, all detections should pass."""
        import torch

        config = {
            "model_path": "yolov8n.pt",
            "confidence_threshold": 0.5,
            "device": "cpu",
            "target_classes": None,
        }

        mock_result = MagicMock()
        mock_result.names = {0: "person", 43: "knife"}
        mock_boxes = MagicMock()
        mock_boxes.__len__ = lambda _: 2
        mock_boxes.cls = torch.tensor([0.0, 43.0])
        mock_boxes.conf = torch.tensor([0.9, 0.8])
        mock_boxes.xyxy = torch.tensor([[10.0, 20.0, 100.0, 200.0], [50.0, 60.0, 150.0, 250.0]])
        mock_result.boxes = mock_boxes

        mock_model = MagicMock()
        mock_model.predict.return_value = [mock_result]
        mock_yolo_cls.return_value = mock_model

        detector = WeaponDetector(config)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)

        assert len(detections) == 2
