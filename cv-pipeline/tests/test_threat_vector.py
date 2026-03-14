"""Tests for threat vector computation."""

import math

import pytest

from aegis_cv.detector import Detection
from aegis_cv.pose_estimator import PoseResult
from aegis_cv.threat_vector import ThreatVector, ThreatVectorEstimator


@pytest.fixture
def default_config() -> dict:
    return {
        "cone_angle_degrees": 30.0,
        "cone_range_pixels": 400,
        "min_arm_length_pixels": 50,
    }


@pytest.fixture
def estimator(default_config: dict) -> ThreatVectorEstimator:
    return ThreatVectorEstimator(default_config)


def _make_detection(
    x1: int = 90, y1: int = 140, x2: int = 110, y2: int = 160
) -> Detection:
    return Detection(
        bbox=(x1, y1, x2, y2),
        confidence=0.9,
        class_id=43,
        class_name="knife",
    )


def _make_pose(
    right_shoulder: tuple[int, int] = (100, 100),
    right_wrist: tuple[int, int] = (200, 100),
    left_shoulder: tuple[int, int] = (80, 100),
    left_wrist: tuple[int, int] = (0, 100),
) -> PoseResult:
    return PoseResult(
        landmarks={
            "right_shoulder": right_shoulder,
            "right_elbow": (
                (right_shoulder[0] + right_wrist[0]) // 2,
                (right_shoulder[1] + right_wrist[1]) // 2,
            ),
            "right_wrist": right_wrist,
            "left_shoulder": left_shoulder,
            "left_elbow": (
                (left_shoulder[0] + left_wrist[0]) // 2,
                (left_shoulder[1] + left_wrist[1]) // 2,
            ),
            "left_wrist": left_wrist,
        },
        visibilities={
            "right_shoulder": 0.9,
            "right_elbow": 0.9,
            "right_wrist": 0.9,
            "left_shoulder": 0.9,
            "left_elbow": 0.9,
            "left_wrist": 0.9,
        },
    )


class TestThreatVectorEstimator:
    def test_horizontal_right_aim(self, estimator: ThreatVectorEstimator) -> None:
        """Right arm pointing right → direction should be ~0 radians."""
        det = _make_detection()
        pose = _make_pose(right_shoulder=(100, 100), right_wrist=(200, 100))
        result = estimator.compute(det, pose)

        assert result is not None
        assert abs(result.direction_rad) < 0.1  # ~0 radians = pointing right

    def test_vertical_down_aim(self, estimator: ThreatVectorEstimator) -> None:
        """Arm pointing down → direction should be ~π/2 radians."""
        det = _make_detection(x1=90, y1=190, x2=110, y2=210)
        pose = _make_pose(right_shoulder=(100, 100), right_wrist=(100, 200))
        result = estimator.compute(det, pose)

        assert result is not None
        assert abs(result.direction_rad - math.pi / 2) < 0.1

    def test_short_arm_returns_none(self, estimator: ThreatVectorEstimator) -> None:
        """Arm shorter than min_arm_length_pixels should return None."""
        det = _make_detection()
        pose = _make_pose(right_shoulder=(100, 100), right_wrist=(110, 100))
        result = estimator.compute(det, pose)

        assert result is None

    def test_cone_half_angle_matches_config(
        self, estimator: ThreatVectorEstimator
    ) -> None:
        det = _make_detection()
        pose = _make_pose()
        result = estimator.compute(det, pose)

        assert result is not None
        expected = math.radians(30.0)
        assert abs(result.cone_half_angle_rad - expected) < 1e-6

    def test_confidence_combines_detection_and_pose(
        self, estimator: ThreatVectorEstimator
    ) -> None:
        det = _make_detection()
        det.confidence = 0.8
        pose = _make_pose()
        # All visibilities are 0.9
        result = estimator.compute(det, pose)

        assert result is not None
        assert abs(result.confidence - 0.8 * 0.9) < 1e-6

    def test_selects_closer_arm(self, estimator: ThreatVectorEstimator) -> None:
        """Should use the arm whose wrist is closer to the weapon bbox center."""
        # Weapon bbox centered at (100, 150)
        det = _make_detection(x1=90, y1=140, x2=110, y2=160)
        # Left wrist much closer to bbox center than right
        pose = _make_pose(
            left_shoulder=(50, 100),
            left_wrist=(100, 160),  # very close to bbox center
            right_shoulder=(200, 100),
            right_wrist=(300, 100),  # far from bbox center
        )
        result = estimator.compute(det, pose)

        assert result is not None
        # Direction should be roughly from left shoulder (50,100) to left wrist (100,160)
        # That's vector (50, 60) → angle ≈ 0.876 rad
        expected_angle = math.atan2(60, 50)
        assert abs(result.direction_rad - expected_angle) < 0.1


class TestThreatVector:
    def test_dataclass_fields(self) -> None:
        tv = ThreatVector(
            origin=(100, 200),
            direction_rad=0.5,
            cone_half_angle_rad=0.52,
            range_pixels=400,
            confidence=0.85,
        )
        assert tv.origin == (100, 200)
        assert tv.range_pixels == 400
