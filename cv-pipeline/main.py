"""Aegis CV Pipeline — entry point."""

import argparse
import sys
from pathlib import Path

# Allow imports from src/ when running directly
sys.path.insert(0, str(Path(__file__).parent / "src"))

from aegis_cv.pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Aegis CV Pipeline")
    parser.add_argument(
        "--source",
        choices=["webcam", "file", "rtsp"],
        default=None,
        help="Video source type (default: from config)",
    )
    parser.add_argument(
        "--source-path",
        default=None,
        help="Path to video file or RTSP URL (overrides config)",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Show annotated video in a window",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start WebSocket server for dashboard streaming",
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()
    pipeline = Pipeline(args)
    pipeline.run()


if __name__ == "__main__":
    main()
