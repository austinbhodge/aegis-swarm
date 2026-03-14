"""Evaluate a trained YOLOv8 weapon detection model."""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate weapon detection model")
    parser.add_argument(
        "--model",
        required=True,
        help="Path to model weights (.pt file)",
    )
    parser.add_argument(
        "--data",
        default="training/data.yaml",
        help="Path to dataset YAML config",
    )
    parser.add_argument("--img-size", type=int, default=640, help="Input image size")
    parser.add_argument(
        "--device",
        default=None,
        help="Device: 'cpu', '0' for GPU 0, etc.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON file for metrics (default: print to stdout)",
    )
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.val(
        data=args.data,
        imgsz=args.img_size,
        device=args.device,
    )

    metrics = {
        "model": args.model,
        "dataset": args.data,
        "mAP50": float(results.box.map50),
        "mAP50-95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
    }

    # Per-class metrics
    if hasattr(results.box, "maps") and results.box.maps is not None:
        class_names = model.names
        metrics["per_class"] = {}
        for i, map_val in enumerate(results.box.maps):
            name = class_names.get(i, str(i))
            metrics["per_class"][name] = {"mAP50-95": float(map_val)}

    print("\n=== Evaluation Results ===")
    print(f"  mAP@0.5:      {metrics['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
    print(f"  Precision:     {metrics['precision']:.4f}")
    print(f"  Recall:        {metrics['recall']:.4f}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to: {output_path}")


if __name__ == "__main__":
    main()
