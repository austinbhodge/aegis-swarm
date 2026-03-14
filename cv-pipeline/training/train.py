"""Fine-tune YOLOv8 on a custom weapon detection dataset."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 weapon detector")
    parser.add_argument(
        "--base-model",
        default="yolov8n.pt",
        help="Base model to fine-tune from (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--data",
        default="training/data.yaml",
        help="Path to dataset YAML config",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--img-size", type=int, default=640, help="Input image size")
    parser.add_argument(
        "--device",
        default=None,
        help="Device: 'cpu', '0' for GPU 0, etc. (default: auto)",
    )
    parser.add_argument(
        "--project",
        default="runs/train",
        help="Output directory for training runs",
    )
    parser.add_argument("--name", default="weapon-det", help="Run name")
    args = parser.parse_args()

    model = YOLO(args.base_model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.img_size,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=20,
        save=True,
        plots=True,
    )

    # Copy best weights to models/ for easy access
    best_weights = Path(args.project) / args.name / "weights" / "best.pt"
    if best_weights.exists():
        dest = Path("models") / "weapon-det-best.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy2(best_weights, dest)
        print(f"\nBest weights saved to: {dest}")
        print("Update config/default.yaml model_path to use your trained model:")
        print(f'  model_path: "{dest}"')


if __name__ == "__main__":
    main()
