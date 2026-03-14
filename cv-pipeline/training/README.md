# Training a Custom Weapon Detection Model

## Dataset Preparation

### 1. Collect Images
Gather images containing the weapons you want to detect (pistols, knives, rifles). Aim for:
- **Minimum 500 images** per class for a reasonable starting point
- **1,000+ images** per class for good accuracy
- Variety in backgrounds, lighting, angles, and distances
- Include images without weapons (negatives) for robustness

### 2. Label Images
Use one of these annotation tools to draw bounding boxes:
- **[Roboflow](https://roboflow.com)** — browser-based, supports team labeling, can export directly to YOLO format
- **[CVAT](https://cvat.ai)** — open-source, self-hosted or cloud
- **[Label Studio](https://labelstud.io)** — open-source, flexible

Export annotations in **YOLO format** (one `.txt` file per image).

### 3. YOLO Label Format
Each label file has one line per object:
```
<class_id> <x_center> <y_center> <width> <height>
```
All values are normalized to [0, 1] relative to image dimensions.

Class IDs (defined in `data.yaml`):
- `0` = pistol
- `1` = knife
- `2` = rifle

### 4. Organize Dataset
Place files in the following structure:
```
cv-pipeline/datasets/
├── images/
│   ├── train/       # ~80% of images
│   │   ├── img001.jpg
│   │   └── ...
│   └── val/         # ~20% of images
│       ├── img100.jpg
│       └── ...
└── labels/
    ├── train/       # Matching .txt files
    │   ├── img001.txt
    │   └── ...
    └── val/
        ├── img100.txt
        └── ...
```

Image and label filenames must match (e.g., `img001.jpg` ↔ `img001.txt`).

## Training

```bash
cd cv-pipeline

# Basic training (auto-detects GPU)
python training/train.py --epochs 100 --batch-size 16

# With specific GPU
python training/train.py --device 0 --epochs 150 --batch-size 32

# From a larger base model (slower but more accurate)
python training/train.py --base-model yolov8s.pt --epochs 100
```

Training outputs go to `runs/train/weapon-det/`. The best weights are automatically
copied to `models/weapon-det-best.pt`.

## Using Your Trained Model

Update `config/default.yaml`:
```yaml
detector:
  model_path: "models/weapon-det-best.pt"
  target_classes: null  # detect all classes from your trained model
```

Then run the pipeline as usual:
```bash
python main.py --source webcam --display
```

## Evaluation

```bash
python eval/evaluate.py --model models/weapon-det-best.pt --data training/data.yaml
```

## Tips
- Start with YOLOv8n (nano) for fast iteration, upgrade to YOLOv8s or YOLOv8m for production
- Use Roboflow's augmentation pipeline to artificially expand your dataset
- Monitor training metrics in `runs/train/weapon-det/` — check for overfitting (val loss diverging from train loss)
- If accuracy is low, add more diverse training images rather than more epochs
