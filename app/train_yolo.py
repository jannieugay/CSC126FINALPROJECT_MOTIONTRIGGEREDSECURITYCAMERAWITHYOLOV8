"""
YOLOv8 Training & Evaluation Script
CSC 126 - Graphics and Visual Computing (Final Project - Option 1)

Trains a YOLOv8 object detection model on a YOLOv8-formatted dataset (data.yaml),
evaluates Precision, Recall, mAP50, and inference speed, and saves best.pt.

Usage:
    python train_yolo.py --data path/to/data.yaml --model yolov8n.pt --epochs 30
"""

import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a YOLOv8 object detection model."
    )
    parser.add_argument(
        "--data", required=True,
        help="Path to dataset data.yaml file (YOLOv8 format)."
    )
    parser.add_argument(
        "--model", default="yolov8n.pt",
        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"],
        help="YOLOv8 variant to train. Default: yolov8n.pt (fast, suited for real-time security)."
    )
    parser.add_argument(
        "--epochs", type=int, default=30,
        help="Number of training epochs (recommended: 20-50). Default: 30."
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Input image size. Default: 640."
    )
    parser.add_argument(
        "--batch", type=int, default=16,
        help="Batch size. Default: 16."
    )
    parser.add_argument(
        "--name", default="security_yolo",
        help="Run name under runs/detect/. Default: security_yolo."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Load pretrained YOLOv8 weights
    model = YOLO(args.model)

    # Train with augmentations suited for security camera footage
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        fliplr=0.5,       # Horizontal flip for varied approach directions
        hsv_v=0.4,        # Brightness variation for day/night lighting
        mosaic=1.0,       # Mosaic augmentation for multi-scale robustness
    )

    # Evaluate on the validation split
    metrics = model.val()
    print("\n--- Validation Metrics ---")
    print(f"Precision (B): {metrics.box.mp:.4f}")
    print(f"Recall    (B): {metrics.box.mr:.4f}")
    print(f"mAP50     (B): {metrics.box.map50:.4f}")
    print(f"mAP50-95  (B): {metrics.box.map:.4f}")
    if hasattr(metrics, "speed"):
        print(f"Speed (ms/img): {metrics.speed}")


if __name__ == "__main__":
    main()
