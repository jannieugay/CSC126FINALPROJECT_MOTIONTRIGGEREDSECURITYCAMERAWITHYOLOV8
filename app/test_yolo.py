"""
YOLOv8 Inference & Testing Script
CSC 126 - Graphics and Visual Computing (Final Project - Option 1)

Tests a trained YOLOv8 weight file (best.pt) on unseen images, folders,
videos, or a live webcam feed, and prints detected classes, confidence
scores, and inference speed.

Usage:
    python app/test_yolo.py --weights runs/detect/security_yolo/weights/best.pt --source path/to/test_video.mp4
"""

import argparse
import os
import sys
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 inference on unseen images or videos."
    )
    parser.add_argument(
        "--weights", default="runs/detect/security_yolo/weights/best.pt",
        help="Path to trained weights (.pt). Default: runs/detect/security_yolo/weights/best.pt"
    )
    parser.add_argument(
        "--source", required=True,
        help="Path to image, folder, video file, or webcam index (e.g. 0)."
    )
    parser.add_argument(
        "--conf", type=float, default=0.40,
        help="Confidence threshold (0-1). Default: 0.40."
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Inference image size. Default: 640."
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="Do not save annotated predictions to runs/detect/predict*."
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display predictions in a window during inference."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.weights):
        print(f"[ERROR] Weight file not found: {args.weights}")
        print("Train the model first using app/train_yolo.py (or download best.pt from Colab).")
        sys.exit(1)

    model = YOLO(args.weights)
    source = int(args.source) if args.source.isdigit() else args.source

    results = model.predict(
        source=source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=not args.no_save,
        show=args.show,
        stream=True,
    )

    total_frames = 0
    class_counts = {}
    for idx, res in enumerate(results, start=1):
        total_frames += 1
        boxes = res.boxes
        detections = []
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0])
                label = res.names[cls_id]
                score = float(box.conf[0])
                class_counts[label] = class_counts.get(label, 0) + 1
                detections.append(f"{label} ({score:.2f})")

        speed = res.speed.get("inference", 0.0) if hasattr(res, "speed") else 0.0
        summary = ", ".join(detections) if detections else "No detections"
        print(f"[Frame {idx}] {summary} | inference: {speed:.1f} ms")

    print("\n--- Inference Summary ---")
    print(f"Frames/Images processed: {total_frames}")
    print(f"Detections by class: {class_counts if class_counts else 'None'}")
    if not args.no_save:
        print("Annotated outputs saved under runs/detect/")


if __name__ == "__main__":
    main()
