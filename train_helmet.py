"""
Helmet Detection Model Training
--------------------------------
Run this on Google Colab (T4 GPU), NOT locally.

Steps before running:
1. Upload your merged helmet dataset to Colab
2. Make sure data.yaml points to correct paths
3. Set device='0' for GPU

Dataset to use (merge these on Roboflow first):
- https://universe.roboflow.com/gw-khadatkar-and-sv-wasule/helmet-and-no-helmet-rider-detection
- https://universe.roboflow.com/bike-helmets/bike-helmet-detection-2vdjo
- https://universe.roboflow.com/helmetdetection-and-numberplatedetection/helmet-detection-and-number-plate-detection-gqppa

Class names must be unified to: helmet, no_helmet
"""

from ultralytics import YOLO
import os

# Transfer learning from medium model — do NOT train from scratch
model = YOLO("yolov8m.pt")

results = model.train(
    data="datasets/helmet/data.yaml",  # update path in Colab
    epochs=100,
    imgsz=640,
    batch=16,           # reduce to 8 if Colab runs out of memory
    device=0,           # GPU — use 'cpu' only for testing
    patience=20,        # early stopping: stops if no improvement for 20 epochs
    lr0=0.01,
    lrf=0.001,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    augment=True,
    hsv_h=0.015,        # color augmentation
    hsv_s=0.7,
    hsv_v=0.4,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
    name="helmet_model",
    project="models/helmet_detection",
    exist_ok=True,
    save=True,
    save_period=10,     # save checkpoint every 10 epochs
)

print("\n[DONE] Training complete.")
print(f"Best model saved at: models/helmet_detection/helmet_model/weights/best.pt")
print("\nCopy best.pt to: models/helmet_detection/best.pt")
