"""
License Plate Detection Model Training
---------------------------------------
Run this on Google Colab (T4 GPU), NOT locally.

Dataset to use:
- Pakistan License Plate Detection (6161 images)
  https://universe.roboflow.com/license-plate-yf8bv/pakistan-license-plate-detection
  
  Download with Roboflow API:
    rf = Roboflow(api_key="YOUR_KEY")
    project = rf.workspace("license-plate-yf8bv").project("pakistan-license-plate-detection")
    version = project.version(1)
    version.download("yolov8", location="datasets/number_plate")

Single class: license_plate
"""

from ultralytics import YOLO

# Transfer learning from medium model
model = YOLO("yolov8m.pt")

results = model.train(
    data="datasets/number_plate/data.yaml",  # update path in Colab
    epochs=80,
    imgsz=640,
    batch=16,           # reduce to 8 if out of memory
    device=0,           # GPU
    patience=15,
    lr0=0.01,
    lrf=0.001,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    augment=True,
    fliplr=0.5,
    mosaic=1.0,
    name="plate_model",
    project="models/plate_detection",
    exist_ok=True,
    save=True,
    save_period=10,
)

print("\n[DONE] Training complete.")
print(f"Best model saved at: models/plate_detection/plate_model/weights/best.pt")
print("\nCopy best.pt to: models/plate_detection/best.pt")
