from ultralytics import YOLO

class VehicleDetector:
    def __init__(self, model_path="yolov8n.pt", conf=0.5, iou=0.5):
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou

    def detect(self, frame):
        results = self.model(frame, conf=self.conf, iou=self.iou, verbose=False)[0]
        detections = []
        for box in results.boxes:
            detections.append({
                "class_id": int(box.cls[0]),
                "class_name": results.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "bbox": [float(x) for x in box.xyxy[0]]
            })
        return detections
