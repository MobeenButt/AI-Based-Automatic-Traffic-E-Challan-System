from ultralytics import YOLO

class HelmetDetector:
    def __init__(self, model_path, conf=0.5):
        self.model = YOLO(model_path)
        self.conf = conf

    def check_violation(self, bike_crop):
        results = self.model(bike_crop, conf=self.conf, verbose=False)[0]
        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = results.names[cls_id]
            conf = float(box.conf[0])
            if cls_name == "no_helmet" and conf > 0.85:
                return True, conf
        return False, 0.0
