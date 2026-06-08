MOTORCYCLE_CLASS_ID = 3  # COCO class index for motorcycle

def filter_motorcycles(detections):
    return [d for d in detections if d["class_id"] == MOTORCYCLE_CLASS_ID]
