import cv2
import os
from datetime import datetime

class EvidenceEngine:
    def __init__(self, output_dir="output/evidence"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate(self, frame, bike_bbox, plate_text, violation_conf, track_id):
        x1, y1, x2, y2 = [int(v) for v in bike_bbox]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"NO HELMET ({violation_conf:.2f})", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        info = [
            f"Plate: {plate_text}",
            f"Time: {timestamp}",
            f"Violation: No Helmet",
            f"Confidence: {violation_conf:.2%}"
        ]
        for i, line in enumerate(info):
            cv2.putText(frame, line, (10, 30 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        filename = f"violation_{track_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        path = os.path.join(self.output_dir, filename)
        cv2.imwrite(path, frame)
        return path, timestamp
