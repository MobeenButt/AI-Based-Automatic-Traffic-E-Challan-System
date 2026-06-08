import sqlite3
import os
from pathlib import Path
from src.utils.config_loader import load_config
from src.frame_extraction import FrameExtractor
from src.vehicle_detection import VehicleDetector
from src.motorcycle_filter import filter_motorcycles
from src.helmet_detection import HelmetDetector
from src.tracking import BikeTracker
from src.plate_detection import PlateDetector
from src.ocr import PlateReader
from src.evidence import EvidenceEngine

class EChallanPipeline:
    def __init__(self, config_path="config/config.yaml"):
        cfg = load_config(config_path)

        self.frame_extractor = FrameExtractor(cfg["paths"]["video_input"])
        self.vehicle_detector = VehicleDetector(
            conf=cfg["detection"]["confidence_threshold"],
            iou=cfg["detection"]["iou_threshold"]
        )
        self.helmet_detector = HelmetDetector(cfg["paths"]["helmet_model"])
        self.tracker = BikeTracker(
            iou_threshold=cfg["tracking"]["iou_threshold"],
            max_miss=cfg["tracking"]["max_miss_frames"]
        )
        self.plate_detector = PlateDetector(cfg["paths"]["plate_model"])
        self.plate_reader = PlateReader()
        self.evidence = EvidenceEngine(cfg["paths"]["evidence_output"])
        self.challaned_ids = set()
        self._init_db(cfg["database"]["path"])

    def _init_db(self, db_path):
        os.makedirs(Path(db_path).parent, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS challans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                track_id INTEGER,
                plate TEXT,
                violation TEXT,
                confidence REAL,
                timestamp TEXT,
                evidence_path TEXT,
                status TEXT DEFAULT 'pending'
            )
        """)
        self.conn.commit()

    def _save_challan(self, track_id, plate, violation, conf, ts, evidence_path):
        self.conn.execute(
            "INSERT INTO challans (track_id, plate, violation, confidence, timestamp, evidence_path) VALUES (?, ?, ?, ?, ?, ?)",
            (track_id, plate, violation, conf, ts, evidence_path)
        )
        self.conn.commit()

    def run(self):
        for frame_idx, frame in self.frame_extractor:
            detections = self.vehicle_detector.detect(frame)
            bikes = filter_motorcycles(detections)
            bikes = self.tracker.update(bikes)

            for bike in bikes:
                tid = bike["track_id"]
                if tid in self.challaned_ids:
                    continue

                x1, y1, x2, y2 = [int(v) for v in bike["bbox"]]
                bike_crop = frame[y1:y2, x1:x2]
                if bike_crop.size == 0:
                    continue

                is_violation, conf = self.helmet_detector.check_violation(bike_crop)
                if is_violation:
                    plates = self.plate_detector.detect(frame)
                    plate_text = "UNREADABLE"
                    if plates:
                        px1, py1, px2, py2 = [int(v) for v in plates[0]["bbox"]]
                        plate_crop = frame[py1:py2, px1:px2]
                        if plate_crop.size > 0:
                            result, _ = self.plate_reader.read(plate_crop)
                            if result:
                                plate_text = result

                    path, ts = self.evidence.generate(
                        frame.copy(), bike["bbox"], plate_text, conf, tid
                    )
                    self._save_challan(tid, plate_text, "No Helmet", conf, ts, path)
                    self.challaned_ids.add(tid)
                    print(f"[CHALLAN] #{tid} | Plate: {plate_text} | Confidence: {conf:.2%}")

        self.conn.close()

if __name__ == "__main__":
    pipeline = EChallanPipeline()
    pipeline.run()
