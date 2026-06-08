class BikeTracker:
    def __init__(self, iou_threshold=0.3, max_miss=30):
        self.tracks = {}
        self.next_id = 0
        self.iou_threshold = iou_threshold
        self.max_miss = max_miss

    def _iou(self, bbox_a, bbox_b):
        ax1, ay1, ax2, ay2 = bbox_a
        bx1, by1, bx2, by2 = bbox_b
        xi1, yi1 = max(ax1, bx1), max(ay1, by1)
        xi2, yi2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter + 1e-6)

    def update(self, detections):
        matched = set()
        for det in detections:
            bbox = det["bbox"]
            best_id, best_iou = None, 0
            for tid, tdata in self.tracks.items():
                if tid in matched:
                    continue
                iou = self._iou(bbox, tdata["last_bbox"])
                if iou > self.iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_id = tid
            if best_id is not None:
                self.tracks[best_id]["last_bbox"] = bbox
                self.tracks[best_id]["miss_count"] = 0
                matched.add(best_id)
                det["track_id"] = best_id
            else:
                det["track_id"] = self.next_id
                self.tracks[self.next_id] = {"last_bbox": bbox, "miss_count": 0}
                self.next_id += 1

        to_remove = []
        for tid, tdata in self.tracks.items():
            if tid not in matched:
                tdata["miss_count"] += 1
                if tdata["miss_count"] > self.max_miss:
                    to_remove.append(tid)
        for tid in to_remove:
            del self.tracks[tid]

        return detections
