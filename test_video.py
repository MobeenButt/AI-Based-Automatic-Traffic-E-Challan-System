"""
Video Detection — writes violations to SQLite DB + saves evidence frames
Usage: python test_video.py                          (uses traffic.mp4)
       python test_video.py --video path/to/vid.mp4
       python test_video.py --video path/to/vid.mp4 --show   (live window)
"""

import argparse
import sqlite3
import os
import cv2
import easyocr
from datetime import datetime
from ultralytics import YOLO

# ── CONFIG ────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
HELMET_MODEL  = os.path.join(BASE_DIR, 'models', 'helmet_detection', 'best.pt')
PLATE_MODEL   = os.path.join(BASE_DIR, 'models', 'plate_detection',  'best.pt')
DB_PATH       = os.path.join(BASE_DIR, 'output', 'challan.db')
EVIDENCE_DIR  = os.path.join(BASE_DIR, 'output', 'evidence')
HELMET_CONF   = 0.50
PLATE_CONF    = 0.35
SKIP_FRAMES   = 3      # process every Nth frame
DEDUP_SECONDS = 60     # ignore same plate within N seconds
LOCATION      = 'Main Boulevard Lahore'

os.makedirs(EVIDENCE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


# ── DB ────────────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS challans (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            track_id      INTEGER,
            plate         TEXT,
            violation     TEXT,
            confidence    REAL,
            timestamp     TEXT,
            evidence_path TEXT,
            status        TEXT DEFAULT 'pending'
        )
    """)
    conn.commit()
    return conn


def save_challan(conn, track_id, plate, conf, ts, evidence_file):
    conn.execute(
        "INSERT INTO challans (track_id,plate,violation,confidence,timestamp,evidence_path,status)"
        " VALUES (?,?,?,?,?,?,'pending')",
        (track_id, plate, "No Helmet", round(conf, 4), ts, evidence_file)
    )
    conn.commit()


# ── HELPERS ──────────────────────────────────────────────────────────────────
def enhance(img):
    """CLAHE contrast enhancement — helps OCR on dark plates."""
    lab        = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b    = cv2.split(lab)
    clahe      = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l          = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def ocr_plate(reader, crop):
    """Run EasyOCR on plate crop, return cleaned text."""
    if crop is None or crop.size == 0:
        return 'UNREADABLE'
    big     = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    big     = enhance(big)
    results = reader.readtext(big)
    text    = ''.join(r[1] for r in results).upper().strip()
    text    = ''.join(c for c in text if c.isalnum() or c == '-')
    return text if len(text) >= 3 else 'UNREADABLE'


def save_evidence(frame, bbox_helmet, plate_text, conf, track_id):
    """Draw annotations and save frame to evidence folder."""
    x1, y1, x2, y2 = bbox_helmet
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(frame, f'NO HELMET ({conf:.0%})', (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

    ts     = datetime.now()
    ts_str = ts.strftime('%Y-%m-%d %H:%M:%S')
    for i, line in enumerate([
        f'Plate: {plate_text}',
        f'Time: {ts_str}',
        f'Violation: No Helmet',
        f'Conf: {conf:.0%}'
    ]):
        cv2.putText(frame, line, (10, 28 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)

    fname = f"violation_{track_id}_{ts.strftime('%Y%m%d_%H%M%S')}.jpg"
    path  = os.path.join(EVIDENCE_DIR, fname)
    cv2.imwrite(path, frame)
    return fname, ts_str


# ── MAIN ─────────────────────────────────────────────────────────────────────
def run(video_path, show_window=False):
    if not os.path.exists(video_path):
        print(f"[ERROR] Video not found: {video_path}")
        return

    print("Loading models...")
    helmet_model = YOLO(HELMET_MODEL)
    plate_model  = YOLO(PLATE_MODEL)
    reader       = easyocr.Reader(['en'], gpu=False)
    print("Models loaded ✅")

    conn         = init_db()
    cap          = cv2.VideoCapture(video_path)
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25
    total        = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Output annotated video
    out_path = os.path.join(BASE_DIR, 'output', 'annotated_output.mp4')
    writer   = cv2.VideoWriter(out_path,
                               cv2.VideoWriter_fourcc(*'mp4v'),
                               fps, (w, h))

    print(f"Video: {w}x{h} @ {fps:.0f}fps | {total} frames")
    print(f"Output video → {out_path}")
    print("Press Q to quit early\n")

    seen_plates  = {}   # plate → last datetime
    track_id_ctr = 0
    violations   = 0
    frame_count  = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        if frame_count % 100 == 0:
            pct = frame_count / max(total, 1) * 100
            print(f"  Progress: {frame_count}/{total} ({pct:.0f}%) | violations: {violations}")

        if frame_count % SKIP_FRAMES != 0:
            writer.write(frame)
            continue

        annotated = frame.copy()

        # ── Helmet detection ──────────────────────────────────────────────
        h_results = helmet_model(frame, conf=HELMET_CONF, verbose=False)[0]
        no_helmet_boxes = []

        for box in h_results.boxes:
            cls   = int(box.cls[0])
            label = helmet_model.names[cls]
            conf  = float(box.conf[0])
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            color = (0, 255, 0) if cls == 0 else (0, 0, 255)
            cv2.rectangle(annotated, (x1,y1), (x2,y2), color, 2)
            cv2.putText(annotated, f'{label} {conf:.2f}',
                        (x1, max(y1-8,14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            if cls == 1:   # no_helmet
                no_helmet_boxes.append((x1, y1, x2, y2, conf))

        # ── Process each violation ────────────────────────────────────────
        for (x1, y1, x2, y2, conf) in no_helmet_boxes:
            # Plate detection on full frame
            plate_text = 'UNREADABLE'
            p_results  = plate_model(frame, conf=PLATE_CONF, verbose=False)[0]
            for pbox in p_results.boxes:
                cls_name = plate_model.names[int(pbox.cls[0])]
                if 'plate' in cls_name.lower() or 'license' in cls_name.lower():
                    px1,py1,px2,py2 = map(int, pbox.xyxy[0])
                    crop       = frame[py1:py2, px1:px2]
                    plate_text = ocr_plate(reader, crop)
                    cv2.rectangle(annotated, (px1,py1), (px2,py2), (255,165,0), 2)
                    cv2.putText(annotated, plate_text, (px1, max(py1-8,14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,165,0), 2)
                    break

            # Dedup by plate + time window
            now = datetime.now()
            if plate_text in seen_plates:
                delta = (now - seen_plates[plate_text]).total_seconds()
                if delta < DEDUP_SECONDS:
                    continue
            seen_plates[plate_text] = now

            # Save evidence + DB
            track_id_ctr += 1
            ev_frame = annotated.copy()
            fname, ts_str = save_evidence(ev_frame, (x1,y1,x2,y2),
                                          plate_text, conf, track_id_ctr)
            save_challan(conn, track_id_ctr, plate_text, conf, ts_str, fname)
            violations += 1
            print(f"  🚨 CHALLAN #{violations} → plate={plate_text} conf={conf:.0%}")

        cv2.putText(annotated, f'Violations: {violations}',
                    (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        writer.write(annotated)

        if show_window:
            cv2.imshow('E-Challan Detection', annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Stopped by user.")
                break

    cap.release()
    writer.release()
    if show_window:
        cv2.destroyAllWindows()
    conn.close()

    print(f"\n{'='*45}")
    print(f"  DONE — {violations} violations recorded")
    print(f"  DB           : {DB_PATH}")
    print(f"  Evidence     : {EVIDENCE_DIR}")
    print(f"  Output video : {out_path}")
    print(f"  Dashboard    : python -m dashboard.app")
    print(f"{'='*45}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', default='traffic.mp4',
                        help='Path to input video (default: traffic.mp4)')
    parser.add_argument('--show', action='store_true',
                        help='Show live detection window')
    args = parser.parse_args()
    run(args.video, show_window=args.show)
