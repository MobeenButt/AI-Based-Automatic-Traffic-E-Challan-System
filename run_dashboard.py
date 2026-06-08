"""
Start the E-Challan dashboard.
Run: python run_dashboard.py
Then open: http://localhost:5000
"""
import sys, os, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dashboard.app import app, seed_demo_data, get_models, EVIDENCE_DIR, DB_PATH

os.makedirs(EVIDENCE_DIR, exist_ok=True)
seed_demo_data()

# Pre-load models in background so first Analyze request isn't slow
def _warm():
    try:
        print("[Dashboard] Pre-loading models in background...")
        get_models()
        print("[Dashboard] Models ready — Analyze tab is live.")
    except Exception as e:
        print(f"[Dashboard] Model pre-load skipped: {e}")

threading.Thread(target=_warm, daemon=True).start()

print("=" * 48)
print("  E-Challan Dashboard")
print(f"  DB      : {DB_PATH}")
print(f"  Evidence: {EVIDENCE_DIR}")
print("  URL     : http://localhost:5000")
print("  (Models loading in background...)")
print("=" * 48)

app.run(debug=False, port=5000, use_reloader=False, threaded=True)
