"""
Traffic E-Challan System — Main Entry Point
Usage:
    python main.py                          # uses config/config.yaml defaults
    python main.py --video path/to/video    # custom video
    python main.py --dashboard              # launch Flask dashboard only
"""

import argparse
import os
import sys

def run_pipeline(video_path=None, config_path="config/config.yaml"):
    # Patch config if custom video provided
    if video_path:
        import yaml
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        cfg["paths"]["video_input"] = video_path
        tmp_cfg = "config/_tmp_config.yaml"
        with open(tmp_cfg, "w") as f:
            yaml.dump(cfg, f)
        config_path = tmp_cfg

    from src.pipeline import EChallanPipeline
    pipeline = EChallanPipeline(config_path=config_path)
    pipeline.run()

    if video_path:
        try:
            os.remove("config/_tmp_config.yaml")
        except:
            pass

def run_dashboard():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "dashboard"))
    from dashboard.app import app
    print("[INFO] Dashboard running at http://localhost:5000")
    app.run(debug=False, port=5000)

def check_models():
    import yaml
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)
    helmet_ok = os.path.exists(cfg["paths"]["helmet_model"])
    plate_ok = os.path.exists(cfg["paths"]["plate_model"])
    video_ok = os.path.exists(cfg["paths"]["video_input"])

    print("\n=== System Check ===")
    print(f"  Helmet model : {'OK' if helmet_ok else 'MISSING — run train_helmet.py on Colab'}")
    print(f"  Plate model  : {'OK' if plate_ok else 'MISSING — run train_plate.py on Colab'}")
    print(f"  Input video  : {'OK' if video_ok else 'MISSING — place video in datasets/videos/input.mp4'}")
    print("====================\n")
    return helmet_ok and plate_ok and video_ok

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Traffic E-Challan System")
    parser.add_argument("--video", type=str, help="Path to input video file")
    parser.add_argument("--dashboard", action="store_true", help="Launch Flask dashboard only")
    parser.add_argument("--check", action="store_true", help="Check if models and video exist")
    args = parser.parse_args()

    if args.check:
        check_models()
    elif args.dashboard:
        run_dashboard()
    else:
        if not check_models():
            print("[ERROR] Missing models or video. See above.")
            print("  -> Train models on Google Colab using train_helmet.py and train_plate.py")
            print("  -> Place trained best.pt in models/helmet_detection/ and models/plate_detection/")
            print("  -> Place video in datasets/videos/input.mp4")
            sys.exit(1)
        run_pipeline(video_path=args.video)
