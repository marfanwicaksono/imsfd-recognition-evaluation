#!/usr/bin/env python3
"""
Download pretrained weights for face recognition models.

Models and their sources:
  - ArcFace R50 (MS1MV2):    insightface model zoo (OneDrive, manual)
  - ArcFace R100 (MS1MV2):   insightface model zoo (OneDrive, manual)
  - AdaFace R100 (WebFace4M): AdaFace GitHub (Google Drive)
  - AdaFace R50 (MS1MV2):    AdaFace GitHub (Google Drive)
  - MagFace R100 (MS1MV2):   MagFace authors (Google Drive)
  - ElasticFace-Arc R100 (MS1MV2): ElasticFace authors (Google Drive folder)

FaceNet weights are auto-downloaded by facenet-pytorch, no manual step needed.

Usage:
    python download_weights.py           # Download all
    python download_weights.py adaface   # Download only AdaFace weights
"""

import os
import sys
import subprocess
import tempfile
import shutil
from pathlib import Path

WEIGHTS_DIR = Path(__file__).parent / "weights"


# Official pretrained weights from each paper's repository.
WEIGHT_SOURCES = {
    "adaface_r100": {
        "filename": "adaface_ir100_webface4m.pth",
        "gdrive_id": "18jQkqB0avFqWa0Pas52g54xNshUOQJpQ",
        "description": "AdaFace IResNet100 trained on WebFace4M",
        "type": "file",
    },
    "adaface_r50": {
        "filename": "adaface_ir50_ms1mv2.pth",
        "gdrive_id": "1eUaSHG4pGlIZK7hBkqjyp2fc2epKoBvI",
        "description": "AdaFace IResNet50 trained on MS1MV2",
        "type": "file",
    },
    "magface_r100": {
        "filename": "magface_ir100_ms1mv2.pth",
        "gdrive_id": "1Bd87admxOZvbIOAyTkGEntsEz3fyMt7H",
        "description": "MagFace IResNet100 trained on MS1MV2",
        "type": "file",
    },
    "elasticface_r100": {
        "filename": "elasticface_arc_r100.pth",
        "gdrive_id": "1q3ws_BQLmgXyiy2msvHummXq4pRqc1rx",
        "description": "ElasticFace-Arc IResNet100 trained on MS1MV2",
        "type": "folder",  # ElasticFace stores in a folder with 295672backbone.pth
        "inner_filename": "295672backbone.pth",
    },
    "arcface_r50": {
        "filename": "arcface_r50.pth",
        "description": "ArcFace IResNet50 trained on MS1MV2",
        "type": "manual",
        "url": "https://1drv.ms/u/s!AswpsDO2toNKq0lWY69vN58GR6mw?e=p9Ov5d",
        "instructions": (
            "1. Open: https://1drv.ms/u/s!AswpsDO2toNKq0lWY69vN58GR6mw?e=p9Ov5d\n"
            "2. Navigate to ms1mv2_r50/ folder\n"
            "3. Download backbone.pth\n"
            "4. Save as: weights/arcface_r50.pth"
        ),
    },
    "arcface_r100": {
        "filename": "arcface_r100.pth",
        "description": "ArcFace IResNet100 trained on MS1MV2",
        "type": "manual",
        "url": "https://1drv.ms/u/s!AswpsDO2toNKq0lWY69vN58GR6mw?e=p9Ov5d",
        "instructions": (
            "1. Open: https://1drv.ms/u/s!AswpsDO2toNKq0lWY69vN58GR6mw?e=p9Ov5d\n"
            "2. Navigate to ms1mv2_r100/ folder\n"
            "3. Download backbone.pth\n"
            "4. Save as: weights/arcface_r100.pth"
        ),
    },
}


def ensure_gdown():
    try:
        import gdown
        return gdown
    except ImportError:
        print("Installing gdown...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown", "-q"])
        import gdown
        return gdown


def download_gdrive_file(file_id: str, output_path: str, description: str):
    """Download a single file from Google Drive."""
    gdown = ensure_gdown()
    print(f"  Downloading {description}...")
    print(f"  -> {output_path}")
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, output_path, quiet=False, fuzzy=True)

    if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
        print(f"  OK ({os.path.getsize(output_path) / 1e6:.1f} MB)")
        return True
    print(f"  FAILED: file is missing or too small.")
    if os.path.exists(output_path):
        os.remove(output_path)
    return False


def download_gdrive_folder(folder_id: str, inner_filename: str,
                           output_path: str, description: str):
    """Download a folder from Google Drive and extract a specific file."""
    gdown = ensure_gdown()
    print(f"  Downloading folder for {description}...")

    with tempfile.TemporaryDirectory() as tmpdir:
        gdown.download_folder(
            id=folder_id, output=tmpdir, quiet=False
        )
        # Find the target file
        for root, dirs, files in os.walk(tmpdir):
            for f in files:
                if f == inner_filename or f.endswith("backbone.pth"):
                    src = os.path.join(root, f)
                    shutil.copy2(src, output_path)
                    print(f"  OK ({os.path.getsize(output_path) / 1e6:.1f} MB)")
                    return True
    print(f"  FAILED: could not find {inner_filename} in downloaded folder.")
    return False


def download_model(model_key: str):
    """Download weights for a specific model."""
    if model_key not in WEIGHT_SOURCES:
        print(f"Unknown model: {model_key}")
        return False

    info = WEIGHT_SOURCES[model_key]
    output_path = str(WEIGHTS_DIR / info["filename"])

    if os.path.exists(output_path):
        size_mb = os.path.getsize(output_path) / 1e6
        print(f"  {info['filename']} already exists ({size_mb:.1f} MB), skipping.")
        return True

    if info["type"] == "manual":
        print(f"  {info['description']} requires manual download:")
        print(f"  {info['instructions']}")
        return False

    if info["type"] == "folder":
        return download_gdrive_folder(
            info["gdrive_id"], info.get("inner_filename", "backbone.pth"),
            output_path, info["description"]
        )

    return download_gdrive_file(info["gdrive_id"], output_path, info["description"])


def main():
    WEIGHTS_DIR.mkdir(exist_ok=True)

    # Determine which models to download
    if len(sys.argv) > 1:
        targets = []
        for arg in sys.argv[1:]:
            matched = [k for k in WEIGHT_SOURCES if arg.lower() in k.lower()]
            targets.extend(matched)
        if not targets:
            print(f"No matching models for: {sys.argv[1:]}")
            print(f"Available: {list(WEIGHT_SOURCES.keys())}")
            sys.exit(1)
    else:
        targets = list(WEIGHT_SOURCES.keys())

    print(f"Downloading weights for {len(targets)} model(s)...\n")
    print(f"Weights directory: {WEIGHTS_DIR}\n")

    results = {}
    for key in targets:
        print(f"[{key}]")
        try:
            results[key] = download_model(key)
        except Exception as e:
            print(f"  ERROR: {e}")
            results[key] = False
        print()

    print("=" * 60)
    print("Summary:")
    for key, ok in results.items():
        status = "OK" if ok else "MANUAL/FAILED"
        print(f"  {key:25s} {status}")

    print()
    print("Note: FaceNet weights are auto-downloaded by facenet-pytorch")
    print("      (no manual download needed).")

    manual = [k for k in results if WEIGHT_SOURCES[k]["type"] == "manual"]
    if manual:
        print(f"\nManual downloads needed for: {manual}")
        for k in manual:
            info = WEIGHT_SOURCES[k]
            print(f"\n  [{k}]")
            print(f"  {info['instructions']}")

    failed = [k for k, v in results.items()
              if not v and WEIGHT_SOURCES[k]["type"] != "manual"]
    if failed:
        print(f"\n{len(failed)} auto-download(s) failed. You can retry with:")
        print(f"  python download_weights.py {' '.join(failed)}")
        print()
        print("Manual download links:")
        for k in failed:
            info = WEIGHT_SOURCES[k]
            gid = info.get("gdrive_id", "N/A")
            print(f"  {k}: https://drive.google.com/file/d/{gid}")
            print(f"    -> save as: {WEIGHTS_DIR / info['filename']}")


if __name__ == "__main__":
    main()
