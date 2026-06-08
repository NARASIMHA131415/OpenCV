"""
download_models.py
------------------
One-shot downloader for the four pre-trained model files.
Run this ONCE after cloning / unzipping:

    python download_models.py

Files (~48 MB total) are saved to ./models/ next to this script.
"""

import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

FILES = [
    # (filename, url, approx_size_bytes)
    ("opencv_face_detector.pbtxt",
     "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/opencv_face_detector.pbtxt",
     34_912),
    ("opencv_face_detector_uint8.pb",
     "https://github.com/spmallick/learnopencv/raw/master/AgeGender/opencv_face_detector_uint8.pb",
     2_727_750),
    ("gender_deploy.prototxt",
     "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/gender_deploy.prototxt",
     2_309),
    ("gender_net.caffemodel",
     "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/gender_net.caffemodel",
     45_649_168),
]


def human(n):
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def download(url, dest, expected_size=None):
    if os.path.exists(dest):
        sz = os.path.getsize(dest)
        if expected_size is None or sz >= expected_size * 0.9:
            print(f"  [skip] {os.path.basename(dest)} already present ({human(sz)})")
            return
        print(f"  [redo] {os.path.basename(dest)} looks incomplete ({human(sz)}), re-downloading")
    print(f"  -> {url}")
    print(f"     saving to {dest} ...")

    def _report(block, blocksize, total):
        if total <= 0:
            return
        done = min(block * blocksize, total)
        bar = "#" * int(40 * done / total)
        sys.stdout.write(f"\r     [{bar:40s}] {human(done)} / {human(total)}")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, dest, _report)
    print()


def main():
    print(f"Downloading models to: {MODELS_DIR}")
    for fname, url, sz in FILES:
        dest = os.path.join(MODELS_DIR, fname)
        try:
            download(url, dest, sz)
        except Exception as e:
            print(f"  !! FAILED to download {fname}: {e}")
            print(f"     You can manually download from:\n     {url}")
            print(f"     and place it at: {dest}")
    print("\nDone.  You can now run:  python src/app.py")


if __name__ == "__main__":
    main()
