# Gender Estimator — Pre-trained DNN + Fuzzy Smoother

A desktop app that uses:
* **OpenCV DNN** for face detection (pre-trained ResNet-SSD)
* **Levi & Hassner gender_net.caffemodel** — pre-trained gender CNN
  (we do **NOT** train it, we only run inference)
* **scikit-fuzzy** Mamdani inference for confidence smoothing and
  calibration across frames

> Honest note on the design:
> Hand-written fuzzy rules over geometric features (the previous
> versions of this project) cannot reliably tell male from female on
> noisy webcam input — the natural overlap is too large.  The
> well-known, freely-available pre-trained CNN gives ~90%+ real-world
> accuracy.  **Fuzzy logic** is now applied where it actually helps:
> on top of the DNN, to fuse the current frame's probability with the
> rolling temporal average and a stability score, suppressing flicker
> and abstaining ("Unsure") when the signal is unreliable.

---

## How it works

```
   webcam frame
        │
        ▼
[ OpenCV DNN face detector  ]   pre-trained ResNet-SSD
        │
        ▼   (cropped face, padded)
[ gender_net.caffemodel     ]   pre-trained Levi & Hassner CNN
        │
        ▼   P(male)
[ Fuzzy decision smoother   ]   Mamdani: fuses
        │                           • instantaneous P(male)
        │                           • 15-frame rolling average
        │                           • stability (1 - std)
        ▼
   Smoothed score 0..100  →  Male / Female / Unsure
```

The fuzzy system has 7 Mamdani rules over 3 antecedents
(`p_inst`, `p_avg`, `stab`) and one consequent (`score`).

---

## Install

```bash
cd gender_fuzzy_app
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

python -m pip install -r requirements.txt
```

If `pip` is blocked by Windows Application Control (corporate laptop):
```powershell
python -m pip install --user -r requirements.txt
```

## Download the pre-trained models (one-time, ~48 MB)

```bash
python download_models.py
```

This downloads four files into `./models/`:

| File                             | Size   | Purpose                          |
|----------------------------------|-------:|----------------------------------|
| `opencv_face_detector.pbtxt`     |  35 KB | Face-detector graph              |
| `opencv_face_detector_uint8.pb`  | 2.7 MB | Face-detector weights            |
| `gender_deploy.prototxt`         | 2.3 KB | Gender-net architecture          |
| `gender_net.caffemodel`          |  44 MB | Gender-net weights (Levi/Hassner)|

If your network blocks the download, the script prints the direct
URLs so you can grab them manually and drop them in `./models/`.

## Run

```bash
python src/app.py
```

Click **Start**, allow camera access, point your face at the camera.

The PowerShell / terminal window also prints lines like:
```
[gender] Male   smooth= 79.1  raw_p_male=0.952  avg=0.913  stab=0.954
```
for live debugging.

---

## File layout

```
gender_fuzzy_app/
├── README.md
├── NEXT_STEPS.md
├── requirements.txt
├── download_models.py
├── models/                         # populated by download_models.py
│   ├── gender_deploy.prototxt
│   ├── gender_net.caffemodel
│   ├── opencv_face_detector.pbtxt
│   └── opencv_face_detector_uint8.pb
└── src/
    ├── app.py                      # Tkinter + OpenCV GUI
    ├── dnn_gender.py               # Pre-trained DNN wrapper
    ├── fuzzy_confidence.py         # ★ Mamdani fuzzy smoother (main fuzzy)
    ├── fuzzy_engine.py             # Older 10-feature fuzzy engine (kept)
    ├── landmark_features.py        # MediaPipe extractor (kept)
    └── feature_extractor.py        # Haar fallback extractor (kept)
```

The new pipeline (`app.py` → `dnn_gender.py` → `fuzzy_confidence.py`)
is what the GUI uses.  The older files are kept for reference / so
you can compare approaches.

---

## Troubleshooting

| Problem                               | Fix                                                         |
|---------------------------------------|-------------------------------------------------------------|
| "Could not load pre-trained models"   | Run `python download_models.py`                              |
| `cannot open webcam`                  | Change `cv2.VideoCapture(0)` in `app.py` to `1` or `2`.      |
| `ModuleNotFoundError: skfuzzy`        | `python -m pip install scikit-fuzzy scipy networkx`          |
| `ImportError: libGL.so.1` on Linux    | `sudo apt-get install -y libgl1`                             |
| Tkinter missing on Linux              | `sudo apt-get install -y python3-tk`                         |
| Wrong prediction on one face          | Try better/even lighting; the DNN is sensitive to extreme illumination. The fuzzy smoother needs ~5 stable frames before committing. |

---

## Credits

* Face-detection model — OpenCV
* Gender model — *Age and Gender Classification Using Convolutional
  Neural Networks*, **Gil Levi & Tal Hassner**, CVPR-W 2015.
  [Project page](http://www.openu.ac.il/home/hassner/projects/cnn_agegender/)
* Fuzzy logic — [scikit-fuzzy](https://pythonhosted.org/scikit-fuzzy/)
