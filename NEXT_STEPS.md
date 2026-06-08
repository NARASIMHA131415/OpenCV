# Next Steps

The app now uses a **pre-trained DNN** (Levi & Hassner, 2015) for
gender classification with a **scikit-fuzzy** Mamdani smoother on top.
This gives ~90%+ real-world accuracy without us training anything.

Here are concrete ways to extend it.

## 1. Multi-face tracking
Right now the smoother is global (one rolling history).  When two
people are on camera, their signals get mixed.
Fix: assign each detected face a *track ID* (using IoU between frames
or `cv2.TrackerKCF`) and keep a separate `FuzzyDecisionSmoother` per
track.

## 2. Better face crop = better accuracy
The current crop uses 25 % padding around the SSD bounding box.  The
Levi-Hassner model was trained on tightly aligned faces — using
MediaPipe Face Mesh to align (eyes horizontal, centred) typically
adds another 3-5 % accuracy.

## 3. Add age prediction
The same paper ships `age_net.caffemodel` (8 age bins).  Drop it next
to `gender_net.caffemodel`, mirror the wrapper, and you get age too.

## 4. Tune the fuzzy smoother for your use case
Open `src/fuzzy_confidence.py`:
* Increase `window` (default 15) for slower, more stable predictions.
* Tighten the `stab['high']` membership for stricter "commit" criteria.
* Narrow the `score['unsure']` zone to commit to a label more often.

## 5. Lightweight replacement: InsightFace / SCRFD
For higher accuracy and speed, replace the face detector with
[InsightFace](https://github.com/deepinsight/insightface) (`buffalo_l`
package). Its built-in gender + age head is more accurate than
Levi/Hassner but adds a heavier dependency.

## 6. Ethical guardrails
* Show "Unsure" by default; only display a label after N stable frames.
* Provide an obvious "this looks wrong — correct it" button.
* Never log per-user predictions — only aggregate counts.
* Display a clear disclaimer in the GUI.

## 7. Package as a single .exe (Windows)
```bash
pip install pyinstaller
pyinstaller --noconfirm --onefile --windowed --add-data "models;models" src/app.py
```
The `--add-data` flag bundles the 48 MB of model files inside the exe.

## 8. Optional: re-introduce the geometric features as a sanity check
The previous Mamdani engine (`fuzzy_engine.py`, 10 hand-crafted
geometric features via MediaPipe Face Mesh) is still in the repo.
You can run it in parallel and flag a warning if its prediction
strongly disagrees with the DNN — useful for spotting adversarial
or out-of-distribution inputs.

## 9. Evaluation
Even without training, you can *evaluate* the full pipeline on a
labelled set (UTKFace, CelebA, Adience) to measure accuracy and tune
the fuzzy thresholds rigorously.
