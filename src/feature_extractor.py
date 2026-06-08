"""
feature_extractor.py  (v3 — robust to webcam quirks)
----------------------------------------------------
Pulls geometric + texture features from a detected face using ONLY
OpenCV Haar cascades and basic image statistics. No training.

v3 fixes (after live-testing):
  * Haar cascade returns a SQUARE box, so the raw face rectangle's
    `face_ratio` is always ~1.0 (useless).  We now estimate the *true*
    face length by looking for the chin row inside the box.
  * `smoothness` on a webcam forehead is dominated by highlights and
    JPEG denoising → it almost always reads 1.0 → pushed everyone to
    "female".  Now we use CLAHE-normalised forehead + a stricter
    scale, and we IGNORE smoothness entirely if facial_hair > 0.15.
  * `facial_hair` now also incorporates *texture* (edge density in
    the lower face), so a beard that's similar in colour to skin
    still registers via the high-frequency hair texture.
  * Mild histogram equalisation on the whole face for stability under
    uneven lighting.
"""

import cv2
import numpy as np


_CASCADE_DIR  = cv2.data.haarcascades
face_cascade  = cv2.CascadeClassifier(_CASCADE_DIR + "haarcascade_frontalface_default.xml")
eye_cascade   = cv2.CascadeClassifier(_CASCADE_DIR + "haarcascade_eye.xml")

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def detect_faces(gray_frame):
    return face_cascade.detectMultiScale(
        gray_frame, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
    )


def _safe_div(a, b):
    return a / b if b else 0.0


def extract_features(gray_face_raw):
    """
    Given a grayscale face ROI, return (features_dict, debug_dict).
    """
    # Light histogram normalisation — fixes the "blown-out forehead"
    # problem that makes webcam skin look perfectly smooth.
    gray_face = _clahe.apply(gray_face_raw)
    h, w = gray_face.shape[:2]

    # -----------------------------------------------------------------
    # Region definitions (in fractions of the box)
    # -----------------------------------------------------------------
    forehead = gray_face[int(h * 0.08):int(h * 0.25),
                         int(w * 0.25):int(w * 0.75)]
    lower    = gray_face[int(h * 0.58):int(h * 0.95),
                         int(w * 0.15):int(w * 0.85)]
    middle   = gray_face[int(h * 0.30):int(h * 0.55),
                         int(w * 0.20):int(w * 0.80)]   # nose/cheek

    forehead_mean = float(np.mean(forehead)) if forehead.size else 128.0
    middle_mean   = float(np.mean(middle))   if middle.size   else 128.0
    lower_mean    = float(np.mean(lower))    if lower.size    else 128.0

    # -----------------------------------------------------------------
    # 1. jaw_ratio  – widest part of the lower silhouette / face width
    # -----------------------------------------------------------------
    lower_full = gray_face[int(h * 0.65):, :]
    if lower_full.size:
        blurred = cv2.GaussianBlur(lower_full, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        widths = []
        for row in closed:
            xs = np.where(row > 0)[0]
            if xs.size >= 2:
                widths.append(xs[-1] - xs[0])
        jaw_width = int(np.median(widths)) if widths else int(w * 0.6)
        jaw_ratio = _safe_div(jaw_width, w)
    else:
        jaw_ratio = 0.6

    # -----------------------------------------------------------------
    # 2. face_ratio  – APPROXIMATED true face length / width
    # -----------------------------------------------------------------
    # The Haar cascade returns a near-square box.  Estimate the chin
    # by finding the lowest row in which the centre column is still
    # noticeably darker than the box's average (skin → background).
    centre_col = gray_face[:, int(w * 0.40):int(w * 0.60)].mean(axis=1)
    bg_thresh  = centre_col.mean() - 10
    skin_rows  = np.where(centre_col > bg_thresh)[0]
    if skin_rows.size:
        chin_y = int(skin_rows[-1])
    else:
        chin_y = h
    estimated_face_height = chin_y
    # Faces in reality have ratios ~1.25..1.7; if our estimator failed
    # and we got <1.05, fall back to a neutral 1.30.
    face_ratio = _safe_div(estimated_face_height, w)
    if face_ratio < 1.05:
        face_ratio = 1.30

    # -----------------------------------------------------------------
    # 3. eye_spacing  – via Haar eye cascade
    # -----------------------------------------------------------------
    eyes = eye_cascade.detectMultiScale(
        gray_face[: int(h * 0.6), :],
        scaleFactor=1.15, minNeighbors=8, minSize=(15, 15),
    )
    if len(eyes) >= 2:
        eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
        cx1 = eyes[0][0] + eyes[0][2] / 2
        cx2 = eyes[1][0] + eyes[1][2] / 2
        eye_spacing = _safe_div(abs(cx1 - cx2), w)
    else:
        eye_spacing = 0.4

    # -----------------------------------------------------------------
    # 4. smoothness  – forehead Laplacian variance, stricter scale.
    # -----------------------------------------------------------------
    if forehead.size:
        lap_var = float(cv2.Laplacian(forehead, cv2.CV_64F).var())
        # After CLAHE, even smooth skin gives lap_var ~ 40..150.
        # Treat <30 as suspicious (probably an overexposed patch).
        if lap_var < 30:
            smoothness = 0.50         # discard, use neutral
        else:
            smoothness = float(np.clip(1.0 - (lap_var - 60) / 200.0, 0.0, 1.0))
    else:
        smoothness = 0.5
        lap_var = 0.0

    # -----------------------------------------------------------------
    # 5. facial_hair  – combine darkness gap AND lower-face edge density
    # -----------------------------------------------------------------
    if lower.size and forehead.size:
        # (a) Brightness gap (forehead vs lower face)
        brightness_gap = max(0.0, forehead_mean - lower_mean) / 50.0

        # (b) Dark pixel ratio (anything noticeably darker than skin)
        skin_ref = max(forehead_mean, middle_mean)
        dark_thresh = skin_ref - 20
        dark_ratio = _safe_div(int(np.count_nonzero(lower < dark_thresh)),
                               lower.size)

        # (c) Edge / texture density in the lower face (hair = many edges)
        lower_edges = cv2.Canny(cv2.GaussianBlur(lower, (3, 3), 0), 50, 130)
        edge_density = _safe_div(int(np.count_nonzero(lower_edges)),
                                 lower.size)
        # Empirically, clean skin ~0.02, stubble ~0.08, full beard ~0.18+
        edge_score = float(np.clip(edge_density / 0.15, 0.0, 1.0))

        facial_hair = float(np.clip(0.45 * brightness_gap +
                                    0.35 * dark_ratio +
                                    0.55 * edge_score, 0.0, 1.0))
    else:
        facial_hair = 0.0
        brightness_gap = dark_ratio = edge_score = 0.0

    # -----------------------------------------------------------------
    # IMPORTANT: if there's clearly hair, smoothness is meaningless
    # (the cheek/cheekbone area is partly covered).  Neutralise it.
    # -----------------------------------------------------------------
    if facial_hair > 0.15:
        smoothness = min(smoothness, 0.45)

    features = {
        "jaw_ratio":   round(jaw_ratio,   3),
        "face_ratio":  round(face_ratio,  3),
        "eye_spacing": round(eye_spacing, 3),
        "smoothness":  round(smoothness,  3),
        "facial_hair": round(facial_hair, 3),
    }
    debug = {
        "forehead_mean":  round(forehead_mean, 1),
        "middle_mean":    round(middle_mean, 1),
        "lower_mean":     round(lower_mean, 1),
        "lap_var":        round(lap_var, 1),
        "brightness_gap": round(brightness_gap, 3),
        "dark_ratio":     round(dark_ratio, 3),
        "edge_score":     round(edge_score, 3),
        "chin_y":         chin_y,
        "h":              h,
    }
    return features, debug
