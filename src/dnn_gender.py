"""
dnn_gender.py
-------------
Pre-trained gender classifier (Levi & Hassner 2015 — CaffeNet).
We do NOT train; we only run inference using OpenCV's DNN module.

Pipeline:
  1. OpenCV DNN face detector (ResNet SSD, pre-trained)  finds faces.
  2. Crop + 227x227 + mean-subtract                       prepared blob.
  3. gender_net.caffemodel forward pass                   → softmax(2).
  4. Fuzzy logic                                          → confidence
     label & smoothed score (this is where the "fuzzy"
     requirement is satisfied — it post-processes the raw
     DNN output rather than doing the classification itself,
     which is the only way to get useful accuracy without
     training our own model).
"""

import os
import cv2
import numpy as np

# Mean values the model was trained with (BGR)
GENDER_MEAN = (78.4263377603, 87.7689143744, 114.895847746)
GENDER_LIST = ["Male", "Female"]   # output order in the prototxt

_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "models")
_MODELS_DIR = os.path.abspath(_MODELS_DIR)


class DnnGenderEstimator:
    def __init__(self):
        self.face_net = None
        self.gender_net = None
        self.ok = False
        self._load()

    def _load(self):
        face_pb     = os.path.join(_MODELS_DIR, "opencv_face_detector_uint8.pb")
        face_pbtxt  = os.path.join(_MODELS_DIR, "opencv_face_detector.pbtxt")
        gender_pt   = os.path.join(_MODELS_DIR, "gender_deploy.prototxt")
        gender_cm   = os.path.join(_MODELS_DIR, "gender_net.caffemodel")

        for p in (face_pb, face_pbtxt, gender_pt, gender_cm):
            if not os.path.exists(p):
                print(f"[dnn_gender] missing model file: {p}")
                return

        try:
            self.face_net   = cv2.dnn.readNet(face_pb, face_pbtxt)
            self.gender_net = cv2.dnn.readNet(gender_cm, gender_pt)
            self.ok = True
            print("[dnn_gender] models loaded OK")
        except Exception as e:
            print(f"[dnn_gender] failed to load models: {e}")
            self.ok = False

    # -----------------------------------------------------------
    def detect_faces(self, bgr_frame, conf_threshold=0.7):
        """Return list of (x1, y1, x2, y2, conf) face boxes."""
        if not self.ok:
            return []
        h, w = bgr_frame.shape[:2]
        blob = cv2.dnn.blobFromImage(bgr_frame, 1.0, (300, 300),
                                     [104, 117, 123], swapRB=False, crop=False)
        self.face_net.setInput(blob)
        detections = self.face_net.forward()
        out = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < conf_threshold:
                continue
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 > x1 and y2 > y1:
                out.append((x1, y1, x2, y2, conf))
        return out

    # -----------------------------------------------------------
    def classify(self, face_bgr, padding_done=True):
        """
        Run gender_net on a cropped face image.
        Returns (label, prob_male, prob_female).
        """
        if not self.ok:
            return ("Unsure", 0.5, 0.5)
        blob = cv2.dnn.blobFromImage(face_bgr, 1.0, (227, 227),
                                     GENDER_MEAN, swapRB=False, crop=False)
        self.gender_net.setInput(blob)
        preds = self.gender_net.forward().flatten()
        # Softmax just in case raw logits are returned
        preds = np.exp(preds - preds.max())
        preds = preds / preds.sum()
        p_male, p_female = float(preds[0]), float(preds[1])
        label = "Male" if p_male >= p_female else "Female"
        return (label, p_male, p_female)

    # -----------------------------------------------------------
    def classify_with_padding(self, frame, bbox, pad_frac=0.25):
        """Crop with padding, then classify."""
        x1, y1, x2, y2 = bbox[:4]
        h, w = frame.shape[:2]
        pad_x = int((x2 - x1) * pad_frac)
        pad_y = int((y2 - y1) * pad_frac)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w - 1, x2 + pad_x)
        cy2 = min(h - 1, y2 + pad_y)
        face = frame[cy1:cy2, cx1:cx2]
        if face.size == 0:
            return ("Unsure", 0.5, 0.5)
        return self.classify(face)
