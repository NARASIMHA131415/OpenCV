"""
landmark_features.py
--------------------
MediaPipe Face Mesh based feature extractor.  468 landmarks let us
measure REAL facial geometry (jaw width, chin angle, lip thickness,
brow thickness, forehead height, cheekbone prominence) instead of
guessing from a square Haar box.

Still NO training of our own — MediaPipe ships pre-trained weights.

Returns a feature dict compatible (extended) with fuzzy_engine_v3.
"""

import cv2
import numpy as np

try:
    import mediapipe as mp
    _MP_AVAILABLE = True
except Exception:
    _MP_AVAILABLE = False


# ---- Key MediaPipe landmark indices (0..467) ----
# Reference: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
L_TEMPLE   = 234           # left side of face
R_TEMPLE   = 454           # right side of face
JAW_L      = 172           # left jaw angle
JAW_R      = 397           # right jaw angle
CHIN       = 152
FOREHEAD   = 10            # top of forehead
NOSE_TIP   = 1
NOSE_BRIDGE= 168
L_EYE_OUT  = 33
R_EYE_OUT  = 263
L_EYE_IN   = 133
R_EYE_IN   = 362
L_EYE_TOP  = 159
L_EYE_BOT  = 145
LIP_TOP    = 13            # inner top lip
LIP_BOT    = 14            # inner bottom lip
LIP_OUT_TOP= 0             # outer top of upper lip
LIP_OUT_BOT= 17            # outer bottom of lower lip
LIP_L      = 61
LIP_R      = 291
L_BROW_TOP = 105
L_BROW_BOT = 52
R_BROW_TOP = 334
R_BROW_BOT = 282
L_CHEEK    = 234           # cheekbone area approximations
R_CHEEK    = 454


class LandmarkExtractor:
    def __init__(self):
        if not _MP_AVAILABLE:
            self.mesh = None
            return
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def available(self):
        return self.mesh is not None

    def _pt(self, lms, idx, w, h):
        p = lms[idx]
        return np.array([p.x * w, p.y * h], dtype=np.float32)

    def extract(self, bgr_frame, gray_frame):
        """
        Run face mesh on the full frame.  Returns
        (features_dict, debug_dict, bbox_xywh) or (None, None, None) if
        no face detected.
        """
        if self.mesh is None:
            return None, None, None

        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        res = self.mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None, None, None

        lms = res.multi_face_landmarks[0].landmark

        # ----- Key points -----
        L_temp  = self._pt(lms, L_TEMPLE, w, h)
        R_temp  = self._pt(lms, R_TEMPLE, w, h)
        jaw_l   = self._pt(lms, JAW_L, w, h)
        jaw_r   = self._pt(lms, JAW_R, w, h)
        chin    = self._pt(lms, CHIN, w, h)
        forehead= self._pt(lms, FOREHEAD, w, h)
        nose_t  = self._pt(lms, NOSE_TIP, w, h)
        nose_b  = self._pt(lms, NOSE_BRIDGE, w, h)
        l_eye_o = self._pt(lms, L_EYE_OUT, w, h)
        r_eye_o = self._pt(lms, R_EYE_OUT, w, h)
        l_eye_i = self._pt(lms, L_EYE_IN, w, h)
        r_eye_i = self._pt(lms, R_EYE_IN, w, h)
        lip_t   = self._pt(lms, LIP_OUT_TOP, w, h)
        lip_b   = self._pt(lms, LIP_OUT_BOT, w, h)
        lip_l   = self._pt(lms, LIP_L, w, h)
        lip_r   = self._pt(lms, LIP_R, w, h)
        l_brow_t= self._pt(lms, L_BROW_TOP, w, h)
        l_brow_b= self._pt(lms, L_BROW_BOT, w, h)
        r_brow_t= self._pt(lms, R_BROW_TOP, w, h)
        r_brow_b= self._pt(lms, R_BROW_BOT, w, h)

        # ----- Reference scale: distance between outer eye corners -----
        eye_dist = float(np.linalg.norm(l_eye_o - r_eye_o))
        if eye_dist < 5:
            return None, None, None
        face_w   = float(np.linalg.norm(R_temp - L_temp))
        face_h   = float(np.linalg.norm(forehead - chin))

        # ----- 1. Jaw width (jaw angle to jaw angle) / face width -----
        jaw_w = float(np.linalg.norm(jaw_r - jaw_l))
        jaw_ratio = jaw_w / max(face_w, 1)

        # ----- 2. Face length / width -----
        face_ratio = face_h / max(face_w, 1)

        # ----- 3. Eye spacing (inner corners) / face width -----
        inner_eye_dist = float(np.linalg.norm(l_eye_i - r_eye_i))
        eye_spacing = inner_eye_dist / max(face_w, 1)

        # ----- 4. Chin sharpness (angle at the chin) -----
        # Sharper / more angular chin => more "male"
        v1 = jaw_l - chin
        v2 = jaw_r - chin
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        chin_angle_deg = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
        # Typical female chin ~140-160 deg (rounder), male ~110-135 (sharper).
        # Map to 0..1 where 1 = very sharp / male.
        chin_sharpness = float(np.clip((155 - chin_angle_deg) / 50.0, 0.0, 1.0))

        # ----- 5. Lip thickness / face width -----
        lip_thick = float(np.linalg.norm(lip_t - lip_b))
        lip_width = float(np.linalg.norm(lip_r - lip_l))
        # Female lips tend to be relatively thicker w.r.t. width.
        lip_fullness = lip_thick / max(lip_width, 1)
        # Normalise: ~0.20 (thin) .. ~0.45 (full) → 0..1
        lip_fullness_n = float(np.clip((lip_fullness - 0.18) / 0.25, 0.0, 1.0))

        # ----- 6. Eyebrow thickness -----
        l_brow_thick = float(np.linalg.norm(l_brow_t - l_brow_b))
        r_brow_thick = float(np.linalg.norm(r_brow_t - r_brow_b))
        brow_thick = (l_brow_thick + r_brow_thick) / 2.0
        # Normalise by eye distance (scale-invariant)
        brow_thick_n = brow_thick / max(eye_dist, 1)
        # Empirically ~0.04 (thin/female) .. ~0.10 (thick/male)
        brow_thickness = float(np.clip((brow_thick_n - 0.04) / 0.07, 0.0, 1.0))

        # ----- 7. Forehead height (forehead top -> brow) / face height -----
        brow_mid = (l_brow_t + r_brow_t) / 2.0
        forehead_h = float(np.linalg.norm(forehead - brow_mid))
        forehead_ratio = forehead_h / max(face_h, 1)
        # Females often have slightly taller foreheads relative to face.
        # But this is weak — used as secondary signal only.

        # ----- 8. Skin smoothness on the FOREHEAD region -----
        fx1 = int(min(forehead[0], brow_mid[0]) - eye_dist * 0.6)
        fx2 = int(max(forehead[0], brow_mid[0]) + eye_dist * 0.6)
        fy1 = int(forehead[1])
        fy2 = int(brow_mid[1])
        fx1, fx2 = max(0, fx1), min(w, fx2)
        fy1, fy2 = max(0, fy1), min(h, fy2)
        forehead_patch = gray_frame[fy1:fy2, fx1:fx2]
        if forehead_patch.size > 100:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            forehead_eq = clahe.apply(forehead_patch)
            lap_var = float(cv2.Laplacian(forehead_eq, cv2.CV_64F).var())
            if lap_var < 25:
                smoothness = 0.50          # discard (over/underexposed)
            else:
                smoothness = float(np.clip(1.0 - (lap_var - 60) / 200.0, 0.0, 1.0))
        else:
            smoothness = 0.5
            lap_var = 0.0

        # ----- 9. Facial hair: lower-face edge density + darkness gap -----
        # Lower-face region: from below the nose tip to the chin,
        # across the jaw-to-jaw width.
        lx1 = int(min(jaw_l[0], jaw_r[0]))
        lx2 = int(max(jaw_l[0], jaw_r[0]))
        ly1 = int(nose_t[1] + (chin[1] - nose_t[1]) * 0.35)
        ly2 = int(chin[1] + eye_dist * 0.15)
        lx1, lx2 = max(0, lx1), min(w, lx2)
        ly1, ly2 = max(0, ly1), min(h, ly2)
        lower_patch = gray_frame[ly1:ly2, lx1:lx2]
        forehead_mean = float(np.mean(forehead_patch)) if forehead_patch.size else 128.0
        if lower_patch.size > 100:
            lower_mean = float(np.mean(lower_patch))
            # (a) Darkness gap
            brightness_gap = max(0.0, forehead_mean - lower_mean) / 50.0
            # (b) Edge density — but de-noise first so webcam grain
            #     doesn't read as beard
            denoised = cv2.bilateralFilter(lower_patch, 5, 50, 50)
            edges = cv2.Canny(denoised, 60, 150)
            # Skip edges that lie along the lip line (always edgy)
            lip_y_mid = int(((lip_t[1] + lip_b[1]) / 2) - ly1)
            if 0 <= lip_y_mid < edges.shape[0]:
                band = slice(max(0, lip_y_mid - 4), min(edges.shape[0], lip_y_mid + 4))
                edges[band, :] = 0
            edge_density = float(np.count_nonzero(edges)) / edges.size
            edge_score = float(np.clip(edge_density / 0.13, 0.0, 1.0))
            # (c) Local-contrast based dark pixels
            skin_ref = forehead_mean
            dark_thresh = skin_ref - 20
            dark_ratio = float(np.count_nonzero(lower_patch < dark_thresh)) / lower_patch.size

            facial_hair = float(np.clip(0.40 * brightness_gap +
                                        0.35 * dark_ratio +
                                        0.55 * edge_score, 0.0, 1.0))
        else:
            facial_hair = 0.0
            brightness_gap = dark_ratio = edge_score = 0.0
            lower_mean = 128.0

        # If clearly bearded, cheek-smoothness reading is meaningless
        if facial_hair > 0.20:
            smoothness = min(smoothness, 0.45)

        # ----- 10. Hair area above the face (long hair => slight female bias) -----
        hx1 = int(L_temp[0] - face_w * 0.2)
        hx2 = int(R_temp[0] + face_w * 0.2)
        hy1 = max(0, int(forehead[1] - face_h * 0.6))
        hy2 = int(forehead[1])
        hx1, hx2 = max(0, hx1), min(w, hx2)
        if hy2 > hy1 and hx2 > hx1:
            hair_region = gray_frame[hy1:hy2, hx1:hx2]
            # Hair = pixels significantly darker than the forehead mean
            hair_dark = float(np.count_nonzero(hair_region < forehead_mean - 25))
            hair_area = float(np.clip(hair_dark / max(hair_region.size, 1) * 2.0,
                                      0.0, 1.0))
        else:
            hair_area = 0.5

        # Bounding box for drawing
        x1 = int(min(L_temp[0], forehead[0]))
        y1 = int(forehead[1])
        x2 = int(max(R_temp[0], forehead[0]))
        y2 = int(chin[1])
        bbox = (max(0, x1), max(0, y1),
                max(1, x2 - x1), max(1, y2 - y1))

        features = {
            "jaw_ratio":      round(float(np.clip(jaw_ratio, 0, 1)), 3),
            "face_ratio":     round(float(np.clip(face_ratio, 0.8, 2.0)), 3),
            "eye_spacing":    round(float(np.clip(eye_spacing, 0, 1)), 3),
            "smoothness":     round(smoothness, 3),
            "facial_hair":    round(facial_hair, 3),
            "chin_sharpness": round(chin_sharpness, 3),
            "lip_fullness":   round(lip_fullness_n, 3),
            "brow_thickness": round(brow_thickness, 3),
            "forehead_ratio": round(float(np.clip(forehead_ratio, 0, 1)), 3),
            "hair_area":      round(hair_area, 3),
        }
        debug = {
            "chin_angle":     round(chin_angle_deg, 1),
            "lap_var":        round(lap_var, 1),
            "forehead_mean":  round(forehead_mean, 1),
            "lower_mean":     round(lower_mean, 1),
            "brightness_gap": round(brightness_gap, 3),
            "edge_score":     round(edge_score, 3),
            "dark_ratio":     round(dark_ratio, 3),
            "lip_fullness":   round(lip_fullness, 3),
            "brow_thick_n":   round(brow_thick_n, 3),
        }
        return features, debug, bbox
