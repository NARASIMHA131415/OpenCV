"""
fuzzy_engine.py  (v4 — 10-feature Mamdani + weighted ensemble)
--------------------------------------------------------------
Maps 10 facial features to a gender score WITHOUT any training data.

Features (all in [0..1] except face_ratio in [0.8..2.0]):
    jaw_ratio       wider  -> male
    face_ratio      longer -> male
    eye_spacing     wider  -> male
    smoothness      higher -> female
    facial_hair     higher -> male  (strongest single cue)
    chin_sharpness  higher -> male
    lip_fullness    higher -> female
    brow_thickness  higher -> male
    forehead_ratio  higher -> female (weak)
    hair_area       higher -> female (weak, ambiguous)

The pipeline:
   1. Run Mamdani fuzzy inference on the 5 "core" features.
   2. Compute a smooth weighted ensemble using ALL 10 features.
   3. Combine the two (60% ensemble + 40% fuzzy) for stability.
   4. Apply hard overrides for very strong single cues (clear beard).
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# ---------- Antecedents ----------
jaw_ratio   = ctrl.Antecedent(np.arange(0.0, 1.01, 0.01), 'jaw_ratio')
face_ratio  = ctrl.Antecedent(np.arange(0.8, 2.01, 0.01), 'face_ratio')
eye_spacing = ctrl.Antecedent(np.arange(0.0, 1.01, 0.01), 'eye_spacing')
smoothness  = ctrl.Antecedent(np.arange(0.0, 1.01, 0.01), 'smoothness')
facial_hair = ctrl.Antecedent(np.arange(0.0, 1.01, 0.01), 'facial_hair')

gender = ctrl.Consequent(np.arange(0, 101, 1), 'gender')

# ---------- Membership functions ----------
jaw_ratio['narrow'] = fuzz.trimf(jaw_ratio.universe, [0.0, 0.55, 0.75])
jaw_ratio['wide']   = fuzz.trimf(jaw_ratio.universe, [0.65, 0.85, 1.0])

face_ratio['short'] = fuzz.trimf(face_ratio.universe, [0.8, 1.1, 1.35])
face_ratio['long']  = fuzz.trimf(face_ratio.universe, [1.20, 1.55, 2.0])

eye_spacing['close'] = fuzz.trimf(eye_spacing.universe, [0.0, 0.32, 0.45])
eye_spacing['wide']  = fuzz.trimf(eye_spacing.universe, [0.40, 0.55, 1.0])

smoothness['rough']  = fuzz.trimf(smoothness.universe, [0.0, 0.25, 0.55])
smoothness['smooth'] = fuzz.trimf(smoothness.universe, [0.55, 0.80, 1.0])

facial_hair['low']       = fuzz.trimf(facial_hair.universe, [0.0,  0.08, 0.22])
facial_hair['medium']    = fuzz.trimf(facial_hair.universe, [0.18, 0.35, 0.55])
facial_hair['high']      = fuzz.trimf(facial_hair.universe, [0.45, 0.65, 0.85])
facial_hair['very_high'] = fuzz.trimf(facial_hair.universe, [0.70, 0.90, 1.0])

gender['female'] = fuzz.trimf(gender.universe, [0,   18, 42])
gender['unsure'] = fuzz.trimf(gender.universe, [38,  50, 62])
gender['male']   = fuzz.trimf(gender.universe, [58,  82, 100])

# ---------- Rules ----------
rules = [
    ctrl.Rule(facial_hair['very_high'],                       gender['male']),
    ctrl.Rule(facial_hair['high']   & smoothness['rough'],    gender['male']),
    ctrl.Rule(facial_hair['high']   & jaw_ratio['wide'],      gender['male']),
    ctrl.Rule(facial_hair['high'],                            gender['male']),
    ctrl.Rule(jaw_ratio['wide']     & face_ratio['long']
              & smoothness['rough'],                          gender['male']),
    ctrl.Rule(jaw_ratio['wide']     & smoothness['rough']
              & facial_hair['medium'],                        gender['male']),
    ctrl.Rule(face_ratio['long']    & smoothness['rough']
              & facial_hair['medium'],                        gender['male']),

    ctrl.Rule(facial_hair['low']    & smoothness['smooth']
              & jaw_ratio['narrow'],                          gender['female']),
    ctrl.Rule(facial_hair['low']    & smoothness['smooth']
              & face_ratio['short'],                          gender['female']),
    ctrl.Rule(facial_hair['low']    & jaw_ratio['narrow']
              & face_ratio['short'],                          gender['female']),
    ctrl.Rule(facial_hair['low']    & smoothness['smooth']
              & eye_spacing['close'],                         gender['female']),

    ctrl.Rule(facial_hair['medium'] & smoothness['smooth'],   gender['unsure']),
    ctrl.Rule(jaw_ratio['wide']     & smoothness['smooth']
              & facial_hair['low'],                           gender['unsure']),
    ctrl.Rule(jaw_ratio['narrow']   & smoothness['rough']
              & facial_hair['low'],                           gender['unsure']),
]

_system     = ctrl.ControlSystem(rules)
_simulation = ctrl.ControlSystemSimulation(_system)


# -------------------------------------------------------------------
def _weighted_ensemble(f):
    """
    Smooth weighted vote over all 10 features.
    Each contribution is roughly in [-1..+1]:
        positive  => male-leaning
        negative  => female-leaning
    """
    votes = {
        # core 5
        "facial_hair":    (f["facial_hair"]    - 0.20) * 4.0,   # strongest
        "jaw_ratio":      (f["jaw_ratio"]      - 0.68) * 4.0,
        "face_ratio":     (f["face_ratio"]     - 1.25) * 3.0,
        "smoothness":     (0.60 - f["smoothness"])     * 2.5,
        "eye_spacing":    (f["eye_spacing"]    - 0.42) * 3.0,
        # new from landmarks
        "chin_sharpness": (f.get("chin_sharpness", 0.5) - 0.40) * 3.0,
        "lip_fullness":   (0.45 - f.get("lip_fullness", 0.5))   * 3.0,
        "brow_thickness": (f.get("brow_thickness", 0.5) - 0.40) * 3.0,
        "forehead_ratio": (0.20 - f.get("forehead_ratio", 0.18)) * 2.0,
        "hair_area":      (0.55 - f.get("hair_area", 0.5))      * 1.5,
    }
    weights = {
        "facial_hair":    3.5,
        "jaw_ratio":      1.5,
        "face_ratio":     1.0,
        "smoothness":     0.6,
        "eye_spacing":    0.6,
        "chin_sharpness": 2.2,
        "lip_fullness":   2.0,
        "brow_thickness": 2.2,
        "forehead_ratio": 0.5,
        "hair_area":      1.0,
    }
    total_signal = sum(weights[k] * v for k, v in votes.items())
    # Empirically total_signal ranges roughly -12..+12
    score = 50.0 + total_signal * 3.0
    return float(np.clip(score, 0.0, 100.0)), votes


# -------------------------------------------------------------------
def infer_gender(jaw_ratio, face_ratio, eye_spacing, smoothness,
                 facial_hair, chin_sharpness=0.5, lip_fullness=0.5,
                 brow_thickness=0.5, forehead_ratio=0.18, hair_area=0.5):
    """Return (label, score 0-100, confidence 0-1).

    Extra landmark-based features default to neutral values so the
    function still works when called from the Haar-only pipeline.
    """
    # ---- Clamp ----
    jaw_ratio       = float(np.clip(jaw_ratio,       0.0, 1.0))
    face_ratio      = float(np.clip(face_ratio,      0.8, 2.0))
    eye_spacing     = float(np.clip(eye_spacing,     0.0, 1.0))
    smoothness      = float(np.clip(smoothness,      0.0, 1.0))
    facial_hair     = float(np.clip(facial_hair,     0.0, 1.0))
    chin_sharpness  = float(np.clip(chin_sharpness,  0.0, 1.0))
    lip_fullness    = float(np.clip(lip_fullness,    0.0, 1.0))
    brow_thickness  = float(np.clip(brow_thickness,  0.0, 1.0))
    forehead_ratio  = float(np.clip(forehead_ratio,  0.0, 1.0))
    hair_area       = float(np.clip(hair_area,       0.0, 1.0))

    # ---- 1. Mamdani fuzzy on the 5 core features ----
    _simulation.input['jaw_ratio']   = jaw_ratio
    _simulation.input['face_ratio']  = face_ratio
    _simulation.input['eye_spacing'] = eye_spacing
    _simulation.input['smoothness']  = smoothness
    _simulation.input['facial_hair'] = facial_hair
    try:
        _simulation.compute()
        fuzzy_score = float(_simulation.output['gender'])
    except Exception:
        fuzzy_score = 50.0

    # ---- 2. Weighted ensemble over ALL 10 features ----
    feats_dict = dict(
        jaw_ratio=jaw_ratio, face_ratio=face_ratio,
        eye_spacing=eye_spacing, smoothness=smoothness,
        facial_hair=facial_hair, chin_sharpness=chin_sharpness,
        lip_fullness=lip_fullness, brow_thickness=brow_thickness,
        forehead_ratio=forehead_ratio, hair_area=hair_area,
    )
    ensemble_score, votes = _weighted_ensemble(feats_dict)

    # ---- 3. Combine (ensemble carries more weight because it sees
    #         all 10 features and is smoother) ----
    score = 0.6 * ensemble_score + 0.4 * fuzzy_score

    # ---- 4. Hard overrides for unmistakable single cues ----
    if facial_hair >= 0.55:
        # Clear beard — but only override if other evidence agrees.
        # Webcam noise can fake facial_hair; require at least one other
        # male-leaning feature before forcing Male.
        male_corroboration = (
            (brow_thickness > 0.5) or
            (chin_sharpness > 0.5) or
            (jaw_ratio > 0.72) or
            (lip_fullness < 0.45)
        )
        if male_corroboration:
            score = max(score, 78.0)
        else:
            score = max(score, 60.0)        # less aggressive override

    # Very high lip fullness + very low facial hair + thin brows
    # => almost certainly female (corroborates against noisy beard reading)
    if lip_fullness > 0.65 and brow_thickness < 0.35 and facial_hair < 0.40:
        score = min(score, 25.0)

    score = float(np.clip(score, 0.0, 100.0))
    confidence = min(1.0, abs(score - 50.0) / 30.0)

    if score >= 53:
        label = "Male"
    elif score <= 47:
        label = "Female"
    else:
        label = "Unsure"

    return (label, score, confidence)


# -------------------------------------------------------------------
if __name__ == "__main__":
    cases = [
        ("Bearded male",
         dict(jaw_ratio=0.85, face_ratio=1.5,  eye_spacing=0.5,
              smoothness=0.30, facial_hair=0.7,
              chin_sharpness=0.75, lip_fullness=0.30,
              brow_thickness=0.70, forehead_ratio=0.15, hair_area=0.30)),
        ("Clean-shaven male",
         dict(jaw_ratio=0.78, face_ratio=1.40, eye_spacing=0.5,
              smoothness=0.50, facial_hair=0.15,
              chin_sharpness=0.65, lip_fullness=0.32,
              brow_thickness=0.65, forehead_ratio=0.16, hair_area=0.35)),
        ("Typical female",
         dict(jaw_ratio=0.55, face_ratio=1.15, eye_spacing=0.36,
              smoothness=0.80, facial_hair=0.08,
              chin_sharpness=0.25, lip_fullness=0.70,
              brow_thickness=0.30, forehead_ratio=0.22, hair_area=0.70)),
        ("Female in dim/noisy light (your case)",
         dict(jaw_ratio=0.6, face_ratio=1.2, eye_spacing=0.4,
              smoothness=0.55, facial_hair=0.45,   # webcam grain noise
              chin_sharpness=0.30, lip_fullness=0.68,
              brow_thickness=0.30, forehead_ratio=0.21, hair_area=0.65)),
        ("Borderline case",
         dict(jaw_ratio=0.68, face_ratio=1.25, eye_spacing=0.42,
              smoothness=0.60, facial_hair=0.20,
              chin_sharpness=0.50, lip_fullness=0.50,
              brow_thickness=0.50, forehead_ratio=0.18, hair_area=0.50)),
    ]
    for name, f in cases:
        print(f"{name:42s} -> {infer_gender(**f)}")
