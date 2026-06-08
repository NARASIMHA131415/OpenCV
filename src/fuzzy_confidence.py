"""
fuzzy_confidence.py
-------------------
Mamdani fuzzy system that post-processes the pre-trained DNN's raw
gender probabilities into a smoothed, calibrated decision.

Inputs:
    p_male_instant   : raw P(male) from this frame              (0..1)
    p_male_avg       : mean P(male) over the last N frames      (0..1)
    stability        : 1 - std(P(male) over the last N frames)  (0..1)
                       high = predictions agree, low = flickering

Output:
    fuzzy_score      : 0..100 (0=Female, 100=Male) defuzzified centroid

This is where the "fuzzy logic for accuracy" requirement is satisfied:
we use it to fuse instantaneous + temporal evidence and to suppress
low-stability predictions instead of trusting any single frame.
"""

import collections
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# ---------- Antecedents ----------
p_inst = ctrl.Antecedent(np.arange(0.0, 1.01, 0.01), 'p_inst')
p_avg  = ctrl.Antecedent(np.arange(0.0, 1.01, 0.01), 'p_avg')
stab   = ctrl.Antecedent(np.arange(0.0, 1.01, 0.01), 'stab')

score  = ctrl.Consequent(np.arange(0, 101, 1), 'score')

# ---------- Membership functions ----------
for v in (p_inst, p_avg):
    v['female'] = fuzz.trapmf(v.universe, [0.0, 0.0, 0.25, 0.50])
    v['unsure'] = fuzz.trimf (v.universe, [0.35, 0.50, 0.65])
    v['male']   = fuzz.trapmf(v.universe, [0.50, 0.75, 1.0, 1.0])

stab['low']  = fuzz.trapmf(stab.universe, [0.0, 0.0, 0.4, 0.7])
stab['high'] = fuzz.trapmf(stab.universe, [0.5, 0.8, 1.0, 1.0])

score['female'] = fuzz.trimf(score.universe, [0,   18, 42])
score['unsure'] = fuzz.trimf(score.universe, [38,  50, 62])
score['male']   = fuzz.trimf(score.universe, [58,  82, 100])

# ---------- Rules ----------
rules = [
    # Strong & stable agreement => commit
    ctrl.Rule(p_inst['male']   & p_avg['male']   & stab['high'], score['male']),
    ctrl.Rule(p_inst['female'] & p_avg['female'] & stab['high'], score['female']),

    # Agreement but unstable => still vote but less confidently
    ctrl.Rule(p_inst['male']   & p_avg['male']   & stab['low'],  score['male']),
    ctrl.Rule(p_inst['female'] & p_avg['female'] & stab['low'],  score['female']),

    # Disagreement (flicker) => trust the temporal average
    ctrl.Rule(p_inst['female'] & p_avg['male'],                  score['male']),
    ctrl.Rule(p_inst['male']   & p_avg['female'],                score['female']),

    # Either signal "unsure" => unsure
    ctrl.Rule(p_inst['unsure'] | p_avg['unsure'],                score['unsure']),
]

_sys = ctrl.ControlSystem(rules)
_sim = ctrl.ControlSystemSimulation(_sys)


class FuzzyDecisionSmoother:
    def __init__(self, window=15):
        self.history = collections.deque(maxlen=window)

    def add(self, p_male_instant):
        """Add a new raw P(male) reading and return the fuzzy decision.

        Returns (label, score 0-100, confidence 0-1, p_male_avg, stability)
        """
        self.history.append(float(p_male_instant))
        arr = np.array(self.history, dtype=np.float32)
        p_avg_val = float(arr.mean())
        # Stability: 1 - normalised std (capped at 0.5 -> 0 stability)
        stab_val  = float(np.clip(1.0 - arr.std() / 0.5, 0.0, 1.0))

        _sim.input['p_inst'] = float(np.clip(p_male_instant, 0.0, 1.0))
        _sim.input['p_avg']  = float(np.clip(p_avg_val, 0.0, 1.0))
        _sim.input['stab']   = stab_val
        try:
            _sim.compute()
            s = float(_sim.output['score'])
        except Exception:
            s = p_avg_val * 100.0

        confidence = min(1.0, abs(s - 50.0) / 30.0)
        if s >= 55:
            label = "Male"
        elif s <= 45:
            label = "Female"
        else:
            label = "Unsure"
        return label, s, confidence, p_avg_val, stab_val

    def clear(self):
        self.history.clear()


if __name__ == "__main__":
    sm = FuzzyDecisionSmoother(window=10)
    # Simulate 10 stable male readings, then 1 noisy "female" frame
    for p in [0.92, 0.88, 0.95, 0.90, 0.93, 0.91, 0.94, 0.89, 0.92, 0.10]:
        print(sm.add(p))
