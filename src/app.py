"""
app.py  (v5 — Pre-trained DNN + Fuzzy confidence smoother)
----------------------------------------------------------
Tkinter GUI that uses:
  * OpenCV DNN face detector (ResNet SSD, pre-trained)
  * Levi & Hassner gender_net.caffemodel  (pre-trained, no training by us)
  * scikit-fuzzy Mamdani smoother         (combines instantaneous +
                                           temporal evidence + stability)

The fuzzy layer is what makes the output stable & calibrated — it
suppresses flicker, demands agreement between the current frame and
the rolling average, and outputs a smoothed 0..100 score that we
defuzzify into Male / Female / Unsure.
"""

import os
import sys
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dnn_gender       import DnnGenderEstimator
from fuzzy_confidence import FuzzyDecisionSmoother


class GenderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Gender Estimator (Pre-trained DNN + Fuzzy smoothing)")
        self.root.geometry("1020x680")
        self.root.configure(bg="#1e1e2e")

        # --- Models ---
        self.dnn = DnnGenderEstimator()
        if not self.dnn.ok:
            tk.Label(root, text=("⚠ Could not load pre-trained models.\n"
                                 "Run download_models.py once, then restart."),
                     fg="white", bg="red",
                     font=("Helvetica", 12, "bold")).pack(pady=40)
            return
        self.smoothers = {}    # face-id -> FuzzyDecisionSmoother

        # --- UI ---
        self.video_label = tk.Label(root, bg="black")
        self.video_label.place(x=10, y=10, width=640, height=480)

        side = tk.Frame(root, bg="#2a2a3d")
        side.place(x=665, y=10, width=345, height=640)

        tk.Label(side, text="Gender Estimator",
                 fg="white", bg="#2a2a3d",
                 font=("Helvetica", 14, "bold")).pack(pady=(12, 2))
        tk.Label(side, text="DNN (Levi & Hassner)  +  Fuzzy smoother",
                 fg="#bbbbbb", bg="#2a2a3d",
                 font=("Helvetica", 9)).pack(pady=(0, 8))

        self.result_var = tk.StringVar(value="—")
        self.score_var  = tk.StringVar(value="Score: --")
        self.conf_var   = tk.StringVar(value="Confidence: --")
        self.raw_var    = tk.StringVar(value="Raw P(male): --")
        self.avg_var    = tk.StringVar(value="Avg P(male): --")
        self.stab_var   = tk.StringVar(value="Stability:   --")

        tk.Label(side, textvariable=self.result_var,
                 fg="#a6e3a1", bg="#2a2a3d",
                 font=("Helvetica", 32, "bold")).pack(pady=8)
        tk.Label(side, textvariable=self.score_var,
                 fg="white", bg="#2a2a3d",
                 font=("Helvetica", 12)).pack()
        tk.Label(side, textvariable=self.conf_var,
                 fg="white", bg="#2a2a3d",
                 font=("Helvetica", 12)).pack(pady=(0, 12))

        ttk.Separator(side).pack(fill="x", padx=10, pady=4)
        tk.Label(side, text="Fuzzy inputs",
                 fg="#f9e2af", bg="#2a2a3d",
                 font=("Helvetica", 11, "bold")).pack(pady=(4, 4))
        for v in (self.raw_var, self.avg_var, self.stab_var):
            tk.Label(side, textvariable=v, fg="white",
                     bg="#2a2a3d",
                     font=("Consolas", 10)).pack(anchor="w", padx=20)

        ttk.Separator(side).pack(fill="x", padx=10, pady=8)
        tk.Label(side, text="How it works",
                 fg="#f9e2af", bg="#2a2a3d",
                 font=("Helvetica", 11, "bold")).pack(pady=(4, 4))
        info = ("• OpenCV DNN finds faces.\n"
                "• gender_net.caffemodel (pre-trained,\n"
                "  no training by us) outputs P(male).\n"
                "• Fuzzy Mamdani system fuses:\n"
                "    – current P(male)\n"
                "    – rolling 15-frame avg\n"
                "    – stability of those frames\n"
                "  → final smoothed score 0..100.")
        tk.Label(side, text=info, fg="#cccccc", bg="#2a2a3d",
                 font=("Consolas", 9), justify="left").pack(anchor="w",
                                                            padx=20)

        btn_frame = tk.Frame(side, bg="#2a2a3d")
        btn_frame.pack(side="bottom", pady=14)
        self.start_btn = tk.Button(btn_frame, text="Start",
                                   width=10, command=self.start)
        self.stop_btn  = tk.Button(btn_frame, text="Stop",
                                   width=10, command=self.stop,
                                   state="disabled")
        self.start_btn.grid(row=0, column=0, padx=6)
        self.stop_btn.grid(row=0, column=1, padx=6)

        self.status = tk.StringVar(value="Idle.  Press Start.")
        tk.Label(root, textvariable=self.status, anchor="w",
                 fg="white", bg="#1e1e2e").place(x=10, y=620,
                                                 width=1000, height=24)

        self.cap = None
        self.running = False
        self._frame_count = 0
        self._last_result = ("—", 50.0, 0.0)

        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ----------------------------------------------------------
    def start(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.status.set("ERROR: cannot open webcam (index 0).")
            return
        self.running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status.set("Running — point your face at the camera.")
        self.smoothers.clear()
        self.update_frame()

    def stop(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status.set("Stopped.")

    def on_close(self):
        self.stop()
        self.root.destroy()

    # ----------------------------------------------------------
    def _get_smoother(self, face_key="primary"):
        if face_key not in self.smoothers:
            self.smoothers[face_key] = FuzzyDecisionSmoother(window=15)
        return self.smoothers[face_key]

    # ----------------------------------------------------------
    def update_frame(self):
        if not self.running or self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            self.status.set("Frame grab failed.")
            self.root.after(50, self.update_frame)
            return

        frame = cv2.flip(frame, 1)
        self._frame_count += 1

        faces = self.dnn.detect_faces(frame, conf_threshold=0.7)

        # Run gender inference every 2 frames for snappier UI
        run_inference = (self._frame_count % 2 == 0) and len(faces) > 0

        if run_inference:
            # Use the largest face only for the side panel
            faces.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]),
                       reverse=True)
            bbox = faces[0]
            label_raw, p_male, p_female = self.dnn.classify_with_padding(frame, bbox)
            sm = self._get_smoother("primary")
            label, smooth_score, conf, p_avg, stab = sm.add(p_male)

            self._last_result = (label, smooth_score, conf)

            self.result_var.set(label)
            self.score_var.set(f"Score: {smooth_score:5.1f} / 100")
            self.conf_var.set(f"Confidence: {conf*100:4.1f}%   (N={len(sm.history)})")
            self.raw_var.set (f"Raw P(male): {p_male:.3f}  ({label_raw})")
            self.avg_var.set (f"Avg P(male): {p_avg:.3f}")
            self.stab_var.set(f"Stability:   {stab:.3f}")

            print(f"[gender] {label:6s}  smooth={smooth_score:5.1f}  "
                  f"raw_p_male={p_male:.3f}  avg={p_avg:.3f}  stab={stab:.3f}")

        # Draw every face every frame (use last known result for label)
        for (x1, y1, x2, y2, det_conf) in faces:
            label, _, conf = self._last_result
            color = ((0, 200, 0)   if label == "Male"
                     else (255, 80, 200) if label == "Female"
                     else (180, 180, 180))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} ({conf*100:.0f}%)",
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((640, 480))
        photo = ImageTk.PhotoImage(image=img)
        self.video_label.configure(image=photo)
        self.video_label.image = photo

        self.root.after(20, self.update_frame)


def main():
    root = tk.Tk()
    GenderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
