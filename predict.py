"""Final prediction script.

Loads a SAVED model (model.joblib) and predicts p_eot on a data folder
with the same structure/labels schema as eot_data/<lang>/.

Usage:
    python predict.py --data_dir eot_data/english --out predictions.csv
"""
import argparse
import csv
import os

import joblib
import numpy as np

from features import load_wav, speech_before, frame_energy_db, f0_contour


def extract_features(x, sr, pause_start, pause_index=0):
    """Features from audio STRICTLY BEFORE pause_start."""
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    if len(seg) < sr // 10:
        return np.zeros(9, dtype=np.float32)

    e = frame_energy_db(seg, sr)
    f0 = f0_contour(seg, sr)

    n = len(e)
    t = np.arange(n, dtype=np.float32)

    energy_last = e[-5:].mean() if n >= 5 else e.mean()
    energy_slope = np.polyfit(t, e, 1)[0] if n >= 2 else 0.0
    energy_decay = (e[-3:].mean() - e[-10:-7].mean()) if n >= 10 else 0.0

    voiced_mask = f0 > 0
    voiced = f0[voiced_mask]
    voicing_ratio = voiced_mask.mean() if n > 0 else 0.0
    f0_last = voiced[-3:].mean() if len(voiced) >= 3 else 0.0

    if len(voiced) >= 4:
        vt = np.arange(len(voiced), dtype=np.float32)
        f0_slope = np.polyfit(vt, voiced, 1)[0]
    else:
        f0_slope = 0.0

    final_run = 0
    for v in voiced_mask[::-1]:
        if v:
            final_run += 1
        else:
            break
    final_voiced_frac = final_run / n if n > 0 else 0.0

    seg_dur = len(seg) / sr

    return np.array([
        energy_last,
        energy_slope,
        energy_decay,
        f0_last,
        f0_slope,
        voicing_ratio,
        final_voiced_frac,
        seg_dur,
        float(pause_index),
    ], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--model", default="model.joblib")
    args = ap.parse_args()

    clf = joblib.load(args.model)

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    cache = {}
    X, keys = [], []
    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        X.append(extract_features(x, sr, float(r["pause_start"]), int(r["pause_index"])))
        keys.append((r["turn_id"], r["pause_index"]))
    X = np.array(X)

    p = clf.predict_proba(X)[:, 1]

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out}")


if __name__ == "__main__":
    main()