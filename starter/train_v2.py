"""Skeleton: prosodic features + classifier. Runs as-is, scores poorly ON
PURPOSE. Your hour goes into extract_features() and what you learn from
your errors.

    python train.py --data_dir eot_data/english --out predictions.csv

Ideas worth testing (this is the assignment, not a checklist):
  - F0 slope over the last voiced region (statements fall, continuations
    often stay level or rise)
  - final-syllable lengthening: last voiced stretch duration vs the
    speaker's average
  - energy decay rate into the pause
  - speaking-rate context, position of the pause within the turn so far
  - anything you discover by LISTENING to your misclassified pauses
"""
import argparse
import csv
import os
import joblib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score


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
    args = ap.parse_args()

    data_dirs = args.data_dir.split(",")
    rows = []
    for d in data_dirs:
        for r in csv.DictReader(open(os.path.join(d, "labels.csv"))):
            r["_data_dir"] = d
            rows.append(r)
    cache = {}
    X, y, groups, keys = [], [], [], []
    for r in rows:
        path = os.path.join(r["_data_dir"], r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        X.append(extract_features(x, sr, float(r["pause_start"]), int(r["pause_index"])))
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        keys.append((r["turn_id"], r["pause_index"]))
    X, y = np.array(X), np.array(y)
    groups = np.array(groups)
    
    # Initialize classifier
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5))

    # Trustworthy 5-fold CV
    gkf = GroupKFold(n_splits=5)
    cv_scores = cross_val_score(clf, X, y, cv=gkf.split(X, y, groups), groups=groups, scoring="roc_auc")
    print(f"5-fold CV AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    # refit on everything, write predictions for the scorer
    clf.fit(X, y)

    joblib.dump(clf, "model.joblib")
    print("saved model -> model.joblib")

    p = clf.predict_proba(X)[:, 1]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out}")
    print("NOTE for your final predict.py: it must load a SAVED model and "
          "predict on unseen data, not refit like this sanity script.")


if __name__ == "__main__":
    main()
