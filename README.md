# End-of-Turn Detection — Plivo ML Assignment

Predicting whether a pause in a human-to-voice-agent conversation is the
**end of the user's turn** or just a **mid-thought pause**, using only audio
available *before* the pause (strict causality — no future information).

## Problem

A voice agent must decide, at every silence pause, whether to respond now or
keep waiting. Answer too early → the agent talks over the user. Answer too
late → dead air. This project builds a model that outputs `p_eot` (the
probability a given pause is a true end-of-turn) from real phone-call audio
in English and Hindi.

## Result

| Language | Baseline (silence-only) | Final model | Improvement |
|---|---|---|---|
| English | 1600 ms @ 5% interrupted | **1360 ms** @ 5% interrupted | ~15% faster |
| Hindi | 850 ms @ 5% interrupted | 850 ms @ 5% interrupted | AUC improved (0.516→0.703), scorer operating point unchanged — see [`NOTES.md`](./NOTES.md) |

*Lower mean response delay is better, at a fixed ≤5% false-cutoff (interrupted turn) budget.*

## Approach

The starter kit provides only **static snapshot features** (average energy,
average pitch, segment duration). This project replaces them with
**trend-based prosodic features** computed over the ~1.5s of audio strictly
before each pause:

- **Energy**: level near the pause, linear slope across the window, and a
  short-window final decay (loudness dropping off vs. holding steady)
- **Pitch (F0)**: level near the pause and linear slope over the voiced
  region (falling pitch → sounds finished; flat/rising → sounds like more
  is coming)
- **Voicing ratio** and **final-voiced-run length** (a proxy for
  final-syllable lengthening, a known cue for turn completion)
- **Segment duration** and **pause index** (position within the turn)

These features feed a regularized `LogisticRegression` (scaled features,
`class_weight="balanced"`), trained on **pooled English + Hindi** data since
the hidden test set is mostly Hindi. Model selection was validated with
**5-fold `GroupKFold` cross-validation** (grouped by `turn_id`, so no turn
leaks across folds) rather than trusting the dev script's misleading
refit-on-everything score — a `HistGradientBoostingClassifier` was also
tried and rejected after CV revealed it was badly overfitting the small
(~250–500 pause) dataset despite a perfect training score.

## Repository structure

```
.
├── README.md                  # this file
├── SUMMARY.html                # detailed write-up: results, graphs, human vs. AI-agent contribution
├── RUNLOG.md                   # every scoring run, what changed, and why
├── NOTES.md                    # signal used, known failure modes, next steps
├── predict.py                  # final inference script (loads model.joblib, no refitting)
├── model.joblib                 # trained model (LogisticRegression + StandardScaler pipeline)
├── predictions_english.csv      # final predictions, English test set
├── predictions_hindi.csv        # final predictions, Hindi test set
├── eot_data/
│   ├── english/{audio/, labels.csv}
│   └── hindi/{audio/, labels.csv}
└── starter/
    ├── baseline.py              # silence-only reference baseline
    ├── features.py               # provided audio utilities (framing, energy, F0)
    ├── train.py / train_v2.py    # dev/experimentation scripts (train_v2.py = final feature set)
    ├── score.py                  # official scorer (simulates a live agent)
    └── README.md                 # original starter-kit notes
```

## Usage

```bash
# from the starter/ directory
python predict.py --data_dir ../eot_data/english --out predictions_english.csv
python score.py --data_dir ../eot_data/english --pred predictions_english.csv

python predict.py --data_dir ../eot_data/hindi --out predictions_hindi.csv
python score.py --data_dir ../eot_data/hindi --pred predictions_hindi.csv
```

`predict.py` loads the saved model from `model.joblib` and computes features
only from audio strictly before each pause — it does not refit on the data
it's scoring, matching the causality and generalization requirements of the
assignment.

## Constraints respected

- CPU-only, no GPU/cloud training
- Only `numpy`, `scipy`, `scikit-learn`, `pandas`, `librosa` used (no
  pretrained models or external datasets)
- Causality: features for a pause use only audio from `0` to `pause_start`;
  `pause_end` (future information) is never used

## Further detail

See [`SUMMARY.html`](./SUMMARY.html) for the full write-up including result
graphs and an explicit breakdown of human vs. coding-agent contribution, and
[`NOTES.md`](./NOTES.md) for known limitations and next steps.

## Author
**Vishal Kumar Singh**
