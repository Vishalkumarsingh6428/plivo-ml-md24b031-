## Final Model (predict.py + model.joblib)

Trained on English + Hindi pooled (496 pauses, GroupKFold CV to avoid leaking
turns across folds). Features: energy level/slope/decay, F0 level/slope,
voicing ratio, final-voiced-run fraction, context duration, pause_index.
Classifier: LogisticRegression (StandardScaler + C=0.5, class_weight=balanced).
5-fold CV AUC (pooled): 0.648 (+/- 0.049) — used this as the honest generalization
estimate instead of trusting the refit-on-everything score, which was
misleadingly perfect (AUC=1.0) with a HistGradientBoostingClassifier that
was overfitting on only ~250-500 samples.

| Data | AUC | Mean Delay | Interrupted | Threshold | Delay |
|---|---|---|---|---|---|
| English baseline | 0.506 | 1600ms | 0.0% | 1.0 | 1600ms |
| English final model | 0.636 | 1360ms | 5.0% | 0.65 | 400ms |
| Hindi baseline | 0.516 | 850ms | 5.0% | 0.05 | 850ms |
| Hindi final model | 0.703 | 850ms | 5.0% | 0.05 | 850ms |

**What changed and why:** Replaced 3 weak snapshot features (avg energy, avg
pitch, duration) with 9 trend-based features (energy/pitch slope and decay,
final-voiced-run length as a proxy for final-syllable lengthening, voicing
ratio, pause position). Moved from single train/test split (noisy on ~100
turns) to 5-fold GroupKFold CV for an honest score. Tried
HistGradientBoostingClassifier but it overfit badly (train AUC 1.0, CV AUC
~0.55) on this little data — reverted to regularized LogisticRegression,
which generalized better (CV AUC 0.648). Pooled English+Hindi training data
since the hidden test set is mostly Hindi.

**Known limitation:** Hindi score did not improve over the silence-only
baseline despite higher AUC — the scorer's threshold sweep converges to the
same "always-fire-early" operating point in both cases. This means current
features don't separate hold vs. eot confidently enough at the low
false-positive end specifically for Hindi. See NOTES.md.