# Notes

The model uses trend-based prosodic features extracted from the last 1.5s of
speech before each pause: energy slope and decay (is loudness falling into
the pause), F0 slope and level (falling pitch signals a completed statement),
voicing ratio and final-voiced-run length (a proxy for final-syllable
lengthening), segment duration, and the pause's position in the turn. These
replace the starter's static snapshot features (which only looked at average
energy/pitch, not trajectory) with a regularized logistic regression trained
on pooled English+Hindi data, validated with 5-fold GroupKFold cross-validation
to get an honest estimate instead of trusting a misleading refit-on-everything
score. The model still fails on Hindi specifically: despite a higher AUC than
baseline (0.703 vs 0.516), the scorer's operating-point sweep lands on the
same "fire almost immediately" policy as silence-only, meaning the features
aren't separating hold vs. eot pauses confidently at the low-false-positive
end of the distribution for that language. With one more day, I would listen
to a larger, targeted sample of Hindi false-cutoffs and missed EOTs to find
language-specific cues (Hindi sentence-final particles/intonation likely
differ from English), and would add more training turns via cross-validated
ensembling rather than a single train/test split, since ~250-500 pauses is too
small to trust any single model comparison without noise.