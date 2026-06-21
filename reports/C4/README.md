# Task C.4: Machine Learning 1 - Train/Test Partitioning & Local Scaling

This directory contains reports and evaluation outcomes for Task C.4.

## Summary of Task C.4
Task C.4 addresses two key errors in baseline time-series modeling:
1. **Lookahead Data Leakage**: Investigates and corrects the issues of random train/test splits (`SPLIT_BY_DATE = False`). It enforces sequential, time-based splits to ensure that future data points never inform the training of past sequences.
2. **Out-of-Bound Scaling (Issue #2)**: Redesigns the scaling pipeline. Instead of fitting a global scaler on historical training extremes, it implements rolling or local window-based normalization to prevent test set values from saturating the LSTM network when prices break out to new highs or lows.
