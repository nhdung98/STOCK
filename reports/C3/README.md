# Task C.3: Data Processing 2 - Customizable Forecasting Window

This directory contains reports and evaluation outcomes for Task C.3.

## Summary of Task C.3
Task C.3 addresses the limitation of single-step forecasting (predicting only 1 day ahead) and static sequence lengths. The objective is to:
- Make the lookback window (`N_STEPS` or sequence length) and the lookahead target (`LOOKUP_STEP`) fully customizable.
- Configure and evaluate multi-step prediction scenarios (e.g., predicting the Close price 5, 10, or 15 days into the future).
- Explore the tradeoff between longer lookback windows (more context but higher dimensionality) and prediction accuracy over various lookup steps.
