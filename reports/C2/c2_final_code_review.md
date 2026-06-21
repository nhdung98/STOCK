# Task C.2 Final Data Processing Code Review

This document contains a final, detailed read-only code review of the data loading and preprocessing module in [data_processing.py](file:///E:/STOCK/src/data_processing.py) and the corresponding demo results.

---

## 1. Task C.2 Requirements Checklist Compliance

The current implementation of `load_stock_data` satisfies every requirement specified for Task C.2:
* **Requirement 1 (yfinance & Cache Check)**: Satisfied. Caching logic checks for the existence of `cache_dir/{ticker}_{start_date}_{end_date}.csv` and uses `Path` objects from `pathlib` for file queries.
* **Requirement 2 (Save Local CSV)**: Satisfied. Newly downloaded data is saved automatically as a CSV to `cache_dir`.
* **Requirement 3 (Multiple Features)**: Satisfied. Correctly validates, scales, and constructs sequences for any list of columns in `feature_columns`.
* **Requirement 4 (NaN Strategy)**: Satisfied. Implements `'ffill'`, `'bfill'`, `'drop'`, and `'none'` strategies on raw columns.
* **Requirement 5 (Future Column)**: Satisfied. Shifts the target column by `-lookup_step` to produce the `'future'` column.
* **Requirement 6 (Chronological / Random Splits)**: Satisfied. Splits sequences via aligned indices when `split_by_date=True` and via `train_test_split` when `False`.
* **Requirement 7 (Leak-free Scaling)**: Satisfied. Fits `MinMaxScaler` objects exclusively on `train_df`, then transforms `df_clean` and `last_sequence`.
* **Requirement 8 (Sliding-Window Sequences)**: Satisfied. Creates lookback sequences of length `n_steps` for training.
* **Requirement 9 (Output Dictionary)**: Satisfied. Returns all 11 required keys: `df`, `X_train`, `y_train`, `X_test`, `y_test`, `feature_columns`, `target_column`, `scalers`, `train_df`, `test_df`, and `last_sequence`.

---

## 2. Leakage Prevention Analysis

Data leakage occurs when any information from the testing subset is used during the fitting of preprocessing estimators (like standardizers or normalizers). 

In `load_stock_data`, leakage is prevented through a strict separation:
1. **Split First**: The cleaned dataframe is sliced chronologically to form `train_df = df_clean.iloc[:split_idx]`.
2. **Fit Only on Train**: 
   ```python
   scaler.fit(train_df[[col]].values)
   ```
   No testing indices are passed to the `fit` method. The scaler parameters ($x_{min}$ and $x_{max}$) are derived *exclusively* from the training historical block.
3. **Transform All**: The transform method is applied globally to the entire dataset (both train and test segments) using the training-derived parameters:
   ```python
   df_scaled[col] = scaler.transform(df_clean[[col]].values)
   ```
This matches production deployment, where future testing samples must be scaled using the fixed parameters of the trained model's preprocessor.

---

## 3. Chronological Splitting and Sequence Alignment Math

A common error in time-series sequence splitting is lookahead leakage at the boundaries. The sequence division in [data_processing.py](file:///E:/STOCK/src/data_processing.py#L182-L197) is mathematically verified:

* **DataFrame Boundary**: The training portion of the DataFrame ends at index `split_idx - 1`.
* **Sequence Lookback**: Any sequence $X_k$ contains features from index $k$ to $k + n\_steps - 1$.
* **Train Sequence Restriction**: To prevent future data points from entering the training feature set, the highest index in any training sequence must be $\le split\_idx - 1$.
  $$k + n\_steps - 1 \le split\_idx - 1 \implies k \le split\_idx - n\_steps$$
* **Index Alignment**: The sequence indices are $0, 1, ..., seq\_split\_idx - 1$. Thus, the total number of training sequences is:
  ```python
  seq_split_idx = split_idx - n_steps + 1
  ```
* **Test Sequence Start**: The first sequence in the test set is at index `seq_split_idx`, spanning features from `split_idx - n_steps + 1` to `split_idx`. This is the first sequence that utilizes the new testing feature point at `split_idx` to predict its corresponding future target `split_idx + lookup_step`, preserving continuity without lookahead leakage.

---

## 4. Documentation and Comment Accuracy

All docstrings, parameter definitions, and in-line code comments are accurate, descriptive, and match the implementation:
* Docstrings clarify that `last_sequence` is scaled using the training scalers and is ready for model inference.
* Comments on index alignment explain the mathematical rationale behind `seq_split_idx`.

---

## 5. NaN Check Analysis in Demo Results

In the demo summary [c2_data_loader_test_results.md](file:///E:/STOCK/reports/C2/c2_data_loader_test_results.md), the final section states:
```markdown
- **Missing/NaN Values Found in Raw Data**: Yes
- **Any NaN Values Remaining in Processed Arrays**: No
```

### Potential Misleading Aspect:
Checking for NaNs on `result['df']` using `df.isna().any().any()` will evaluate to `True` because `df` contains the shifted `'future'` column, which naturally has `lookup_step` (e.g. 1) NaN values at the very end. 

This indicates `Yes` for NaNs found in "Raw Data", even if the raw historical stock prices downloaded from Yahoo Finance were 100% clean and contained no missing trading days.

### Recommendation:
To make this check more accurate and avoid confusing developers about actual data corruption vs. shift-induced gaps, future diagnostics should query NaNs prior to target shifting:
```python
# Check for NaNs in downloaded raw price columns only
nan_in_raw = df.drop(columns=['future']).isna().any().any()
```
This isolates real missing historical prices from expected sequence truncation gaps.
