# Data Processing Implementation Notes

This document provides a comprehensive overview of the design, parameters, preprocessing logic, and architecture of the data processing module in [data_processing.py](file:///E:/STOCK/src/data_processing.py), focusing on its core features and train/test splitting methods.

---

## 1. Core C.2 Features
The module focuses on six essential features for robust time-series data preparation:
1. **Local CSV Caching**: Downloads data from the `yfinance` API once and caches it locally as a CSV named `{ticker}_{start_date}_{end_date}.csv` to prevent redundant downloads and network overhead.
2. **Multi-Feature Support**: Preprocesses and incorporates multiple feature columns as inputs, allowing the model to look beyond simple closing prices.
3. **NaN Handling**: Implements user-defined strategies (`ffill`, `bfill`, or `drop`) to clean missing trading days.
4. **Chronological Splitting**: The recommended and default approach for time-series forecasting, preserving historical ordering and preventing lookahead bias.
5. **Leak-Aware Scaling**: Fits normalization scalers strictly on the training subset only, transforming both training and test subsets using those pre-calculated parameters.
6. **LSTM Sequence Generation**: Automatically bundles chronological days into lookback windows (`n_steps`) suitable for recurrent networks.

---

## 2. Parameter Meanings

| Parameter | Type | Default | Description |
|---|---|---|---|
| `ticker` | `str` or `pd.DataFrame` | *Required* | Stock ticker symbol (e.g., `'AAPL'`, `'AMZN'`) to fetch, or a pre-loaded pandas DataFrame. |
| `start_date` | `str` | *Required* | Start date in `'YYYY-MM-DD'` format. |
| `end_date` | `str` | *Required* | End date in `'YYYY-MM-DD'` format. |
| `feature_columns` | `list` | `['Close']` | Columns to be used as sequence inputs for model training (supports multi-feature configurations). |
| `target_column` | `str` | `'Close'` | The base price column from which the prediction target is derived. |
| `n_steps` | `int` | `60` | Number of historical periods (lookback window size) included in each sequence. |
| `lookup_step` | `int` | `1` | *(Internal Optional)* The step offset into the future to predict (number of periods ahead). |
| `test_size` | `float` | `0.2` | Proportion of cleaned sequences to reserve for validation/testing. Used in `'ratio'` and `'random'` splits. |
| `split_method` | `str` | `'ratio'` | The splitting algorithm to use: `'ratio'`, `'date'`, or `'random'`. |
| `split_date` | `str` | `None` | The specific calendar date boundary (YYYY-MM-DD) for `'date'` split. |
| `split_by_date` | `bool` | `None` | *(Backwards Compatibility)* If provided, maps to `split_method`: `True` -> `'ratio'`, `False` -> `'random'`. |
| `shuffle` | `bool` | `True` | Shuffles the generated training sequences (preserves chronological order of the testing sequences). |
| `scale` | `bool` | `True` | Enables `MinMaxScaler` feature and target normalization to range `[0, 1]`. |
| `cache_dir` | `str` | `'datasets'` | Local subdirectory directory name where downloaded CSV caches are stored. |
| `use_cache` | `bool` | `True` | If `True`, reads from local cache if a matching query file exists. |
| `nan_strategy` | `str` | `'ffill'` | Imputation strategy for raw gaps: `'ffill'` (default), `'bfill'`, `'drop'`, or `'none'`. |

---

## 3. Preprocessing Order
To ensure correctness and completely avoid lookahead bias, the pipeline strictly follows this execution order:
1. **Source Loading**: Loads data via cache file check, downloading using `yfinance` only if the file is missing or `use_cache=False`.
2. **Column Validation**: Verifies that all requested feature columns and target columns exist.
3. **Data Quality / Imputation (NaN Handling)**: Imputes or removes raw `NaN` values based on the `nan_strategy`.
4. **Target Generation**: Shifts the target column by `-lookup_step` to produce a `'future'` target column.
5. **Sequence Capture for Inference**: Extracts the last `n_steps` rows of the raw feature columns as `last_sequence` to predict unseen future periods (beyond the end of the historical dataset).
6. **Target Pruning**: Drops shifted target rows which are `NaN` (due to the future shift) to produce `df_clean`.
7. **DataFrame Splitting**: Splits the cleaned DataFrame based on `split_method` (ratio, date, or random) into `train_df` and `test_df` to establish scaling boundaries.
8. **Leak-Aware Scaling**: Fits scalers **exclusively** on `train_df` and transforms `df_clean` and `last_sequence`.
9. **LSTM Sequence Generation**: Constructs the 3D sequence array `X` and 1D target array `y` using a rolling lookback window.
10. **Sequence Partitioning**: Splits sequences into train/test sets depending on `split_method`.
11. **Sequence Shuffling**: Shuffles `X_train` and `y_train` in unison if `shuffle=True` and chronological splitting is selected.

---

## 4. Train/Test Splitting Methods

The module supports three distinct splitting methods:

### A. Ratio-Based Splitting (`split_method='ratio'`)
* **Behavior**: Slices the dataset chronologically based on a float proportion (`test_size`). For example, with `test_size=0.2`, the first 80% of chronological rows are allocated to training, and the final 20% are allocated to testing.
* **Sequence Alignment**: Aligns the sequence indices via `seq_split_idx = split_idx - n_steps + 1` to prevent training sequences from containing any feature rows from the test period.

### B. Date-Based Splitting (`split_method='date'`)
* **Behavior**: Uses a specific calendar date (`split_date`, e.g., `"2023-08-04"`) as the boundary. All rows before the split date are placed in the training set; all rows on or after the split date are placed in the test set.
* **Why Date-Based Split Was Added**:
  - In financial forecasting, it is vital to evaluate model performance over a fixed, specific historical period (e.g. comparing model results strictly against the stock movement of the last financial year).
  - A ratio-based split is variable: changing parameters (like `lookup_step` or removing NaNs) changes the total row count, which shifts the ratio split boundary date. Using a fixed calendar date ensures training and testing splits remain aligned with specific historical dates across different experiments.
* **Error Handling**: Raises clear errors if `split_date` is omitted, or if the selected date is out of range, resulting in empty training or testing partitions.

### C. Random Splitting (`split_method='random'`)
* **Behavior**: Randomly partitions rolling-window sequences into train and test sets using Scikit-Learn's `train_test_split()`.
* **Why it is included but not recommended for strict time-series forecasting**:
  - In time-series forecasting, sequential data dependency must be maintained.
  - Randomly splitting sequences shuffles future data points into the training fold and past data points into the test fold (lookahead bias). 
  - This leads to highly inflated testing metrics that do not reflect true out-of-sample performance, as the network is trained on data adjacent in time to the test points.

---

## 5. Scaling and Avoiding Data Leakage
To prevent future price information from leaking into the training process:
1. **Fit Boundary**: All `MinMaxScaler` objects call `.fit()` **only** on the training slice (`train_df`).
2. **Transform Boundary**: The fitted scalers then call `.transform()` on both the training and testing portions of `df_clean` and on the `last_sequence`.
3. This ensures that the minimum and maximum boundaries of the validation/test period are completely unknown to the scaler during training, mimicking true deployment conditions.
4. `.values` is used when passing columns to MinMaxScaler (e.g. `scaler.fit(train_df[[col]].values)`) to drop Pandas column headers and prevent Scikit-Learn feature name mismatch errors (when scaling different columns like `'Close'` and `'future'`).

---

## 6. NaN Imputation Warnings
* **`bfill` boundary leakage warning**: Backward-fill (`bfill`) carries future prices backward in time to fill gaps. If applied globally across the entire dataset before splitting, a NaN at the end of the training set will be filled with price data from the start of the test set, creating a lookahead data leak.
* **Recommendation**: Keep `nan_strategy="ffill"` as the default approach. Forward-fill carries the last known historical price forward, maintaining strict chronological validity.
