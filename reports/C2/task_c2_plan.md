# Task C.2 Implementation Plan: Reusable Data Loader & Preprocessing (Simplified)

This document outlines the requirements, current weaknesses, proposed design, and verification plan for improving the data loading and preprocessing stage of the stock prediction model.

---

## 1. What Task C.2 Requires
Task C.2 requires designing and implementing a reusable data processing function that modularizes and improves data loading, cleaning, caching, scaling, and splitting. The goal is to transition from the hardcoded, single-feature, and manual data loading in v0.1 (`E:\STOCK\stock_prediction.py`) to a robust, flexible, and leak-free pipeline.

---

## 2. Weaknesses in v0.1 Data Processing
* **No Caching/Local Storage Support**: It downloads stock history from Yahoo Finance on every run, introducing latency and relying on external API availability.
* **Single Feature Restriction**: It scales and uses only one column (typically `Close`), missing out on other predictive signals like `Volume`, `Open`, `High`, `Low`, or `Adj Close`.
* **Manual and Error-Prone Train/Test Split**: It runs `yf.download` twice for separate train/test date intervals. This is redundant and makes chronological train/test partitioning from a single continuous historical block difficult.
* **Vulnerability to Out-of-Bounds Scaling**: Test data is transformed using a scaler fitted on the training data range. If test prices exceed training bounds, scaled test inputs fall outside `[0, 1]`, which can degrade LSTM performance.
* **No Handling of Missing Values**: There is no explicit handling for `NaN` values that can occur due to data gaps, trading halts, or column shifts.

---

## 3. What P1 Already Does Well
* **Multi-Feature Support**: Accepts a custom list of `feature_columns` to scale and feed into the network.
* **Unified Dataset Splits**: Downloads the entire dataset once, splits it chronologically or randomly, and shuffles training sequences.
* **MinMaxScaler Dictionaries**: Creates separate scalers per feature column, making inverse transformations clean and structured.
* **NaN Dropping**: Cleans up shifted target columns using `dropna()`.

---

## 4. Proposed Function Signature for C.2 Data Loader

```python
def load_stock_data(
    ticker,
    start_date,
    end_date,
    feature_columns=None,
    target_column="Close",
    n_steps=60,
    lookup_step=1,
    test_size=0.2,
    split_by_date=True,
    shuffle=True,
    scale=True,
    cache_dir="datasets",
    use_cache=True,
    nan_strategy="ffill"
):
```

---

## 5. Explanation of Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `ticker` | `str` or `pd.DataFrame` | *Required* | Ticker symbol (e.g., `'CBA.AX'`) or an already loaded DataFrame. |
| `start_date` | `str` | *Required* | The start date for downloading historical stock data (e.g. `'2020-01-01'`). |
| `end_date` | `str` | *Required* | The end date for downloading historical stock data (e.g. `'2023-08-01'`). |
| `feature_columns`| `list` | `['Close']` | List of column names to serve as inputs to the model. |
| `target_column` | `str` | `'Close'` | The target price column to predict (e.g., `'Close'`, `'Adj Close'`). |
| `n_steps` | `int` | `60` | Lookback window size (sequence length of historical data used for one prediction). |
| `lookup_step` | `int` | `1` | *(Internal Optional)* The number of days into the future to predict (target offset). |
| `test_size` | `float` | `0.2` | Fraction of the dataset reserved for testing/validation. |
| `split_by_date` | `bool` | `True` | Chronological train/test splitting. **(Recommended and Default)** |
| `shuffle` | `bool` | `True` | Whether to shuffle the sequences in the training set. |
| `scale` | `bool` | `True` | Whether to scale feature columns to the `[0, 1]` range using `MinMaxScaler`. |
| `cache_dir` | `str` | `'datasets'` | Local folder to load from or save to as local CSV cache. |
| `use_cache` | `bool` | `True` | If `True`, use cached files when available. |
| `nan_strategy` | `str` | `'ffill'` | Strategy for handling gaps in raw data. |

---

## 6. Core C.2 Design Features
1. **Local CSV Caching**: Files are named as `cache_dir/{ticker}_{start_date}_{end_date}.csv` to ensure cached files are mapped uniquely to date queries.
2. **Multi-Feature Support**: Validates and scales any custom list of columns in `feature_columns`.
3. **NaN Handling**: Implements user-defined strategies (`ffill`, `bfill`, or `drop`) on raw columns. Gaps created by future prediction shifting are dropped at the end.
4. **Chronological Train/Test Splitting**: The recommended and default approach for time-series forecasting. Sequences are partitioned using mathematically aligned indices to prevent lookahead leakage.
5. **Leak-Aware Scaling**: Fits `MinMaxScaler` objects **only** on the training subset, then transforms both training and test subsets using those parameters.
6. **LSTM Sequence Generation**: Creates 3D lookback sequences of length `n_steps` for training.

---

## 7. Risks or Issues to Watch For (Data Leakage & Lookahead Bias)
* **Data Leakage in Scaling**: Sharing information from the test dataset during fitting. Fix: Call `.fit()` on training set only, then `.transform()` on training and test sets.
* **Lookahead Bias in Splits**: Shuffling the dataset *before* chronological splitting. This mixes future samples into training folds. Fix: Perform chronological splits first, then shuffle training sequences.
* **Boundary Exceedance**: If test values go outside training boundaries, `MinMaxScaler` maps them outside `[0, 1]`. If this occurs frequently, alternative scalers (e.g., `StandardScaler` or robust scaling) should be explored.
* **Sequence Alignment Overlaps**: Correctly offset the test set start inputs so that the first test prediction uses the last `n_steps` elements of the training set, avoiding an initial gap or lookahead overlap.
