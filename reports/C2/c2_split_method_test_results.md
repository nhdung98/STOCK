# Task C.2 Split Methods Test Results

This document captures the evaluation results of the three splitting methods implemented in `load_stock_data` for ticker `CBA.AX` between `2020-01-01` and `2024-07-02`.

## Test 1: Ratio-Based Chronological Split
- **Parameters**: `split_method='ratio'`, `test_size=0.2`
  - **X_train shape**: `(849, 60, 5)`
  - **y_train shape**: `(849,)`
  - **X_test shape**: `(228, 60, 5)`
  - **y_test shape**: `(228,)`
  - **Training Date Range**: `2020-01-02 to 2023-08-03` (908 rows)
  - **Testing Date Range**: `2023-08-04 to 2024-06-28` (228 rows)
  - **Scaler Keys**: `['Open', 'High', 'Low', 'Close', 'Volume']`
  - **NaN Values Remaining in Processed Arrays**: `No`

## Test 2: Date-Based Chronological Split
- **Parameters**: `split_method='date'`, `split_date='2023-08-04'`
  - **X_train shape**: `(849, 60, 5)`
  - **y_train shape**: `(849,)`
  - **X_test shape**: `(228, 60, 5)`
  - **y_test shape**: `(228,)`
  - **Training Date Range**: `2020-01-02 to 2023-08-03` (908 rows)
  - **Testing Date Range**: `2023-08-04 to 2024-06-28` (228 rows)
  - **Scaler Keys**: `['Open', 'High', 'Low', 'Close', 'Volume']`
  - **NaN Values Remaining in Processed Arrays**: `No`

## Test 3: Random Split (Shuffled)
- **Parameters**: `split_method='random'`, `test_size=0.2`
  - **X_train shape**: `(861, 60, 5)`
  - **y_train shape**: `(861,)`
  - **X_test shape**: `(216, 60, 5)`
  - **y_test shape**: `(216,)`
  - **Training Date Range**: `2020-01-02 to 2024-06-28` (908 rows - Random subset)
  - **Testing Date Range**: `2020-01-07 to 2024-06-18` (228 rows - Random subset)
  - **Scaler Keys**: `['Open', 'High', 'Low', 'Close', 'Volume']`
  - **NaN Values Remaining in Processed Arrays**: `No`
