# Task C.2 Data Loader Processing Demo Results

## Summary Details
- **Ticker / Asset**: `CBA.AX`
- **Start Date**: `2020-01-01`
- **End Date**: `2024-07-02`
- **Data Source**: Local CSV Cache
- **Cache Status**: Cached File Found and Loaded
- **Cache File Path**: `E:\STOCK\datasets\CBA.AX_2020-01-01_2024-07-02.csv`
- **Selected Feature Columns**: `['Open', 'High', 'Low', 'Close', 'Volume']`
- **Target Column**: `Close`

## Dataset Partitioning and Shapes
- **Raw DataFrame shape**: `(1137, 6)`
- **X_train shape**: `(849, 60, 5)` (Number of sequences, lookback steps, features)
- **y_train shape**: `(849,)`
- **X_test shape**: `(228, 60, 5)`
- **y_test shape**: `(228,)`
- **last_sequence shape**: `(60, 5)`

## Chronological Date Ranges
- **Training Set Date Range**: `2020-01-02 to 2023-08-03 (908 trading days)`
- **Testing Set Date Range**: `2023-08-04 to 2024-06-28 (228 trading days)`

## Data Scalers and Integrity Checks
- **Fitted Scalers**: `['Open', 'High', 'Low', 'Close', 'Volume']`
- **Missing/NaN Values Found in Raw Data**: `Yes`
- **Any NaN Values Remaining in Processed Arrays**: `No`
