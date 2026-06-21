import os
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

def load_stock_data(
    ticker,
    start_date,
    end_date,
    feature_columns=None,
    target_column="Close",
    n_steps=60,
    lookup_step=1,
    test_size=0.2,
    split_method="ratio",
    split_date=None,
    split_by_date=None,
    shuffle=True,
    scale=True,
    cache_dir="datasets",
    use_cache=True,
    nan_strategy="ffill"
):
    """
    Downloads, cleans, preprocesses, scales, and splits stock market data
    for sequential models (e.g. LSTM) training and evaluation.
    
    Parameters:
    -----------
    ticker : str or pd.DataFrame
        Ticker symbol to download (e.g., 'AAPL') or an already loaded DataFrame.
    start_date : str
        Start date for the dataset (YYYY-MM-DD).
    end_date : str
        End date for the dataset (YYYY-MM-DD).
    feature_columns : list, optional
        List of feature column names. Defaults to ['Close'].
    target_column : str, optional
        Column name to predict. Defaults to 'Close'.
    n_steps : int, optional
        Length of the lookback sequence (window size). Defaults to 60.
    lookup_step : int, optional
        *(Internal Optional)* Number of steps into the future to predict. Defaults to 1.
    test_size : float, optional
        Fraction of data reserved for testing. Used in 'ratio' and 'random' splits. Defaults to 0.2.
    split_method : str, optional
        The splitting algorithm to use ('ratio', 'date', 'random'). Defaults to 'ratio'.
        - 'ratio': Chronological split using test_size (e.g., first 80% train, last 20% test).
        - 'date': Chronological split at a specific calendar date (split_date).
        - 'random': Shuffled train/test split. (Warning: Not recommended for strict forecasting).
    split_date : str, optional
        The specific calendar date boundary (YYYY-MM-DD) for 'date' split_method.
    split_by_date : bool, optional
        *(Backwards Compatibility)* If provided, maps to split_method:
        True -> 'ratio', False -> 'random'. split_method takes precedence.
    shuffle : bool, optional
        If True, shuffle the training sequences. Defaults to True.
    scale : bool, optional
        If True, scale values to [0, 1] using MinMaxScaler. Defaults to True.
    cache_dir : str, optional
        Folder to save/load cached CSV files. Defaults to 'datasets'.
    use_cache : bool, optional
        If True, use cache if file exists; otherwise download. Defaults to True.
    nan_strategy : str, optional
        Imputation strategy for NaN values ('ffill', 'bfill', 'drop', 'none'). Defaults to 'ffill'.
        
    Returns:
    --------
    dict
        A dictionary containing:
        - 'df': Original/Downloaded DataFrame (with raw values).
        - 'X_train': Numpy array of training sequences.
        - 'y_train': Numpy array of training targets.
        - 'X_test': Numpy array of testing sequences.
        - 'y_test': Numpy array of testing targets.
        - 'feature_columns': Feature column list.
        - 'target_column': Target column name.
        - 'scalers': Dictionary of fitted MinMaxScaler instances.
        - 'train_df': Cleaned training DataFrame slice (unscaled).
        - 'test_df': Cleaned testing DataFrame slice (unscaled).
        - 'last_sequence': Scaled features of the last `n_steps` rows of the original dataset.
    """
    # 1. Default feature columns
    if feature_columns is None:
        feature_columns = ["Close"]

    # 2. Backwards compatibility mapping for split_by_date
    if split_by_date is not None:
        if split_by_date is True and split_method == "ratio":
            split_method = "ratio"
        elif split_by_date is False and split_method == "ratio":
            split_method = "random"

    # 3. Cache handling using pathlib
    cache_path = Path(cache_dir)
    cache_file = cache_path / f"{ticker}_{start_date}_{end_date}.csv"

    df = None
    if isinstance(ticker, pd.DataFrame):
        df = ticker.copy()
    else:
        if use_cache and cache_file.exists():
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        else:
            df = yf.download(ticker, start=start_date, end=end_date)
            if df.empty:
                raise ValueError(f"No data found for ticker {ticker} between {start_date} and {end_date}.")
            # Drop multi-index columns if present (common in newer yfinance versions)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if use_cache:
                cache_path.mkdir(parents=True, exist_ok=True)
                df.to_csv(cache_file)

    # 4. Column validation
    required_cols = list(set(feature_columns + [target_column]))
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in DataFrame: {missing_cols}")

    # 5. Handle NaN values in raw data
    # WARNING: bfill (backward-fill) carries values from the future into the past.
    # If applied globally before splitting, it can leak future test prices across 
    # the train/test boundary into the training set. Recommended default is 'ffill'.
    if nan_strategy == "ffill":
        df = df.ffill()
    elif nan_strategy == "bfill":
        df = df.bfill()
    elif nan_strategy == "drop":
        df = df.dropna(subset=required_cols)
    elif nan_strategy == "none":
        pass
    else:
        raise ValueError(f"Unknown nan_strategy: {nan_strategy}")

    # 6. Create shifted target column
    df['future'] = df[target_column].shift(-lookup_step)

    # 7. Extract last sequence before dropping shifted NaNs
    # last_sequence contains features of the final n_steps rows in the dataset
    if len(df) < n_steps:
        raise ValueError(f"Dataset length ({len(df)}) is shorter than n_steps ({n_steps}).")
    last_sequence_raw = df[feature_columns].tail(n_steps).values

    # 8. Drop shifted target NaNs to get df_clean (we can't train on sequences with no known future target)
    df_clean = df.dropna(subset=['future']).copy()
    if len(df_clean) < n_steps:
        raise ValueError(f"Dataset length after dropping target NaNs ({len(df_clean)}) is shorter than n_steps ({n_steps}).")

    # 9. Split DataFrame to establish fitting boundary for scaling
    # We split first to ensure MinMaxScaler fits strictly on training data, preventing leakage.
    if split_method == "ratio":
        split_idx = int(len(df_clean) * (1 - test_size))
        train_df = df_clean.iloc[:split_idx].copy()
        test_df = df_clean.iloc[split_idx:].copy()
    elif split_method == "date":
        if split_date is None:
            raise ValueError("split_date must be provided when split_method='date'.")
        # Ensure data is sorted chronologically for correct calendar indexing
        df_clean = df_clean.sort_index()
        split_date_dt = pd.to_datetime(split_date).date()
        
        train_df = df_clean[df_clean.index.date < split_date_dt].copy()
        test_df = df_clean[df_clean.index.date >= split_date_dt].copy()
        
        if train_df.empty:
            raise ValueError(f"split_date '{split_date}' is too early, resulting in an empty training set.")
        if test_df.empty:
            raise ValueError(f"split_date '{split_date}' is too late, resulting in an empty testing set.")
        
        split_idx = len(train_df)
    elif split_method == "random":
        # WARNING: Random splitting of rows/sequences is not recommended for strict time-series forecasting.
        # It breaks chronological dependency, causing lookahead bias by mixing future and past sequences.
        train_df, test_df = train_test_split(df_clean, test_size=test_size, shuffle=True, random_state=42)
    else:
        raise ValueError(f"Unknown split_method: {split_method}. Supported: 'ratio', 'date', 'random'.")

    # 10. Fit and apply MinMaxScaler per column
    # CRITICAL LEAK PREVENTION: All scalers are fit ONLY on train_df. They then transform df_clean and last_sequence.
    # This ensures that test subset parameters (e.g. min, max, mean) are completely hidden during training.
    scalers = {}
    df_scaled = df_clean.copy()

    if scale:
        for col in feature_columns:
            scaler = MinMaxScaler()
            scaler.fit(train_df[[col]].values)
            df_scaled[col] = scaler.transform(df_clean[[col]].values)
            scalers[col] = scaler

        # Separate scaler for target column
        target_scaler = MinMaxScaler()
        target_scaler.fit(train_df[[target_column]].values)
        df_scaled['future'] = target_scaler.transform(df_clean[['future']].values)
        scalers[target_column] = target_scaler

        # Scale last_sequence using the fitted feature scalers
        last_sequence = np.empty_like(last_sequence_raw, dtype=np.float32)
        for idx, col in enumerate(feature_columns):
            last_sequence[:, idx] = scalers[col].transform(last_sequence_raw[:, idx].reshape(-1, 1)).squeeze()
    else:
        last_sequence = last_sequence_raw.astype(np.float32)

    # 11. Build sliding-window sequences
    X, y = [], []
    features_data = df_scaled[feature_columns].values
    target_data = df_scaled['future'].values

    for i in range(n_steps, len(df_scaled) + 1):
        X.append(features_data[i - n_steps:i])
        y.append(target_data[i - 1])

    X = np.array(X)
    y = np.array(y)

    # 12. Split sequences into train/test
    if split_method in ["ratio", "date"]:
        # Chronological index alignment:
        # j-th sequence ends at index j + n_steps - 1 of df_scaled.
        # Training sequences must end at or before split_idx - 1.
        # This matches seq_split_idx = split_idx - n_steps + 1.
        seq_split_idx = split_idx - n_steps + 1
        if seq_split_idx <= 0:
            raise ValueError(
                f"Training set row count ({split_idx}) is insufficient for lookback n_steps={n_steps}. "
                "Decrease n_steps, adjust test_size, or select a later split_date."
            )
        
        X_train, X_test = X[:seq_split_idx], X[seq_split_idx:]
        y_train, y_test = y[:seq_split_idx], y[seq_split_idx:]
        
        # Shuffle training sequences if shuffle is requested (preserves chronological order of the testing sequences)
        if shuffle:
            state = np.random.get_state()
            np.random.shuffle(X_train)
            np.random.set_state(state)
            np.random.shuffle(y_train)
    elif split_method == "random":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=shuffle, random_state=42
        )

    return {
        "df": df,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "feature_columns": feature_columns,
        "target_column": target_column,
        "scalers": scalers,
        "train_df": train_df,
        "test_df": test_df,
        "last_sequence": last_sequence
    }
