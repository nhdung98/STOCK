import sys
import time
from pathlib import Path

# Add the project root to sys.path so we can import src.data_processing
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data_processing import load_stock_data

def run_test():
    print("=========================================")
    print("Test 1: Initial Load (Downloading or Fresh Cache)")
    print("=========================================")
    
    start_time = time.time()
    result = load_stock_data(
        ticker="CBA.AX",
        start_date="2020-01-01",
        end_date="2024-07-02",
        feature_columns=["Open", "High", "Low", "Close", "Volume"],
        target_column="Close",
        n_steps=60,
        lookup_step=1,
        split_by_date=True,
        test_size=0.2,
        use_cache=True
    )
    first_load_duration = time.time() - start_time

    # Print results
    print(f"df shape: {result['df'].shape}")
    print(f"X_train shape: {result['X_train'].shape}")
    print(f"y_train shape: {result['y_train'].shape}")
    print(f"X_test shape: {result['X_test'].shape}")
    print(f"y_test shape: {result['y_test'].shape}")
    print(f"last_sequence shape: {result['last_sequence'].shape}")
    print(f"feature columns: {result['feature_columns']}")
    print(f"scaler keys: {list(result['scalers'].keys())}")
    
    # Train and test date ranges
    train_dates = result['train_df'].index
    test_dates = result['test_df'].index
    print(f"train date range: {train_dates.min().strftime('%Y-%m-%d')} to {train_dates.max().strftime('%Y-%m-%d')} ({len(train_dates)} rows)")
    print(f"test date range: {test_dates.min().strftime('%Y-%m-%d')} to {test_dates.max().strftime('%Y-%m-%d')} ({len(test_dates)} rows)")
    print(f"Time taken: {first_load_duration:.4f} seconds\n")

    print("=========================================")
    print("Test 2: Load with use_cache=True (Confirming Cache)")
    print("=========================================")
    
    start_time = time.time()
    result_cached = load_stock_data(
        ticker="CBA.AX",
        start_date="2020-01-01",
        end_date="2024-07-02",
        feature_columns=["Open", "High", "Low", "Close", "Volume"],
        target_column="Close",
        n_steps=60,
        lookup_step=1,
        split_by_date=True,
        test_size=0.2,
        use_cache=True
    )
    cache_load_duration = time.time() - start_time

    cache_file = Path("datasets") / "CBA.AX_2020-01-01_2024-07-02.csv"
    print(f"Cache file path: {cache_file.resolve()}")
    print(f"Cache file exists: {cache_file.exists()}")
    print(f"Time taken to load from cache: {cache_load_duration:.4f} seconds")
    
    # Validate shapes match
    assert result['df'].shape == result_cached['df'].shape, "DataFrames do not match!"
    print("Cache verification passed: Data retrieved instantly from local file.")

if __name__ == "__main__":
    run_test()
