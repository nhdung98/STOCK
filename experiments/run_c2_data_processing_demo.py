import sys
import numpy as np
from pathlib import Path

# Add the project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data_processing import load_stock_data

def generate_summary():
    ticker = "CBA.AX"
    start_date = "2020-01-01"
    end_date = "2024-07-02"
    feature_columns = ["Open", "High", "Low", "Close", "Volume"]
    target_column = "Close"
    
    cache_file = Path("datasets") / f"{ticker}_{start_date}_{end_date}.csv"
    cache_exists = cache_file.exists()
    
    # Load data
    result = load_stock_data(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        feature_columns=feature_columns,
        target_column=target_column,
        n_steps=60,
        lookup_step=1,
        split_method="ratio",
        test_size=0.2,
        use_cache=True
    )
    
    # Analyze NaN values in returned structures
    nan_in_df = result['df'].isna().any().any()
    nan_in_X_train = np.isnan(result['X_train']).any()
    nan_in_y_train = np.isnan(result['y_train']).any()
    nan_in_X_test = np.isnan(result['X_test']).any()
    nan_in_y_test = np.isnan(result['y_test']).any()
    nan_in_last_seq = np.isnan(result['last_sequence']).any()
    nan_remains = (nan_in_X_train or nan_in_y_train or nan_in_X_test or 
                   nan_in_y_test or nan_in_last_seq)
    
    train_dates = result['train_df'].index
    test_dates = result['test_df'].index
    
    # Format the summary text
    summary_lines = [
        "# Task C.2 Data Loader Processing Demo Results",
        "",
        "## Summary Details",
        f"- **Ticker / Asset**: `{ticker}`",
        f"- **Start Date**: `{start_date}`",
        f"- **End Date**: `{end_date}`",
        f"- **Data Source**: {'Local CSV Cache' if cache_exists else 'Yahoo Finance (yfinance API)'}",
        f"- **Cache Status**: {'Cached File Found and Loaded' if cache_exists else 'Fresh Download and Cached Locally'}",
        f"- **Cache File Path**: `{cache_file.resolve()}`",
        f"- **Selected Feature Columns**: `{feature_columns}`",
        f"- **Target Column**: `{target_column}`",
        "",
        "## Dataset Partitioning and Shapes",
        f"- **Raw DataFrame shape**: `{result['df'].shape}`",
        f"- **X_train shape**: `{result['X_train'].shape}` (Number of sequences, lookback steps, features)",
        f"- **y_train shape**: `{result['y_train'].shape}`",
        f"- **X_test shape**: `{result['X_test'].shape}`",
        f"- **y_test shape**: `{result['y_test'].shape}`",
        f"- **last_sequence shape**: `{result['last_sequence'].shape}`",
        "",
        "## Chronological Date Ranges",
        f"- **Training Set Date Range**: `{train_dates.min().strftime('%Y-%m-%d')} to {train_dates.max().strftime('%Y-%m-%d')} ({len(train_dates)} trading days)`",
        f"- **Testing Set Date Range**: `{test_dates.min().strftime('%Y-%m-%d')} to {test_dates.max().strftime('%Y-%m-%d')} ({len(test_dates)} trading days)`",
        "",
        "## Data Scalers and Integrity Checks",
        f"- **Fitted Scalers**: `{list(result['scalers'].keys())}`",
        f"- **Missing/NaN Values Found in Raw Data**: `{'Yes' if nan_in_df else 'No'}`",
        f"- **Any NaN Values Remaining in Processed Arrays**: `{'Yes' if nan_remains else 'No'}`",
        ""
    ]
    
    summary_text = "\n".join(summary_lines)
    
    # Print summary
    print(summary_text)
    
    # Save summary to reports/C2/c2_data_loader_test_results.md
    report_file = Path("reports/C2/c2_data_loader_test_results.md")
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(summary_text, encoding="utf-8")
    print(f"Summary written to: {report_file.resolve()}")

if __name__ == "__main__":
    generate_summary()
