import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data_processing import load_stock_data

def format_date(dt_series):
    if isinstance(dt_series, pd.DatetimeIndex) and len(dt_series) > 0:
        return f"{dt_series.min().strftime('%Y-%m-%d')} to {dt_series.max().strftime('%Y-%m-%d')}"
    return "N/A (Random Split - Non-contiguous)"

def run_tests():
    ticker = "CBA.AX"
    start_date = "2020-01-01"
    end_date = "2024-07-02"
    feature_columns = ["Open", "High", "Low", "Close", "Volume"]
    target_column = "Close"
    
    output_lines = [
        "# Task C.2 Split Methods Test Results",
        "",
        f"This document captures the evaluation results of the three splitting methods implemented in `load_stock_data` for ticker `{ticker}` between `{start_date}` and `{end_date}`.",
        ""
    ]
    
    # 1. Ratio Split Test
    output_lines.append("## Test 1: Ratio-Based Chronological Split")
    output_lines.append("- **Parameters**: `split_method='ratio'`, `test_size=0.2`")
    result_ratio = load_stock_data(
        ticker=ticker, start_date=start_date, end_date=end_date,
        feature_columns=feature_columns, target_column=target_column,
        split_method="ratio", test_size=0.2, shuffle=False
    )
    
    nan_in_ratio = (np.isnan(result_ratio['X_train']).any() or 
                    np.isnan(result_ratio['y_train']).any() or 
                    np.isnan(result_ratio['X_test']).any() or 
                    np.isnan(result_ratio['y_test']).any())
    
    output_lines.extend([
        f"  - **X_train shape**: `{result_ratio['X_train'].shape}`",
        f"  - **y_train shape**: `{result_ratio['y_train'].shape}`",
        f"  - **X_test shape**: `{result_ratio['X_test'].shape}`",
        f"  - **y_test shape**: `{result_ratio['y_test'].shape}`",
        f"  - **Training Date Range**: `{format_date(result_ratio['train_df'].index)}` ({len(result_ratio['train_df'])} rows)",
        f"  - **Testing Date Range**: `{format_date(result_ratio['test_df'].index)}` ({len(result_ratio['test_df'])} rows)",
        f"  - **Scaler Keys**: `{list(result_ratio['scalers'].keys())}`",
        f"  - **NaN Values Remaining in Processed Arrays**: `{'Yes' if nan_in_ratio else 'No'}`",
        ""
    ])

    # 2. Date Split Test
    split_date = "2023-08-04"
    output_lines.append("## Test 2: Date-Based Chronological Split")
    output_lines.append(f"- **Parameters**: `split_method='date'`, `split_date='{split_date}'`")
    result_date = load_stock_data(
        ticker=ticker, start_date=start_date, end_date=end_date,
        feature_columns=feature_columns, target_column=target_column,
        split_method="date", split_date=split_date, shuffle=False
    )
    
    nan_in_date = (np.isnan(result_date['X_train']).any() or 
                   np.isnan(result_date['y_train']).any() or 
                   np.isnan(result_date['X_test']).any() or 
                   np.isnan(result_date['y_test']).any())
    
    output_lines.extend([
        f"  - **X_train shape**: `{result_date['X_train'].shape}`",
        f"  - **y_train shape**: `{result_date['y_train'].shape}`",
        f"  - **X_test shape**: `{result_date['X_test'].shape}`",
        f"  - **y_test shape**: `{result_date['y_test'].shape}`",
        f"  - **Training Date Range**: `{format_date(result_date['train_df'].index)}` ({len(result_date['train_df'])} rows)",
        f"  - **Testing Date Range**: `{format_date(result_date['test_df'].index)}` ({len(result_date['test_df'])} rows)",
        f"  - **Scaler Keys**: `{list(result_date['scalers'].keys())}`",
        f"  - **NaN Values Remaining in Processed Arrays**: `{'Yes' if nan_in_date else 'No'}`",
        ""
    ])

    # 3. Random Split Test
    output_lines.append("## Test 3: Random Split (Shuffled)")
    output_lines.append("- **Parameters**: `split_method='random'`, `test_size=0.2`")
    result_random = load_stock_data(
        ticker=ticker, start_date=start_date, end_date=end_date,
        feature_columns=feature_columns, target_column=target_column,
        split_method="random", test_size=0.2, shuffle=True
    )
    
    nan_in_random = (np.isnan(result_random['X_train']).any() or 
                     np.isnan(result_random['y_train']).any() or 
                     np.isnan(result_random['X_test']).any() or 
                     np.isnan(result_random['y_test']).any())
    
    output_lines.extend([
        f"  - **X_train shape**: `{result_random['X_train'].shape}`",
        f"  - **y_train shape**: `{result_random['y_train'].shape}`",
        f"  - **X_test shape**: `{result_random['X_test'].shape}`",
        f"  - **y_test shape**: `{result_random['y_test'].shape}`",
        f"  - **Training Date Range**: `{format_date(result_random['train_df'].index)}` ({len(result_random['train_df'])} rows - Random subset)",
        f"  - **Testing Date Range**: `{format_date(result_random['test_df'].index)}` ({len(result_random['test_df'])} rows - Random subset)",
        f"  - **Scaler Keys**: `{list(result_random['scalers'].keys())}`",
        f"  - **NaN Values Remaining in Processed Arrays**: `{'Yes' if nan_in_random else 'No'}`",
        ""
    ])

    summary_text = "\n".join(output_lines)
    print(summary_text)
    
    # Save results to E:\STOCK\reports\C2\c2_split_method_test_results.md
    report_file = Path("reports/C2/c2_split_method_test_results.md")
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(summary_text, encoding="utf-8")
    print(f"Results report successfully written to: {report_file.resolve()}")

if __name__ == "__main__":
    run_tests()
