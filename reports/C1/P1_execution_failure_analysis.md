# P1 Execution Failure Analysis (yahoo_fin JSONDecodeError)

This document analyzes the execution failure encountered in the reference project (**P1**) before training starts, specifically when fetching historical stock data.

---

## 1. Root Cause Analysis

### The Error
```text
requests.exceptions.JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```

### The Line of Failure
Inside [stock_prediction.py (P1)](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L45):
```python
df = si.get_data(ticker)
```

### Explanation
1. **Defunct API Endpoints**: The `yahoo_fin` library (last updated in 2021, version `0.8.9.1`) relies on legacy, unpublicized Yahoo Finance endpoints (e.g., query URLs under `query1.finance.yahoo.com` or `query2.finance.yahoo.com`).
2. **API Cookie/Crumb Requirement**: Yahoo Finance modified their security rules to require cookie validation and cryptographic crumbs (`&crumb=...`) for all client request sessions to prevent automated scraping. 
3. **Invalid JSON Response**: When `yahoo_fin` executes a request without session cookies/crumbs, Yahoo Finance returns a `401 Unauthorized` or an HTML error page. The library's internals attempt to decode this response directly as a JSON object (via `response.json()`), which throws `requests.exceptions.JSONDecodeError` because the response begins with HTML tags (`<...`) rather than valid JSON structure (`{...` or `[...]`).

---

## 2. Issue Classification

- **Is the issue caused by the environment or by outdated project code?**
  The issue is caused by **outdated project code** inside P1. The dependency `yahoo_fin` is obsolete and can no longer bypass current Yahoo Finance scraping policies.
- **Specific Root Causes Evaluated**:
  - **Yahoo Finance API Changes**: **Yes (Primary)**. Yahoo Finance deprecated direct JSON queries and introduced strict crumb/cookie verification.
  - **Missing Dependency**: **No**. All required packages from P1's `requirements.txt` are successfully installed in the virtual environment.
  - **requests_html issue**: **No**. The function `get_data()` uses standard `requests` under the hood, not `requests_html`.
  - **Library Version Incompatibility**: **Yes (Secondary)**. `yahoo_fin` is unmaintained and incompatible with current Yahoo API structures.

---

## 3. Affected Files

- [E:\STOCK\pythoncode-tutorials\machine-learning\stock-prediction\stock_prediction.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py) (Specifically lines 6 and 42–50 where the library is imported and called).

---

## 4. Proposed Fixes

### Fix Option A: Replace `yahoo_fin` with `yfinance` (Recommended)
`yfinance` is actively maintained and handles cookie and crumb management automatically. Replacing `yahoo_fin` with `yfinance` in P1's loading utilities allows stable downloads, just as it does in v0.1.

### Fix Option B: Upgrade `yahoo_fin` (Not Feasible)
Upgrading `yahoo_fin` is not possible because the package has been abandoned by its author and no official updates exist on PyPI to fix the cookies/crumbs issue.

---

## 5. Minimal Code Changes Required (Option A)

To resolve the error, modify the following lines in [stock_prediction.py (P1)](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py):

### Change 1: Replace the import
Replace [line 6](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L6):
```python
from yahoo_fin import stock_info as si
```
with:
```python
import yfinance as yf
```

### Change 2: Update the `load_data` download routine
Modify the fetch logic inside `load_data` ([lines 42–50](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L42-L50)):

**Before:**
```python
    # see if ticker is already a loaded stock from yahoo finance
    if isinstance(ticker, str):
        # load it from yahoo_fin library
        df = si.get_data(ticker)
    elif isinstance(ticker, pd.DataFrame):
        # already loaded, use it directly
        df = ticker
    else:
        raise TypeError("ticker can be either a str or a `pd.DataFrame` instances")
```

**After (with Column Mapping to match P1's expected lowercase layout):**
```python
    # see if ticker is already a loaded stock from yahoo finance
    if isinstance(ticker, str):
        # download daily data using yfinance to bypass the crumb/cookie block
        df = yf.download(ticker)
        
        # Rename columns to lowercase to match the rest of P1 feature expectations
        df = df.rename(columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adjclose",
            "Volume": "volume"
        })
    elif isinstance(ticker, pd.DataFrame):
        # already loaded, use it directly
        df = ticker
    else:
        raise TypeError("ticker can be either a str or a `pd.DataFrame` instances")
```
