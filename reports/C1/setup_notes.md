# Setup Notes - Stock Prediction Project

This document details the configuration and preparation of the Python virtual environment for the stock prediction project.

## Environment Details

- **Python Version**: Python `3.11.9`
  > [!NOTE]
  > The system default Python version was `3.14.2`. However, since **TensorFlow** does not currently provide Windows binaries (wheels) for Python `3.14`, and **pandas-datareader** has syntax incompatibilities with Python `3.14` and Pandas `3.0+`, the virtual environment was successfully created using **Python 3.11.9** (installed at `C:\Users\LENOVO\AppData\Local\Programs\Python\Python311\python.exe`) which offers full support for all libraries.
- **Virtual Environment Location**: `E:\STOCK\.venv`
- **Generated Requirements File**: `E:\STOCK\requirements.txt`

## How to Activate the Environment

Depending on your shell, run one of the following commands from the project root directory (`E:\STOCK`):

### PowerShell (Default Windows terminal)
```powershell
.venv\Scripts\Activate.ps1
```

### Windows Command Prompt (cmd.exe)
```cmd
.venv\Scripts\activate.bat
```

### Git Bash
```bash
source .venv/Scripts/activate
```

---

## How to Run the Project

After activating the virtual environment, you can run the primary school project script with:
```powershell
python stock_prediction.py
```

---

## Installed Key Packages

The following key packages and their direct dependencies have been installed:

| Package | Version | Purpose |
| :--- | :--- | :--- |
| **numpy** | `2.4.6` | Numerical computing and array manipulation |
| **pandas** | `2.3.3` | Data analysis and structure manipulation |
| **matplotlib** | `3.11.0` | Visualization and graphing |
| **scikit-learn** (sklearn) | `1.9.0` | Data scaling, train-test splitting, and evaluation |
| **tensorflow** | `2.21.0` | Machine learning, deep learning back-end |
| **keras** | `3.14.1` | High-level neural network API |
| **yfinance** | `1.4.1` | Fetching stock market data from Yahoo Finance |
| **pandas-datareader** | `0.10.0` | Legacy data reading module |
| **yahoo-fin** | `0.8.9.1` | Reference project data scraping |

*For a full list of all 76 installed transitive dependencies, see [requirements.txt](file:///E:/STOCK/requirements.txt).*

---

## Dependency & Compatibility Decisions

1. **Python 3.11 vs. Python 3.14**: 
   - Python `3.14` had no wheels available for `tensorflow`, leading to a `Could not find a version that satisfies the requirement tensorflow` error.
   - We utilized the installed **Python 3.11.9** to ensure stable library support.

2. **sklearn Deprecated Package Workaround**:
   - The reference `requirements.txt` specifies `sklearn` (which is a deprecated dummy package). When installing it from PyPI directly, it triggers a blocker error telling users to use `scikit-learn`.
   - The environment variable `$env:SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL="True"` was used during installation to successfully install the reference requirements as requested, and `scikit-learn==1.9.0` was also explicitly installed.

3. **Pandas 3.0 Compatibility Issue with pandas-datareader**:
   - `pandas-datareader` threw a `TypeError: deprecate_kwarg() missing 1 required positional argument: 'new_arg_name'` upon importing under Pandas `3.0.3`.
   - We successfully resolved this by downgrading `pandas` to `<3.0.0` (specifically installing version `2.3.3`). All imports (including `pandas_datareader`) now verify successfully without errors.

4. **Websockets Sub-dependency Conflict**:
   - Installing `yfinance` upgraded the `websockets` library to version `16.0`.
   - The package `pyppeteer` (installed by `requests-html` which is imported by `yahoo-fin` in the reference project) requests `websockets<11.0,>=10.0`.
   - *Note*: This sub-dependency warning can be ignored since the core ML scripts do not use pyppeteer/headless Chrome features.
