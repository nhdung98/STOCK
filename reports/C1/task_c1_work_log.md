# Task C.1 Work Log

This working log documents the progress, findings, and technical setup for COS30018 Task C.1, comparing the baseline stock price predictor (v0.1) and the modular reference implementation (P1).

---

## 1. Environment Setup Summary

The virtual environment was successfully created and configured inside [E:\STOCK\.venv](file:///E:/STOCK/.venv) using **Python 3.11.9** (installed at `C:\Users\LENOVO\AppData\Local\Programs\Python\Python311\python.exe`). 

### Dependency & Compatibility Decisions
1. **Python Version Constraint**: The system default Python was `3.14.2`. However, TensorFlow does not currently provide binary wheels for Windows on Python 3.14, and `pandas-datareader` exhibits syntax crashes. Downgrading the virtual environment to Python `3.11.9` resolved these compatibility conflicts.
2. **Deprecated sklearn Package Wrapper**: The provided dependencies reference `sklearn` (a deprecated wrapper package). During installation, the environment variable `$env:SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL="True"` was set to bypass pip restrictions and proceed with scikit-learn v1.9.0 installation.
3. **Pandas 3.0 Compatibility**: Importing `pandas-datareader` under Pandas `3.0.3` threw a `TypeError: deprecate_kwarg() missing 1 required positional argument`. This was resolved by downgrading `pandas` to version `2.3.3`.
4. **Websockets Sub-dependency Conflict**: Installing `yfinance` upgraded the `websockets` dependency to `16.0`, which conflicted with `pyppeteer` (requires `<11.0`). This warning was ignored as headless browser utilities are not used in the core machine learning scripts.

*For details, see the original [setup_notes.md](file:///E:/STOCK/setup_notes.md).*

---

## 2. v0.1 Execution Result

The script [stock_prediction.py](file:///E:/STOCK/stock_prediction.py) was executed successfully. The output plot displays the testing period predictions against actual closing prices. The script remains running in the background while waiting for the user to close the interactive `plt.show()` graphical window.

### Graph Interpretation
- **Actual Stock Price Line** (Black): Plots the actual daily closing prices of `CBA.AX` during the test period (August 2023 to July 2024).
- **Predicted Stock Price Line** (Green): Plots the next-day close price forecasts.
- **Overall Trend Captured**: The model successfully mirrors the macro upward trend of the stock across the test timeline. However, the predicted line exhibits a clear **1-day lag**, shifting actual price actions to the right.
- **Prediction is Smoother than Actual Price**: Due to Mean Squared Error (MSE) loss minimization on noisy stock data, the LSTM behaves similarly to a moving average. It filters out high-frequency fluctuations, resulting in a line that is visually smoother than the real price series.
- **Model Underestimates Some Later Prices**: In the later portion of the test period (mid-2024), the actual price rises to new highs (surpassing the 120-130 range). Because the scaler was fit on the training period (maximum price observed was lower), these out-of-bound values are scaled above $1.0$, causing the model to consistently underestimate the peak prices.

---

## 3. Understanding of v0.1

The monolithic script [stock_prediction.py](file:///E:/STOCK/stock_prediction.py) implements the following workflow:

- **Data Download**: Uses `yfinance` to download historical daily prices for ticker `CBA.AX`.
- **Preprocessing**: Normalizes `"Close"` price inputs to the $[0, 1]$ range using scikit-learn's `MinMaxScaler`. Sliding window inputs of 60 days are constructed.
- **Train/Test Split**: Date-based sequential split. Training: `2020-01-01` to `2023-08-01`. Testing: `2023-08-02` to `2024-07-02`. Test inputs start 60 days early to avoid a start-of-testing prediction gap.
- **LSTM Architecture**: Keras `Sequential` model containing 3 stacked LSTM layers (50 units each, the first two returning sequences), each followed by a `Dropout(0.2)` layer to mitigate overfitting, ending with a single linear `Dense` node.
- **Training**: Runs for 25 epochs with a batch size of 32 using the Adam optimizer and MSE loss.
- **Prediction**: Predicts normalized next-day values, which are scaled back to dollar amounts via `scaler.inverse_transform()`.
- **Visualization**: Generates a standard line plot comparing real prices against forecasts.
- **Limitations**: Dependent on a single price column, single-step forecast, hardcoded parameters, no weight checkpointing, out-of-bound scaling issues, and prediction lag.

---

## 4. Understanding of P1

The reference implementation in [E:\STOCK\pythoncode-tutorials\machine-learning\stock-prediction](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction) provides a more professional machine learning structure:

- **Modular Files**: Decoupled into hyperparameters config ([parameters.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/parameters.py)), model helpers ([stock_prediction.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py)), training execution ([train.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/train.py)), and testing execution ([test.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/test.py)).
- **Data Loading**: Fetched via `yahoo_fin.stock_info.get_data()` and cached locally as CSVs to prevent redundant web queries.
- **Multivariate Features**: Predicts using 5 technical inputs: `["adjclose", "volume", "open", "high", "low"]`.
- **Preprocessing**: Dynamically maintains separate `MinMaxScaler` objects inside a `column_scaler` dictionary. Labels are shifted by `lookup_step` days to predict values further in the future.
- **Configurable Model Creation**: Uses a customizable neural network builder supporting arbitrary layer depths, bidirectional cells, variable dropout rates, and choice of loss/optimizer functions.
- **Training/Testing Files**: Decoupled scripts allowing independent model training and testing.
- **Model Checkpointing**: Integrates Keras callbacks (`ModelCheckpoint` to save optimal model weights to disk as `.h5` files, and `TensorBoard` to log training parameters).
- **Evaluation Metrics**: Computes directional trading accuracy, simulated buy/sell profits, and average profit per trade.

---

## 5. Comparison Between v0.1 and P1

| Feature | Baseline v0.1 (`stock_prediction.py`) | Reference Project P1 (`stock-prediction/`) |
| :--- | :--- | :--- |
| **Code Structure** | Monolithic (single file for entire process). | Modular (separated into configs, helpers, train, and test). |
| **Features Used** | Univariate (only Close price). | Multivariate (Adjusted Close, Volume, Open, High, Low). |
| **Prediction Horizon** | Next-day prediction only (`lookup_step = 1`). | Multi-step prediction capability (parameterized, defaults to 15). |
| **Preprocessing** | Single global scaler for Close column. | Column-specific dictionary-mapped scaling. |
| **Model Architecture** | Hardcoded 3-layer LSTM. | Customizable layers, bidirectional cells, and variable dropouts. |
| **Evaluation** | Graphical validation; no numerical metrics. | Numeric evaluation (Loss, MAE, Trade Accuracy, and simulated Profit). |
| **Visualization** | Custom green and black line chart. | Customized blue (actual) and red (predicted) line chart. |
| **Maintainability** | Low (requires manual code edits to change model settings). | High (hyperparameters and logic are cleanly isolated). |

---

## 6. Definition of “Better Prediction”

In quantitative stock modeling, a "better prediction" is defined by:
1. **Lower MAE and RMSE**: Minimizing the raw dollar variance between forecast prices and true prices.
2. **Visual Overlay (Reduced Lag)**: Overcoming the 1-day temporal lag where the predicted curve simply shifts the previous day's price forward.
3. **Directional Accuracy**: High directional accuracy (predicting whether tomorrow's price is higher or lower than today's) which is critical for executing profitable trades.
4. **Time-Series Generalization**: Maintaining consistent validation error across sequential chronological folds without lookahead information leaks.

---

## 7. Issues and Limitations Found

1. **v0.1 Single Feature Constraint**: v0.1 relies entirely on Close prices, ignoring other indicators like high-frequency range variations and volume.
2. **v0.1 Monolithic Script**: Makes hyperparameter tuning and model comparisons slow and error-prone.
3. **P1 Lookahead Leakage Risk**: If `SPLIT_BY_DATE` is set to `False` in [parameters.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/parameters.py#L17), data sequences are randomly split into train/test sets. This leaks future price actions into training sets, rendering test metrics artificially high and unusable for live deployment.
4. **Scale Out-of-Bounds**: Both models scale test data based on a fixed scaler fit from past training data. This causes scaling issues if the test data breaks above or below historical training limits.
5. **No External Factors**: Neither model integrates external catalysts such as macroeconomic reports, corporate earnings announcements, or news/sentiment indicators.
6. **Smoothed Outputs**: Minimizing squared errors forces the models to output mean-reverting curves, stripping out realistic market volatility.

---

## 8. Next Steps

1. Run the P1 training script ([train.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/train.py)) and then the evaluation script ([test.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/test.py)).
2. Collect and save screenshots of the predictions graph generated by v0.1 and P1.
3. Record P1 performance metrics (loss, MAE, directional accuracy, simulated trading profit).
4. Contrast the predictions, noting the impact of multivariate features and Huber Loss vs. v0.1.
5. Compile these details into the final Task C.1 PDF report.

---

## 9. Concepts Learned

### Univariate Prediction
- **Definition**: Uses only one feature (Close price) to perform forecasting.
- **Example**: Using the past 60 days of closing price data to forecast the next day's close price:
  $$Close_{[t-60:t]} \to Close_{[t+1]}$$

### Multivariate Prediction
- **Definition**: Uses multiple input features in lockstep to forecast the target variable.
- **Example**: Combining Open, High, Low, Close, and Volume indicators to forecast future adjusted close price.

### Single-step Prediction
- **Definition**: Forecasts the target variable for a single step into the future (e.g. 1 day ahead).

### Multi-step Prediction
- **Definition**: Forecasts the target variable for multiple steps into the future (e.g. $k$ days ahead, where $k > 1$).

### LSTM (Long Short-Term Memory)
- **Definition**: A type of Recurrent Neural Network (RNN) layer optimized for learning sequence patterns and long-term time-series dependencies while avoiding vanishing gradient issues.

### Why Stock Prediction Is Hard
- **Definition**: Financial market pricing is heavily influenced by non-technical external factors such as corporate news announcements, earnings releases, public sentiment (investor fear/greed), and macroeconomic conditions (interest rates, CPI, geopolitical events). Since these indicators are absent in historical numeric pricing/volume logs, models trained solely on historical data struggle to react to fundamental shifts.
