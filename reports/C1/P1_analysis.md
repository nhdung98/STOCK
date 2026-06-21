# Stock Prediction Reference Project Analysis (P1)

This document provides a comprehensive analysis of the reference stock prediction project located in [E:\STOCK\pythoncode-tutorials\machine-learning\stock-prediction](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction). This analysis refers to the project files in that directory as **P1** and contrasts them with the standalone baseline file **v0.1** ([E:\STOCK\stock_prediction.py](file:///E:/STOCK/stock_prediction.py)).

---

## Main Python Files & Purpose of Each File

The reference project is organized modularly, separating hyperparameters, utilities, training, and testing:

1. [parameters.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/parameters.py):
   - **Purpose**: Serves as the centralized configuration module. It defines all parameters, directories, and names for datasets, training settings, model architecture variables, and hyperparameters.
2. [stock_prediction.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py):
   - **Purpose**: Contains the core helper functions. It includes a custom data load/preprocessing pipeline (`load_data`), a dynamic network constructor (`create_model`), and synchronization helpers (`shuffle_in_unison`).
3. [train.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/train.py):
   - **Purpose**: Implements the training script. It initializes directories, loads datasets, builds the model according to [parameters.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/parameters.py), registers callback checkpoints, and trains the neural network.
4. [test.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/test.py):
   - **Purpose**: Handles model evaluation and inference. It loads the optimal trained model weights, runs predictions on the test dataset, computes financial indicators (buy/sell simulation and accuracy scores), and visualizes the results.

---

## How Data is Downloaded

- The download process is implemented in the `load_data` function inside [stock_prediction.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L42-L50).
- **Library Used**: `yahoo_fin` (specifically `yahoo_fin.stock_info`, imported on [line 6](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L6)).
- **Ticker Symbol**: The default stock ticker is configured as `"AMZN"` (Amazon.com, Inc. on NASDAQ) in [parameters.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/parameters.py#L49).
- **Process**:
  - The script checks if `ticker` is a string. If so, it downloads the daily data using `si.get_data(ticker)` ([line 45](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L45)).
  - If a `pandas.DataFrame` is passed directly, it uses the dataframe to avoid redownloading.
  - When running [train.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/train.py#L25), the downloaded dataset is saved as a local CSV file inside the `data` folder (e.g. `data/AMZN_YYYY-MM-DD.csv`) to enable local reuse.

---

## Input Features

Unlike the baseline code which relies on a single univariate price feature, P1 utilizes a **multivariate** set of inputs. The default features are defined in [parameters.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/parameters.py#L22):
- `FEATURE_COLUMNS = ["adjclose", "volume", "open", "high", "low"]`

This gives the model broader context regarding intra-day trading price extremes, starting levels, and market volume/liquidity metrics.

---

## Preprocessing Pipeline

Data preparation is handled within `load_data` in [stock_prediction.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L27):

1. **Column-wise Scaling** ([lines 65–74](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L65-L74)):
   - If `scale=True`, each column in the feature list is scaled to $[0, 1]$ independently using scikit-learn's `MinMaxScaler`. 
   - A dictionary `column_scaler` is built to associate each feature with its respective scaler instance, which is returned in the result dictionary to facilitate proper inverse transforming later.
2. **Label Shifting** ([line 77](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L77)):
   - The target label `future` is calculated by shifting the adjusted close price (`'adjclose'`) backwards by a defined `lookup_step` (e.g., 15 days): `df['future'] = df['adjclose'].shift(-lookup_step)`. This structures the model to predict the price 15 days in the future, rather than just the next day.
3. **Sequence Structuring** ([lines 86–93](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L86-L93)):
   - A `deque` with `maxlen=n_steps` (default 50) slides over the dataframe. Sequences of length 50 are added as training features `X`, and the corresponding `future` price is added as label `y`.
   - The final window of size `n_steps + lookup_step` (e.g., $50 + 15 = 65$) is isolated as `last_sequence` to serve as the input for out-of-sample future predictions.
4. **Data Partitioning & Shuffling** ([lines 112–126](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L112-L126)):
   - **Chronological Split** (`split_by_date=True`): The training set takes the first $(1 - \text{test\_size})$ (e.g. 80%) of the timeline, and the test set takes the final test ratio (e.g. 20%). If `shuffle=True`, both sets are shuffled internally using `shuffle_in_unison` to break serial correlation while maintaining feature-label alignment.
   - **Random Split** (`split_by_date=False`): Scikit-learn's `train_test_split` randomly distributes sequences throughout the entire dataset into train/test groups.

---

## Model Architecture

Constructed in `create_model` in [stock_prediction.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/stock_prediction.py#L141-L167):

- **Sequential Base**: Uses Keras `Sequential` to stack layers.
- **Dynamic RNN Layer Wrapping**:
  - Adds `n_layers` recurrent layers (the cell type is parameterized via `cell`, defaulting to `LSTM`).
  - The first layer defines the `batch_input_shape` of `(None, sequence_length, n_features)` and uses `return_sequences=True`.
  - Intermediate layers are added with `return_sequences=True`.
  - The final recurrent layer uses `return_sequences=False`.
  - **Bidirectional Wrapper**: If `bidirectional=True`, layers are wrapped with Keras `Bidirectional()` wrapper.
- **Dropout Layers**: A `Dropout` layer (rate is configured in [parameters.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/parameters.py#L34), defaulting to 0.4) is added after every recurrent layer to prevent overfitting.
- **Dense Output**: A final `Dense(1)` layer with a linear activation function outputs the predicted scalar price.
- **Compilation**: Compiled with a configurable loss (defaults to `huber_loss`), Mean Absolute Error (`mean_absolute_error`) as metric, and an optimizer (defaults to `'adam'`).

---

## Training Process

The training script is implemented in [train.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/train.py):

- **Callback Logging & Model Checkpointing** ([lines 31–33](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/train.py#L31-L33)):
  - **`ModelCheckpoint`**: Configured to save only the best model weights (`save_best_only=True`, `save_weights_only=True`) inside the `results/` folder as a `.h5` file. This preserves the optimal state of the weights based on validation loss.
  - **`TensorBoard`**: Generates logs inside `logs/` for monitoring metrics and weights during training.
- **Execution**:
  - Model fits using `model.fit()` on training sequences for a high epoch limit (`EPOCHS = 500`) and batch size of 64 ([lines 36–41](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/train.py#L36-L41)).
  - Validation data is passed as the test partition `(data["X_test"], data["y_test"])`.

---

## Testing & Prediction Process

The evaluation logic is implemented in [test.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/test.py):

1. **Load Weights**:
   - Reconstructs the model configuration and loads the best weights from the checkpoint file (`results/{model_name}.h5`) using `model.load_weights()`.
2. **Inference & Metric Generation**:
   - Run predictions using `model.predict(X_test)` and re-scale using `column_scaler["adjclose"].inverse_transform()`.
   - The metrics calculated are:
     - **Loss** & **MAE** (in dollar terms).
     - **Accuracy Score**: Calculated as the ratio of profitable trades to total trades ([line 107](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/test.py#L107)).
     - **Trading Profit**: Simulates a basic trading strategy where a buy is initiated if the predicted future price is higher than the current price (profit is `true_future - current`), and a short-sell is initiated if the predicted price is lower (profit is `current - true_future`).
3. **Out-of-sample Forecast**:
   - Extracts the last sequence of size `N_STEPS` from `data["last_sequence"]` and inputs it to forecast the price `LOOKUP_STEP` days into the future.

---

## Visualization

- **Plotting Function**: Implemented in `plot_graph` in [test.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/test.py#L9-L19).
- **Line Meanings**:
  - **Actual Price** (Blue, `c='b'`): Represents the real adjusted closing prices of the stock (`true_adjclose_{LOOKUP_STEP}`) shifted by the lookup step.
  - **Predicted Price** (Red, `c='r'`): Represents the model's predicted future adjusted closing prices (`adjclose_{LOOKUP_STEP}`).
- **X and Y Axes**: The X-axis represents time in days, and the Y-axis represents the share price in dollars.

---

## Differences from E:\STOCK\stock_prediction.py (v0.1)

| Feature | Baseline v0.1 (`stock_prediction.py`) | Reference Project P1 (`stock-prediction/`) |
| :--- | :--- | :--- |
| **Input Features** | Univariate (only Close price). | Multivariate (Adjusted Close, Open, High, Low, Volume). |
| **Prediction Target** | Single-step (next day closing price, `lookup_step = 1`). | Multi-step / Custom Lookup (e.g. 15 days ahead). |
| **Normalization** | Single global scaler applied to the Close column. | Column-specific scalers maintained in a dictionary. |
| **Model Persistence** | No save/load capability. Trained from scratch every run. | Checkpoints model weights, saves best run as `.h5`, and loads them. |
| **Model Structure** | Hardcoded 3-layer LSTM with 50 units. | Dynamic, parametric wrapper supporting custom layer sizes, GRU/LSTMs, and Bidirectional cells. |
| **Loss Function** | Hardcoded to Mean Squared Error (`mse`). | Parameterized, defaulting to `huber_loss` for outlier resilience. |
| **Validation & Metrics** | Plots test dataset curves; no text evaluation. | Computes financial metrics: accuracy score, total buy/sell profits, and average profit per trade. |
| **Code Structure** | Monolithic (data load, model compile, training, testing, and plotting are in one script). | Modular (distinct settings, utilities, training, and testing scripts). |

---

## Why P1 is Better Structured than v0.1

1. **Separation of Concerns (Modular Architecture)**:
   - Separating configuration parameters (`parameters.py`), utilities (`stock_prediction.py`), training (`train.py`), and evaluation (`test.py`) prevents monolithic file bloat and enables parallel development or clean tuning.
2. **Model Persistence (Weights Checkpointing)**:
   - Financial models can require massive compute. Saving the optimal weights via Keras `ModelCheckpoint` allows users to reload, run evaluations, or perform inference instantly without retraining.
3. **Advanced Performance Tracking**:
   - Evaluating accuracy based on trading strategy profitability and buy/sell profit calculations represents a realistic evaluation metric for stock market tasks, which is far more actionable than raw validation MSE.
4. **Huber Loss Optimization**:
   - Using Huber loss is theoretically superior for noisy stock datasets because it is less sensitive to extreme spikes/outliers in price action than Mean Squared Error.

---

## Limitations of P1

1. **Lookahead Bias / Future Data Leakage**:
   - By default, [parameters.py](file:///E:/STOCK/pythoncode-tutorials/machine-learning/stock-prediction/parameters.py#L17) sets `SPLIT_BY_DATE = False`. This splits the dataset randomly. In a time series, this causes severe data leakage (information from tomorrow is used to train on yesterday's sequences), leading to high training validation metrics that are impossible to replicate in live trading.
2. **Scale Out-of-bounds Issue**:
   - Scaling is calculated once on the training dataset. If test prices or volume levels exceed the historical training range, values will be scaled outside the standard $[0, 1]$ range, leading to unreliable LSTM outputs.
3. **Arbitrary Test Shuffling**:
   - If `shuffle=True`, test elements are shuffled in unison. This disrupts chronological plotting and continuous evaluation of time-series trends unless sorted.
4. **No Advanced Feature Extraction**:
   - While multivariate features are added (Open, High, Low, Volume), P1 does not engineer derived technical indicators (such as SMA, EMA, MACD, or RSI) which are essential indicators of price trends.
5. **No External Factors**:
   - The model remains strictly numeric and technical, failing to capture news indicators, earnings estimates, or general sector market sentiment.
