# Glossary of Terms

Here is a collection of key financial and machine learning terms used in the project:

### Time-Series & Finance Terms
- **Adjusted Close (Adj Close)**: The closing price of a stock adjusted for corporate actions such as stock splits, dividends, and rights offerings. It is the standard metric used in financial modeling.
- **Lookback Window (Sequence Length)**: The number of historical sequential days (e.g., 60 days) that the model looks back on to generate a prediction.
- **Lookup Step (Prediction Horizon)**: The number of days into the future that the model is predicting (e.g., 1 day ahead, 15 days ahead).
- **Univariate Time-Series**: A time-series containing observations of only a single variable over time.
- **Multivariate Time-Series**: A time-series containing observations of multiple variable values at each time step (e.g., price, volume, and open interest together).
- **Out-of-Sample Forecasting**: Generating predictions for data points that were completely withheld during model training and evaluation (i.e. real future predictions).

### Machine Learning & Optimization Terms
- **LSTM (Long Short-Term Memory)**: A specialized recurrent neural network (RNN) block containing memory cells and gating mechanisms to capture temporal patterns without vanishing gradient problems.
- **Epoch**: One complete pass of the training dataset through the neural network.
- **Batch Size**: The number of training samples processed in one step before the model parameters are updated.
- **Loss Function**: A mathematical method that evaluates how well the algorithm models the dataset.
- **MSE (Mean Squared Error)**: A loss function that calculates the average squared differences between predicted and actual values. Sensitive to outliers.
- **Huber Loss**: A robust loss function that acts like MSE for small errors and like MAE (Mean Absolute Error) for large errors, making it resilient to outliers and large sudden price changes.
- **Adam Optimizer**: An optimization algorithm that uses adaptive learning rates for individual parameters.
- **Model Checkpointing**: A process that saves the weights of the neural network during training, enabling the recovery of the best performing model based on validation metrics.
- **Overfitting**: A modeling error where a neural network learns the noise in the training set so well that it fails to generalize to unseen test data.
- **Data Leakage (Lookahead Bias)**: An error where information from the future test set accidentally feeds into the training process (e.g., through random splits or global scalers), producing artificially high evaluation scores.
