# Learning Notes

This document contains key concepts and takeaways gathered during the development and evaluation of the stock price prediction model.

## Key Concepts

### 1. Univariate vs. Multivariate Prediction
- **Univariate Prediction** uses only a single feature series (e.g., historical Close prices) to predict the future values of that same variable. Example: $Close_{[t-60:t]} \to Close_{[t+1]}$.
- **Multivariate Prediction** uses multiple inputs (e.g., Open, High, Low, Close, Volume, moving averages) in lockstep to forecast the future Close price. This exposes the model to intra-day dynamics and liquidity indicators.

### 2. Single-step vs. Multi-step Forecasting
- **Single-step Forecasting** predicts the target value for a single time step in the future (e.g., the price of the stock tomorrow).
- **Multi-step Forecasting** predicts values for multiple time steps ahead (e.g., the price sequence over the next 5 days, or the price 15 days from now).

### 3. Recurrent Neural Networks & LSTMs
- **LSTM (Long Short-Term Memory)** cells are designed to model sequential or time-series data. They address the vanishing gradient problem of standard RNNs by using input, output, and forget gates to selectively retain information over long time sequences.
- Stacked LSTMs return sequences (`return_sequences=True`) to allow subsequent recurrent layers to process the sequence representations, ending with a non-sequence return layer (`return_sequences=False`) before dense regression.

### 4. Overfitting & Dropout
- Stock data is extremely noisy. Complex neural networks easily overfit to historical noise rather than learning generalizable patterns.
- **Dropout layers** randomly deactivate a percentage of neurons (e.g., 20% to 40%) at each training step to prevent co-adaptation and improve test set generalization.

### 5. Why Stock Prediction Is Hard
- Stock prices do not follow a simple closed-form mathematical curve; they represent the collective, dynamic expectations of market participants.
- External elements such as regulatory announcements, interest rate fluctuations, macroeconomic indicators (CPI, employment data), corporate earnings releases, and market news sentiment drive sudden shifts in price direction.
- Models relying strictly on historical price and volume data suffer from lag because the data points represent past history, while stock prices reflect expectations of the future.
