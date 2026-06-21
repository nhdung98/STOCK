# Project Roadmap

This roadmap details the sequential tasks (C.1 to C.7) for option C of the COS30018 stock prediction assignment.

---

## Task Roadmap

### Task C.1: Setup
- **Objective**: Establish the Python 3.11.9 virtual environment and resolve package compatibility issues. Execute the baseline univariate model (v0.1) and perform a technical analysis of both v0.1 and the reference modular project (P1).

### Task C.2: Data Processing 1
- **Objective**: Enhance the features by moving beyond the simple Close price. Implement alternative pricing metrics, such as the mid-point of Open and Close prices, Open/High/Low/Close combinations, and High-Low boundaries, to capture intra-day fluctuations.

### Task C.3: Data Processing 2
- **Objective**: Configure a customizable forecasting window. Implement parameters to dynamically vary the lookback sequence length (`N_STEPS`) and multi-step prediction lookup horizon (`LOOKUP_STEP`) to forecast stock prices multiple days into the future.

### Task C.4: Machine Learning 1
- **Objective**: Improve dataset partitioning and scaling safety. Enforce chronological sequential train/test splitting to eliminate future-date leakage. Implement window-based or rolling data scaling to resolve out-of-bound scaling issues on test sets.

### Task C.5: Machine Learning 2
- **Objective**: Perform technical feature engineering. Calculate and feed derived technical indicators (such as SMA, EMA, MACD, RSI, and Bollinger Bands) into the LSTM model to give it structural trend context and reduce predictions phase lag.

### Task C.6: Machine Learning 3
- **Objective**: Add model serialization mechanisms. Implement Keras weight checkpointing and load routines to save the best model iteration on disk (e.g. `.keras` or `.h5` files) and retrieve them instantly for inference, avoiding redundant training.

### Task C.7: Sentiment Extension
- **Objective**: Integrate market sentiment datasets. Scrape and process financial news or social media text streams to extract sentiment scores using NLP tools. Fuse these scores into a multi-input LSTM network, and explore hybrid deep learning structures like CNN-LSTMs.
