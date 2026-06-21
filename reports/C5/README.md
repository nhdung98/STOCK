# Task C.5: Machine Learning 2 - Feature Engineering

This directory contains reports and evaluation outcomes for Task C.5.

## Summary of Task C.5
Task C.5 focuses on reducing the model's prediction lag (the "yesterday's price" output behavior) by engineering technical indicators. The model's inputs are extended to include:
- Trend indicators: Simple Moving Averages (SMA) and Exponential Moving Averages (EMA).
- Momentum indicators: Relative Strength Index (RSI), Moving Average Convergence Divergence (MACD), or stochastic oscillators.
- Volatility markers: Bollinger Bands or Average True Range (ATR).

These engineered indicators provide the LSTM layers with direct trend and momentum context, reducing standard phase lag in predictions.
