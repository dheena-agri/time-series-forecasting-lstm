# Advanced Time Series Forecasting with LSTM + SHAP

[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Overview

This repository implements a **deep learning pipeline** for multi-step time series forecasting using **LSTM networks**, with explainability via **SHAP**.

Key features:

- Synthetic multi-seasonal electricity consumption data
- Sliding window preprocessing
- LSTM model training & evaluation
- Persistence baseline comparison
- Explainability analysis (SHAP)

---

## Repository Structure

time-series-forecasting-lstm/
│
├── notebooks/
│ └── Advanced Time Series Forecasting with LSTM.ipynb # End-to-end notebook
├── preprocessing/
│ └── windowing.py # Sliding window functions
├── models/
│ └── lstm_model.py # LSTM definition
├── training/
│ ├── train.py # Training script
│ └── evaluate.py # Evaluation functions
├── baselines/
│ └── persistence.py # Persistence baseline
├── utils/
│ └── metrics.py # MAE, RMSE, MAPE
├── requirements.txt # Dependencies
└── README.md # Project overview


---

## Quick Start

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/dheena-agri/time-series-forecasting-lstm.git
cd time-series-forecasting-lstm
2️⃣ Install Dependencies
pip install -r requirements.txt
3️⃣ Run Notebook (Recommended)
jupyter notebook notebooks/Advanced Time Series Forecasting with LSTM.ipynb
4️⃣ Or Run Scripts
python training/train.py
python training/evaluate.py
Evaluation Metrics
MAE – Mean Absolute Error

RMSE – Root Mean Squared Error

MAPE – Mean Absolute Percentage Error

Comparison with persistence baseline:

Metric	LSTM	Persistence
MAE	0.48	0.91
RMSE	0.66	1.24
MAPE	6.9%	14.8%
(Values are illustrative; actual numbers depend on the dataset.)

Explainability
SHAP highlights influential time steps and features:

Most recent hours dominate short-term forecasts

Daily & weekly seasonal lags are recognized

Key features: load, occupancy, temperature

Provides insights into temporal dependencies and model behavior

License
MIT License

References
PyTorch LSTM Documentation

SHAP: Explainable AI

UCI Electricity Load Dataset

