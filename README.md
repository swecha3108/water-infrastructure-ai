# AI-Powered Predictive Analytics and Intelligent Water Infrastructure Management
**Live demo:** https://water-infrastructure-ai.streamlit.app

A machine learning project that forecasts water demand and detects leaks
in a water distribution system, with an interactive dashboard.

> **Note:** This project uses **synthetic data** to build and demonstrate the
> full pipeline. The same code can be applied to real utility sensor data.

## Features
- **Leak detection:** Random Forest classifier using rolling pressure/demand features
- **Demand forecasting:** XGBoost regressor using lag features (1h, 24h, 1 week)
- **Dashboard:** Streamlit app to explore demand, pressure, and leak events

## Results
![Dashboard](docs/images/dashboard.png)
![Leak detection](docs/images/leak.png)
![Demand forecast](docs/images/demand.png)

| Task | Model | Metric | Result |
|---|---|---|---|
| Leak detection | Random Forest | Precision (leak class) | 0.64 |
| Leak detection | Random Forest | Recall (leak class) | 0.66 |
| Demand forecasting | XGBoost | MAE | 2.58 |

Evaluated with a time-based split (first 80% train, last 20% test).

## Project Structure