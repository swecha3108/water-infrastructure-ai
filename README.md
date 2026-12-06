# AI-Powered Predictive Analytics and Intelligent Water Infrastructure Management

**Live demo:** https://water-infrastructure-ai.streamlit.app

A machine learning project that forecasts water demand and detects leaks in a water distribution system, with an interactive dashboard.

> **Note:** This project uses synthetic data to build and demonstrate the full pipeline. The same code can be applied to real utility sensor data.

## Features

- **Leak detection:** Random Forest classifier using rolling pressure/demand features
- **Demand forecasting:** XGBoost regressor using lag features (1h, 24h, 1 week)
- **Dashboard:** Streamlit app to explore demand, pressure, leak events, and model predictions

## How it works

```mermaid
flowchart TD
  G["src/generate_data.py: synthetic demand, pressure and leak data"] --> T["src/train_and_save.py: train both models"]
  T --> M["models/: saved models"]
  T --> D["data/: datasets and prediction files"]
  M --> S["app/dashboard.py: Streamlit dashboard"]
  D --> S
```

## Results

(put your Dashboard screenshot line here)

| Task | Model | Metric | Result |
|---|---|---|---|
| Leak detection | Random Forest | Precision (leak class) | 0.64 |
| Leak detection | Random Forest | Recall (leak class) | 0.66 |
| Demand forecasting | XGBoost | MAE | 2.58 |

Evaluated with a time-based split (first 80% train, last 20% test). The dashboard shows the full year of data; model metrics use the held-out last 20%.

At these scores, roughly one in three leak alerts is a false alarm and roughly one in three leaks is missed.

## Limitations

- The data is synthetic and the leak labels come from the data generator, so the metrics show how well the model recovers simulated leaks, not how it would perform on a real network.
- Leak detection scores are modest (precision 0.64, recall 0.66) and come from one train/test split.
- The forecast has no baseline comparison yet, so the MAE of 2.58 has no reference point.

## Project Structure

```
src/        data generation and model training scripts
app/        Streamlit dashboard
data/       generated datasets and prediction files
models/     saved trained models
docs/       screenshots
notebooks/  exploration notebooks
```

## How to Run

```powershell
git clone https://github.com/swecha3108/water-infrastructure-ai.git
cd water-infrastructure-ai
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src\generate_data.py
python src\train_and_save.py
streamlit run app\dashboard.py
```

## Future Work

- Compare the forecast against a naive baseline (same hour yesterday)
- Real sensor data (e.g., BattLeDIM leak dataset)
- Isolation Forest anomaly detection
- SHAP explainability
- Network simulation with EPANET (wntr)

## License

MIT