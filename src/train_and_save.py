import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBRegressor

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

df = pd.read_csv("data/processed/water_data.csv", parse_dates=["timestamp"])

# ---------- Leak detection ----------
d = df.copy()
d["pressure_roll_mean"] = d["pressure"].rolling(6).mean()
d["pressure_roll_std"] = d["pressure"].rolling(6).std()
d["demand_roll_mean"] = d["demand"].rolling(6).mean()
d["pressure_roll_mean_24"] = d["pressure"].rolling(24).mean()
d["demand_roll_mean_24"] = d["demand"].rolling(24).mean()
d["pressure_diff"] = d["pressure"].diff()
d["hour"] = d["timestamp"].dt.hour
d = d.dropna()

leak_features = ["demand", "pressure", "pressure_roll_mean", "pressure_roll_std",
                 "demand_roll_mean", "pressure_roll_mean_24", "demand_roll_mean_24",
                 "pressure_diff", "hour"]

split = int(len(d) * 0.8)
train, test = d.iloc[:split], d.iloc[split:].copy()

leak_model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
leak_model.fit(train[leak_features], train["leak"])
test["predicted_leak"] = leak_model.predict(test[leak_features])
joblib.dump(leak_model, "models/leak_model.joblib")

test[["timestamp", "demand", "pressure", "leak", "predicted_leak"]].to_csv(
    "data/processed/leak_predictions.csv", index=False)

# ---------- Demand forecasting ----------
f = df[df["leak"] == 0].copy()
f["hour"] = f["timestamp"].dt.hour
f["dayofweek"] = f["timestamp"].dt.day_of_week
f["lag_1"] = f["demand"].shift(1)
f["lag_24"] = f["demand"].shift(24)
f["lag_168"] = f["demand"].shift(168)
f = f.dropna()

demand_features = ["hour", "dayofweek", "lag_1", "lag_24", "lag_168"]
split = int(len(f) * 0.8)
ftrain, ftest = f.iloc[:split], f.iloc[split:].copy()

demand_model = XGBRegressor(n_estimators=300, learning_rate=0.05)
demand_model.fit(ftrain[demand_features], ftrain["demand"])
ftest["predicted_demand"] = demand_model.predict(ftest[demand_features])
joblib.dump(demand_model, "models/demand_model.joblib")

ftest[["timestamp", "demand", "predicted_demand"]].to_csv(
    "data/processed/demand_predictions.csv", index=False)

print("Saved models and prediction files.")