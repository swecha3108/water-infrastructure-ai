import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("data/processed/water_data.csv", parse_dates=["timestamp"])
df = df[df["leak"] == 0].copy()  # forecast normal demand only

df["hour"] = df["timestamp"].dt.hour
df["dayofweek"] = df["timestamp"].dt.day_of_week
df["lag_1"] = df["demand"].shift(1)
df["lag_24"] = df["demand"].shift(24)
df["lag_168"] = df["demand"].shift(168)  # same hour last week
df = df.dropna()

features = ["hour", "dayofweek", "lag_1", "lag_24", "lag_168"]
split = int(len(df) * 0.8)
train, test = df.iloc[:split], df.iloc[split:]

model = XGBRegressor(n_estimators=300, learning_rate=0.05)
model.fit(train[features], train["demand"])

pred = model.predict(test[features])
print("MAE:", mean_absolute_error(test["demand"], pred))