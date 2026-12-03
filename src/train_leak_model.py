import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

df = pd.read_csv("data/processed/water_data.csv", parse_dates=["timestamp"])

# Features: rolling statistics catch sudden changes
df["pressure_roll_mean"] = df["pressure"].rolling(6).mean()
df["pressure_roll_std"] = df["pressure"].rolling(6).std()
df["demand_roll_mean"] = df["demand"].rolling(6).mean()
df["pressure_roll_mean_24"] = df["pressure"].rolling(24).mean()
df["demand_roll_mean_24"] = df["demand"].rolling(24).mean()
df["pressure_diff"] = df["pressure"].diff()
df["hour"] = df["timestamp"].dt.hour

features = ["demand", "pressure", "pressure_roll_mean", "pressure_roll_std",
            "demand_roll_mean", "pressure_roll_mean_24", "demand_roll_mean_24",
            "pressure_diff", "hour"]

# Time-based split: train on first 80%, test on last 20%
split = int(len(df) * 0.8)
train, test = df.iloc[:split], df.iloc[split:]

print("Leak hours in train:", train["leak"].sum())
print("Leak hours in test:", test["leak"].sum())

model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
model.fit(train[features], train["leak"])

print(classification_report(test["leak"], model.predict(test[features])))