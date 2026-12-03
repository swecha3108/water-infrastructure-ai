import numpy as np
import pandas as pd

np.random.seed(42)

# 1 year of hourly data
dates = pd.date_range("2024-01-01", periods=24 * 365, freq="h")
hour = np.asarray(dates.hour)
day = np.asarray(dates.day_of_week)

# Daily demand pattern: morning and evening peaks, plus weekend change
demand = (
    50
    + 20 * np.sin((hour - 6) * np.pi / 12)
    + 10 * (day >= 5)
    + np.random.normal(0, 3, len(dates))
)
demand = np.asarray(demand, dtype=float)

# Pressure normally stays steady, drops when demand is high
pressure = 60 - 0.1 * demand + np.random.normal(0, 0.8, len(dates))
pressure = np.asarray(pressure, dtype=float)

# Inject leaks: pressure drops and demand rises
leak = np.zeros(len(dates), dtype=int)
for start in np.random.choice(len(dates) - 48, 12, replace=False):
    leak[start:start + 24] = 1
    pressure[start:start + 24] -= np.random.uniform(5, 10)
    demand[start:start + 24] += np.random.uniform(8, 15)

df = pd.DataFrame({
    "timestamp": dates,
    "demand": demand,
    "pressure": pressure,
    "leak": leak,
})
df.to_csv("data/processed/water_data.csv", index=False)
print("Saved", df.shape)