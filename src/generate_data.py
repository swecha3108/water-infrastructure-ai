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
pressure = 60 - 0.1 * demand + np.random.normal(0, 1.5, len(dates))
pressure = np.asarray(pressure, dtype=float)

# Inject leaks of different sizes, some small and hard to spot
leak = np.zeros(len(dates), dtype=int)
for start in np.random.choice(len(dates) - 100, 25, replace=False):
    duration = np.random.randint(12, 72)
    severity = np.random.uniform(0.5, 1.0)
    ramp = np.linspace(0.2, 1.0, duration)   # leak grows gradually
    leak[start:start + duration] = 1
    pressure[start:start + duration] -= severity * 4 * ramp
    demand[start:start + duration] += severity * 6 * ramp

df = pd.DataFrame({
    "timestamp": dates,
    "demand": demand,
    "pressure": pressure,
    "leak": leak,
})
df.to_csv("data/processed/water_data.csv", index=False)
print("Saved", df.shape)