import pandas as pd
import streamlit as st
from sklearn.metrics import precision_score, recall_score, mean_absolute_error

st.set_page_config(page_title="Water Infrastructure Monitoring", layout="wide")
st.title("Water Infrastructure Monitoring")

df = pd.read_csv("data/processed/water_data.csv", parse_dates=["timestamp"])
leaks = pd.read_csv("data/processed/leak_predictions.csv", parse_dates=["timestamp"])
demand = pd.read_csv("data/processed/demand_predictions.csv", parse_dates=["timestamp"])

col1, col2, col3 = st.columns(3)
col1.metric("Total hours", f"{len(df):,}")
col2.metric("Leak hours", f"{int(df['leak'].sum()):,}")
col3.metric("Leak share", f"{df['leak'].mean():.1%}")

st.subheader("Demand and pressure (first 30 days)")
st.line_chart(df.set_index("timestamp")[["demand", "pressure"]].iloc[:24 * 30])

st.header("Leak detection (test period)")
c1, c2 = st.columns(2)
c1.metric("Precision", f"{precision_score(leaks['leak'], leaks['predicted_leak']):.2f}")
c2.metric("Recall", f"{recall_score(leaks['leak'], leaks['predicted_leak']):.2f}")
st.line_chart(leaks.set_index("timestamp")[["pressure"]].iloc[:24 * 30])
st.caption("Actual vs predicted leak flags (1 = leak), first 30 days of the test period")
st.line_chart(leaks.set_index("timestamp")[["leak", "predicted_leak"]].iloc[:24 * 30])

st.header("Demand forecast (test period)")
st.metric("MAE", f"{mean_absolute_error(demand['demand'], demand['predicted_demand']):.2f}")
st.line_chart(demand.set_index("timestamp")[["demand", "predicted_demand"]].iloc[:24 * 7])
st.caption("Actual vs predicted demand, first 7 days of the test period")