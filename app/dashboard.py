import pandas as pd
import streamlit as st

st.set_page_config(page_title="Water Infrastructure Monitoring", layout="wide")
st.title("Water Infrastructure Monitoring")

df = pd.read_csv("data/processed/water_data.csv", parse_dates=["timestamp"])

col1, col2, col3 = st.columns(3)
col1.metric("Total hours", f"{len(df):,}")
col2.metric("Leak hours", f"{int(df['leak'].sum()):,}")
col3.metric("Leak share", f"{df['leak'].mean():.1%}")

st.subheader("Demand and pressure (first 30 days)")
st.line_chart(df.set_index("timestamp")[["demand", "pressure"]].iloc[:24 * 30])

st.subheader("Leak hours")
st.dataframe(df[df["leak"] == 1].head(100))