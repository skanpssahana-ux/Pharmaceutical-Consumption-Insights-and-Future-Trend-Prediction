import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose

st.set_page_config(
    page_title="Pharmaceutical Consumption Insights & Future Trend Prediction",
    layout="wide"
)

st.title("💊 Pharmaceutical Consumption Insights & Future Trend Prediction")
st.caption("Monthly demand diagnostics, seasonal patterns, multi-model forecasting, and stock planning")


# ---------------------------------------------------------
# 1. DATA LOADING (AUTO-LOAD FROM GITHUB REPO + OPTIONAL UPLOAD)
# ---------------------------------------------------------
def find_default_csv(preferred_name="salesmonthly.csv"):
    candidates = [
        preferred_name,
        os.path.join("data", preferred_name),
        os.path.join("dataset", preferred_name),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path

    # Fallback: pick first .csv file in current folder if salesmonthly.csv is named slightly differently
    csv_files = [f for f in os.listdir(".") if f.lower().endswith(".csv")]
    return csv_files[0] if csv_files else None


@st.cache_data
def load_and_prepare_data(uploaded_file, resolved_path):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        source_label = f"Uploaded File: {uploaded_file.name}"
    elif resolved_path is not None:
        df = pd.read_csv(resolved_path)
        source_label = f"GitHub Repo File: {resolved_path}"
    else:
        raise FileNotFoundError(
            "GitHub repository-la 'salesmonthly.csv' kidaikkala. Repo root folder-la 'salesmonthly.csv' upload pannunga."
        )

    df.columns = [c.strip() for c in df.columns]
    lower_cols = {c.lower(): c for c in df.columns}

    # Case A: Long format (Date / Datum, Category / Drug, Sales / Quantity)
    if {"category", "sales"}.issubset(lower_cols.keys()) or {"drug", "quantity"}.issubset(lower_cols.keys()):
        date_col = lower_cols.get("datum") or lower_cols.get("date") or df.columns[0]
        cat_col = lower_cols.get("category") or lower_cols.get("drug")
        val_col = lower_cols.get("sales") or lower_cols.get("quantity")
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col)
        pivoted = df.pivot_table(index=date_col, columns=cat_col, values=val_col, aggfunc="sum", fill_value=0)
        pivoted.index = pd.to_datetime(pivoted.index)
        return pivoted.asfreq("MS").ffill().fillna(0), source_label

    # Case B: Wide format (Datum / Date column + numeric medicine category columns)
    date_candidates = [c for c in df.columns if c.lower() in ["datum", "date", "month", "timestamp"]]
    date_col = date_candidates[0] if date_candidates else df.columns[0]

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).set_index(date_col)

    num_df = df.select_dtypes(include=[np.number]).copy()
    for col in df.columns:
        if col not in num_df.columns:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() > len(df) * 0.5:
                num_df[col] = converted

    num_df.index = pd.to_datetime(num_df.index)
    num_df = num_df.asfreq("MS").interpolate(method="linear").fillna(0)
    num_df = num_df.clip(lower=0)
    return num_df, source_label


st.sidebar.header("📂 Data & Forecast Controls")
default_csv_path = find_default_csv("salesmonthly.csv")
uploaded_file = st.sidebar.file_uploader("Optional: Override with another CSV", type=["csv"])

try:
    data, data_source = load_and_prepare_data(uploaded_file, default_csv_path)
    st.sidebar.success(f"✅ Loaded from: `{data_source}`")
except Exception as e:
    st.error(f"Dataset load panradhula issue: {e}")
    st.stop()
