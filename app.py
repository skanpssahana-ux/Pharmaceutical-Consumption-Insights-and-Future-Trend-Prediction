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
# 1. SAMPLE FALLBACK DATA (IF FILE IS ALL ZEROS / MISSING)
# ---------------------------------------------------------
@st.cache_data
def generate_sample_pharma_data(months=72):
    rng = np.random.default_rng(42)
    dates = pd.date_range(start="2020-01-01", periods=months, freq="MS")
    t = np.arange(months)
    m = dates.month

    winter_wave = 1.0 + 0.25 * np.cos(2 * np.pi * (m - 12) / 12)
    trend = 1.0 + 0.004 * t

    base_profiles = {
        "M01AB": (340.0, 25.0),
        "M01AE": (580.0, 45.0),
        "N02BA": (300.0, 20.0),
        "N02BE": (1520.0, 120.0),
        "N05B": (710.0, 40.0),
        "N05C": (195.0, 18.0),
        "R03": (520.0, 55.0),
        "R06": (390.0, 35.0),
    }

    df_sample = pd.DataFrame(index=dates)
    for col, (base, sigma) in base_profiles.items():
        noise = rng.normal(0, sigma, size=months)
        vals = base * trend * winter_wave + noise
        df_sample[col] = np.clip(np.round(vals, 1), a_min=10.0, a_max=None)

    return df_sample


# ---------------------------------------------------------
# 2. DATA LOADING (CSV & XLSX) & SMART CLEANING
# ---------------------------------------------------------
def find_default_dataset():
    candidates = [
        "pharma_sales_2020_2025.xlsx",
        "pharma_sales_2020_2025.csv",
        "salesmonthly.csv",
        os.path.join("data", "pharma_sales_2020_2025.xlsx"),
        os.path.join("data", "pharma_sales_2020_2025.csv"),
        os.path.join("data", "salesmonthly.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path

    data_files = [
        f for f in os.listdir(".")
        if f.lower().endswith((".csv", ".xlsx", ".xls"))
    ]
    return data_files[0] if data_files else None


def smart_read_table(source):
    name = getattr(source, "name", None) or (source if isinstance(source, str) else "")
    lower_name = str(name).lower()

    if lower_name.endswith((".xlsx", ".xls")):
        xls = pd.ExcelFile(source)
        target_sheet = "Monthly_Sales_Data" if "Monthly_Sales_Data" in xls.sheet_names else xls.sheet_names[0]
        return pd.read_excel(xls, sheet_name=target_sheet)

    try:
        df = pd.read_csv(source, sep=None, engine="python")
    except Exception:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source)

    if len(df.columns) == 1 and ";" in str(df.columns[0]):
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source, sep=";")
    return df


def parse_dates_flexible(col_series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(col_series, errors="coerce")
    if parsed.notna().sum() < len(col_series) * 0.5:
        parsed_dayfirst = pd.to_datetime(col_series, dayfirst=True, errors="coerce")
        if parsed_dayfirst.notna().sum() > parsed.notna().sum():
            parsed = parsed_dayfirst
    return parsed


def clean_numeric_column(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


@st.cache_data
def load_and_prepare_data(uploaded_file, resolved_path, use_sample_if_empty=True):
    df = None
    source_label = "Sample Pharma Dataset"

    if uploaded_file is not None:
        df = smart_read_table(uploaded_file)
        source_label = f"Uploaded File: {uploaded_file.name}"
    elif resolved_path is not None:
        df = smart_read_table(resolved_path)
        source_label = f"Repo File: {resolved_path}"

    if df is not None and not df.empty:
        df.columns = [str(c).strip() for c in df.columns]
        lower_cols = {c.lower(): c for c in df.columns}

        # Case A: Long format
        if {"category", "sales"}.issubset(lower_cols.keys()) or {"drug", "quantity"}.issubset(lower_cols.keys()):
            date_col = lower_cols.get("datum") or lower_cols.get("date") or df.columns[0]
            cat_col = lower_cols.get("category") or lower_cols.get("drug")
            val_col = lower_cols.get("sales") or lower_cols.get("quantity")
            df[date_col] = parse_dates_flexible(df[date_col])
            df[val_col] = clean_numeric_column(df[val_col]).fillna(0)
            df = df.dropna(subset=[date_col]).sort_values(date_col)
            pivoted = df.pivot_table(index=date_col, columns=cat_col, values=val_col, aggfunc="sum", fill_value=0)
            pivoted.index = pd.to_datetime(pivoted.index)
            num_df = pivoted.asfreq("MS").ffill().fillna(0).clip(lower=0)
        else:
            # Case B: Wide format (e.g. datum + ATC columns + optional Monthly_Total & Total row)
            date_candidates = [c for c in df.columns if c.lower() in ["datum", "date", "month", "timestamp"]]
            date_col = date_candidates[0] if date_candidates else df.columns[0]
            other_cols = [
                c for c in df.columns
                if c != date_col and c.lower() not in ["monthly_total", "total"]
            ]

            parsed_dates = parse_dates_flexible(df[date_col])
            if parsed_dates.notna().sum() >= 2:
                df = df.copy()
                df["_dt"] = parsed_dates
                df = df.dropna(subset=["_dt"]).sort_values("_dt").set_index("_dt")
            else:
                df = df.copy()
                df.index = pd.date_range(start="2020-01-01", periods=len(df), freq="MS")

            num_df = pd.DataFrame(index=df.index)
            for col in other_cols:
                converted = clean_numeric_column(df[col])
                if converted.notna().sum() > 0:
                    num_df[col] = converted.fillna(0)

            num_df.index = pd.to_datetime(num_df.index)
            if len(num_df) > 1:
                num_df = num_df.asfreq("MS").interpolate(method="linear").fillna(0)
            else:
                num_df = num_df.fillna(0)
            num_df = num_df.clip(lower=0)

        if not num_df.empty and len(num_df.columns) > 0 and num_df.sum().sum() > 0:
            return num_df, source_label, False

    if use_sample_if_empty:
        return generate_sample_pharma_data(72), "Built-in Pharma Consumption Dataset (Demo Mode)", True

    raise ValueError("Valid non-zero dataset kidaikkala.")


atc_names = {
    "M01AB": "M01AB (Anti-inflam)",
    "M01AE": "M01AE (Ibuprofen)",
    "N02BA": "N02BA (Salicylic)",
    "N02BE": "N02BE (Paracetamol)",
    "N05B": "N05B (Anxiolytic)",
    "N05C": "N05C (Hypnotic)",
    "R03": "R03 (Asthma/COPD)",
    "R06": "R06 (Antihistamine)",
}

st.sidebar.header("📂 Data & Forecast Controls")
default_file_path = find_default_dataset()
uploaded_file = st.sidebar.file_uploader("Upload / Override CSV or Excel", type=["csv", "xlsx", "xls"])

data, data_source, used_fallback = load_and_prepare_data(uploaded_file, default_file_path, use_sample_if_empty=True)
st.sidebar.success(f"✅ Active Data: `{data_source}` ({len(data)} rows, {len(data.columns)} cols)")

categories = list(data.columns)
default_idx = categories.index("N02BE") if "N02BE" in categories else 0
selected_cat = st.sidebar.selectbox(
    "Select Medicine Category",
    categories,
    index=default_idx,
    format_func=lambda c: atc_names.get(c, str(c))
)
horizon_months = st.sidebar.slider("Forecast Horizon (Months)", min_value=1, max_value=12, value=6)

st.sidebar.subheader("🎛️ What-If Stock Simulator")
surge_pct = st.sidebar.slider("Expected Demand Surge (%)", min_value=-20, max_value=60, value=10, step=5)
safety_buffer_pct = st.sidebar.slider("Safety Stock Buffer (%)", min_value=5, max_value=40, value=15, step=5)
lead_time_months = st.sidebar.slider("Supplier Lead Time (Months)", min_value=1, max_value=3, value=1)


# ---------------------------------------------------------
# 3. FEATURE ENGINEERING & MULTI-MODEL FORECASTING
# ---------------------------------------------------------
def create_lag_features(series: pd.Series, lags=4):
    feat_df = pd.DataFrame({"y": series})
    for i in range(1, lags + 1):
        feat_df[f"lag_{i}"] = series.shift(i)
    feat_df["roll_mean_3"] = series.shift(1).rolling(3, min_periods=1).mean()
    feat_df["roll_std_3"] = series.shift(1).rolling(3, min_periods=1).std().fillna(0)
    feat_df["month"] = feat_df.index.month
    feat_df["sin_month"] = np.sin(2 * np.pi * feat_df["month"] / 12)
    feat_df["cos_month"] = np.cos(2 * np.pi * feat_df["month"] / 12)
    return feat_df.dropna()


@st.cache_data
def train_and_forecast(series: pd.Series, steps: int):
    lags = min(4, max(1, len(series) // 3))
    feat_df = create_lag_features(series, lags=lags)

    future_dates = pd.date_range(
        start=series.index[-1] + pd.offsets.MonthBegin(1),
        periods=steps,
        freq="MS"
    )

    if len(feat_df) < 3:
        base_val = float(max(0.0, series.iloc[-1]))
        forecast_df = pd.DataFrame({"Month": future_dates, "Base_Forecast": [base_val] * steps}).set_index("Month")
        metrics = {
            "Random Forest": {"RMSE": 0.0, "MAE": 0.0},
            "Gradient Boosting": {"RMSE": 0.0, "MAE": 0.0},
        }
        return metrics, "Baseline", forecast_df

    X = feat_df.drop(columns=["y"])
    y = feat_df["y"]

    test_size = max(1, min(6, len(feat_df) // 4))
    if len(feat_df) <= test_size + 1:
        test_size = 1

    X_train, X_test = X.iloc[:-test_size], X.iloc[-test_size:]
    y_train, y_test = y.iloc[:-test_size], y.iloc[-test_size:]

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=120, learning_rate=0.05, random_state=42),
    }

    metrics = {}
    fitted_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds_test = np.clip(model.predict(X_test), a_min=0, a_max=None)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds_test)))
        mae = float(mean_absolute_error(y_test, preds_test))
        metrics[name] = {"RMSE": rmse, "MAE": mae}
        fitted_models[name] = model

    best_name = min(metrics, key=lambda k: metrics[k]["RMSE"])
    best_model = fitted_models[best_name]
    best_model.fit(X, y)

    history = series.copy()
    future_preds = []

    for dt in future_dates:
        row = {}
        for i in range(1, lags + 1):
            row[f"lag_{i}"] = float(history.iloc[-min(i, len(history))])
        row["roll_mean_3"] = float(history.iloc[-3:].mean())
        row["roll_std_3"] = float(history.iloc[-3:].std()) if len(history) >= 2 else 0.0
        row["month"] = dt.month
        row["sin_month"] = float(np.sin(2 * np.pi * dt.month / 12))
        row["cos_month"] = float(np.cos(2 * np.pi * dt.month / 12))

        X_next = pd.DataFrame([row])[X.columns].fillna(0)
        pred_val = float(np.clip(best_model.predict(X_next)[0], a_min=0, a_max=None))
        future_preds.append(pred_val)
        history = pd.concat([history, pd.Series([pred_val], index=[dt])])

    forecast_df = pd.DataFrame({
        "Month": future_dates,
        "Base_Forecast": future_preds
    }).set_index("Month")

    return metrics, best_name, forecast_df


cat_series = data[selected_cat]
metrics, best_model_name, forecast_df = train_and_forecast(cat_series, horizon_months)

forecast_df["Adjusted_Demand"] = forecast_df["Base_Forecast"] * (1 + surge_pct / 100.0)
forecast_df["Safety_Stock"] = forecast_df["Adjusted_Demand"] * (safety_buffer_pct / 100.0)
forecast_df["Recommended_Order_Qty"] = np.ceil(
    (forecast_df["Adjusted_Demand"] * lead_time_months) + forecast_df["Safety_Stock"]
)

avg_hist = cat_series.mean()
conditions = [
    forecast_df["Adjusted_Demand"] >= avg_hist * 1.15,
    forecast_df["Adjusted_Demand"] <= avg_hist * 0.85,
]
choices = ["🔴 High Demand Alert", "🟢 Low Demand"]
forecast_df["Stock_Status"] = np.select(conditions, choices, default="🟡 Normal Demand")


# ---------------------------------------------------------
# 4. ACTIONABLE INSIGHTS ENGINE
# ---------------------------------------------------------
selected_label = atc_names.get(selected_cat, str(selected_cat))
total_all = data.sum().sum()
cat_totals = data.sum().sort_values(ascending=False)
pareto_share = (cat_totals.loc[selected_cat] / total_all * 100) if total_all > 0 else 0.0

monthly_avg_by_month = cat_series.groupby(cat_series.index.month).mean()
peak_month_num = int(monthly_avg_by_month.idxmax())
peak_month_name = pd.to_datetime(f"2026-{peak_month_num:02d}-01").strftime("%B")
peak_ratio_pct = ((monthly_avg_by_month.max() - cat_series.mean()) / max(cat_series.mean(), 1e-6)) * 100

cv_pct = (cat_series.std() / max(cat_series.mean(), 1e-6)) * 100 if len(cat_series) > 1 else 0.0
next_month_order = int(forecast_df["Recommended_Order_Qty"].iloc[0])

st.subheader("💡 Automated Consumption & Trend Insights")
col_i1, col_i2, col_i3, col_i4 = st.columns(4)
col_i1.metric("Total Volume Share", f"{pareto_share:.1f}%")
col_i2.metric("Peak Season Month", f"{peak_month_name}", f"{peak_ratio_pct:+.1f}% vs avg")
col_i3.metric("Demand Volatility (CV)", f"{cv_pct:.1f}%")
col_i4.metric("Next Month Order Qty", f"{next_month_order:,}", f"Best: {best_model_name}")

st.info(
    f"**Actionable Takeaways for `{selected_label}`:**\n"
    f"- **Volume Impact:** Contributes **{pareto_share:.1f}%** of overall pharmaceutical consumption.\n"
    f"- **Seasonal Pattern:** Peaks around **{peak_month_name}** ({peak_ratio_pct:+.1f}% relative to overall average); plan stock ahead of peak.\n"
    f"- **Volatility & Risk:** Coefficient of variation is **{cv_pct:.1f}%** — with a **{surge_pct}%** surge and **{safety_buffer_pct}%** buffer, next month's suggested order is **{next_month_order:,}** units."
)


# ---------------------------------------------------------
# 5. TABS FOR DIAGNOSTICS, FORECAST & PARETO
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📈 Future Forecast & Simulator",
    "🔥 Seasonality & Decomposition",
    "📊 Pareto (80/20) & Correlations"
])

with tab1:
    st.markdown(f"### Forecast for **{selected_label}** (Selected Model: **{best_model_name}**)")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(cat_series.index, cat_series.values, label="Historical Consumption", marker="o", markersize=3)
    ax.plot(forecast_df.index, forecast_df["Base_Forecast"], label="Base Forecast", linestyle="--", marker="s", markersize=4)
    ax.plot(forecast_df.index, forecast_df["Adjusted_Demand"], label=f"Scenario Forecast ({surge_pct:+d}%)", linewidth=2.2, marker="^", markersize=5)
    ax.set_ylabel("Units Sold")
    ax.set_xlabel("Month")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig, clear_figure=True)

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("#### 🤖 Model Comparison (Validation)")
        comp_df = pd.DataFrame(metrics).T.round(2)
        st.dataframe(comp_df, use_container_width=True)

    with c2:
        st.markdown("#### 📦 Forecast & Stock Recommendation Table")
        display_df = forecast_df.copy()
        display_df.index = display_df.index.strftime("%Y-%m")
        for col in ["Base_Forecast", "Adjusted_Demand", "Safety_Stock", "Recommended_Order_Qty"]:
            display_df[col] = display_df[col].round(0).astype(int)
        st.dataframe(display_df, use_container_width=True)

        csv_bytes = display_df.to_csv().encode("utf-8")
        st.download_button(
            label="⬇️ Download Forecast & Stock Report (CSV)",
            data=csv_bytes,
            file_name=f"{selected_cat}_forecast_report.csv",
            mime="text/csv"
        )

with tab2:
    st.markdown(f"### Month vs Year Consumption Heatmap — **{selected_label}**")
    hm_df = pd.DataFrame({
        "Year": cat_series.index.year,
        "Month": cat_series.index.month,
        "Value": cat_series.values
    }).pivot_table(index="Year", columns="Month", values="Value", aggfunc="mean")

    fig_hm, ax_hm = plt.subplots(figsize=(10, 3.8))
    sns.heatmap(hm_df, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax_hm)
    ax_hm.set_xlabel("Month (1 = Jan, 12 = Dec)")
    st.pyplot(fig_hm, clear_figure=True)

    if len(cat_series) >= 24:
        try:
            st.markdown("### 🧩 Seasonal Decomposition (Trend, Seasonality, Residual)")
            decomp = seasonal_decompose(cat_series, model="additive", period=12)
            fig_dec, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
            axes[0].plot(decomp.trend, color="#1f77b4")
            axes[0].set_title("Trend")
            axes[1].plot(decomp.seasonal, color="#ff7f0e")
            axes[1].set_title("Seasonality")
            axes[2].plot(decomp.resid, color="#2ca02c")
            axes[2].set_title("Residual")
            for a in axes:
                a.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_dec, clear_figure=True)
        except Exception as e:
            st.caption(f"Seasonal decomposition skip aagiduchu: {e}")
    else:
        st.caption("Seasonal decomposition-ku atleast 24 months data irundha innum clear-ah kaatum.")

with tab3:
    st.markdown("### 📊 Pareto (80/20) Volume Distribution Across Categories")

    pareto_df = pd.DataFrame({"Total_Volume": cat_totals})
    total_vol = float(pareto_df["Total_Volume"].sum())
    pareto_df["Share_%"] = (pareto_df["Total_Volume"] / total_vol * 100.0) if total_vol > 0 else 0.0
    pareto_df["Cumulative_%"] = pareto_df["Share_%"].cumsum()
    pareto_df["Label"] = [atc_names.get(idx, str(idx)) for idx in pareto_df.index]

    fig_p, ax1 = plt.subplots(figsize=(10, 4.2))
    top_n = min(15, len(pareto_df))
    p_sub = pareto_df.iloc[:top_n]
    x_pos = np.arange(len(p_sub))

    ax1.bar(x_pos, p_sub["Total_Volume"].values, color="#4c72b0", alpha=0.85, label="Total Volume")
    ax1.set_ylabel("Total Volume", color="#4c72b0")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(p_sub["Label"].tolist(), rotation=30, ha="right")

    ax2 = ax1.twinx()
    ax2.plot(x_pos, p_sub["Cumulative_%"].values, color="#d62728", marker="o", linewidth=2, label="Cumulative %")
    ax2.axhline(80, color="#d62728", linestyle="--", linewidth=1, alpha=0.7)
    ax2.set_ylabel("Cumulative %", color="#d62728")
    ax2.set_ylim(0, 105)
    plt.tight_layout()
    st.pyplot(fig_p, clear_figure=True)

    st.markdown("#### 📋 Category-wise Consumption & Paracetamol (`N02BE`) Summary")
    summary_tbl = pareto_df[["Label", "Total_Volume", "Share_%", "Cumulative_%"]].copy()
    summary_tbl["Total_Volume"] = summary_tbl["Total_Volume"].round(0).astype(int)
    summary_tbl["Share_%"] = summary_tbl["Share_%"].round(1)
    summary_tbl["Cumulative_%"] = summary_tbl["Cumulative_%"].round(1)
    st.dataframe(summary_tbl, use_container_width=True, hide_index=True)

    if len(categories) > 1:
        st.markdown("### 🔗 Cross-Category Correlation Matrix")
        corr_sub = data[categories[:min(12, len(categories))]].corr().fillna(0)
        fig_c, ax_c = plt.subplots(figsize=(8, 5))
        sns.heatmap(corr_sub, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax_c)
        plt.tight_layout()
        st.pyplot(fig_c, clear_figure=True)
