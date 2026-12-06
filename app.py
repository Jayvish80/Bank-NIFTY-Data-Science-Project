
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Bank NIFTY Analytics",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Bank NIFTY Data Science Dashboard")
st.markdown(
    "Financial Market Analysis | Machine Learning | Forecasting"
)

# ---------------------------------
# LOAD DATA
# ---------------------------------

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

uploaded_file = st.sidebar.file_uploader(
    "Upload Bank NIFTY CSV",
    type=["csv"]
)

try:
    if uploaded_file:
        df = load_data(uploaded_file)
    else:
        df = load_data("chart.csv")

    df["DateTime"] = pd.to_datetime(
        df["DateTime"], errors="coerce"
    )
    df["NIFTY BANK"] = pd.to_numeric(
        df["NIFTY BANK"], errors="coerce"
    )

    df = df.dropna(
        subset=["DateTime", "NIFTY BANK"]
    )

    df = df.sort_values("DateTime")
    df = df.drop_duplicates("DateTime")
    df = df.reset_index(drop=True)

except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

if len(df) < 35:
    st.error("Please upload at least 35 valid observations.")
    st.stop()

# ---------------------------------
# FEATURE ENGINEERING
# ---------------------------------

df["Daily Return"] = (
    df["NIFTY BANK"].pct_change() * 100
)

df["Daily Change"] = df["NIFTY BANK"].diff()

df["Moving Average 7"] = (
    df["NIFTY BANK"].rolling(7).mean()
)

df["Moving Average 20"] = (
    df["NIFTY BANK"].rolling(20).mean()
)

# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.header("Dashboard Controls")

start_date = st.sidebar.date_input(
    "Start Date",
    df["DateTime"].min().date()
)

end_date = st.sidebar.date_input(
    "End Date",
    df["DateTime"].max().date()
)

model_choice = st.sidebar.selectbox(
    "Select ML Model",
    ["Random Forest", "Linear Regression"]
)

forecast_days = st.sidebar.slider(
    "Forecast observations",
    1, 20, 5
)

if start_date > end_date:
    st.error("Start date must be before end date.")
    st.stop()

filtered = df[
    (df["DateTime"].dt.date >= start_date) &
    (df["DateTime"].dt.date <= end_date)
].copy()

if len(filtered) < 25:
    st.warning("Select a wider date range for meaningful analysis.")

# ---------------------------------
# KPI SECTION
# ---------------------------------

st.subheader("📊 Key Performance Indicators")

latest = df.iloc[-1]["NIFTY BANK"]
highest = df["NIFTY BANK"].max()
lowest = df["NIFTY BANK"].min()
average = df["NIFTY BANK"].mean()

overall_return = (
    (latest / df.iloc[0]["NIFTY BANK"]) - 1
) * 100

c1, c2, c3, c4 = st.columns(4)

c1.metric("Latest Index", f"{latest:,.2f}")
c2.metric("Highest Index", f"{highest:,.2f}")
c3.metric("Lowest Index", f"{lowest:,.2f}")
c4.metric("Overall Return", f"{overall_return:.2f}%")

st.divider()

# ---------------------------------
# HISTORICAL TREND
# ---------------------------------

st.subheader("📈 Historical Market Trend")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=filtered["DateTime"],
    y=filtered["NIFTY BANK"],
    name="Bank NIFTY",
    mode="lines"
))

fig.add_trace(go.Scatter(
    x=filtered["DateTime"],
    y=filtered["Moving Average 7"],
    name="7-Day Moving Average"
))

fig.add_trace(go.Scatter(
    x=filtered["DateTime"],
    y=filtered["Moving Average 20"],
    name="20-Day Moving Average"
))

fig.update_layout(
    template="plotly_dark",
    height=500,
    xaxis_title="Date",
    yaxis_title="Index Value",
    hovermode="x unified"
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------------
# DAILY RETURNS
# ---------------------------------

st.subheader("📉 Daily Return Analysis")

col1, col2 = st.columns(2)

with col1:
    fig_return = px.line(
        filtered,
        x="DateTime",
        y="Daily Return",
        title="Daily Percentage Returns",
        template="plotly_dark"
    )
    st.plotly_chart(fig_return, use_container_width=True)

with col2:
    fig_hist = px.histogram(
        filtered.dropna(),
        x="Daily Return",
        nbins=30,
        title="Return Distribution",
        template="plotly_dark"
    )
    st.plotly_chart(fig_hist, use_container_width=True)

# ---------------------------------
# MONTHLY ANALYSIS
# ---------------------------------

st.subheader("📅 Monthly Market Analysis")

monthly = (
    df.set_index("DateTime")["NIFTY BANK"]
    .resample("ME")
    .mean()
    .reset_index()
)

fig_monthly = px.bar(
    monthly,
    x="DateTime",
    y="NIFTY BANK",
    title="Monthly Average Index Value",
    template="plotly_dark"
)

st.plotly_chart(fig_monthly, use_container_width=True)

# ---------------------------------
# MACHINE LEARNING
# ---------------------------------

st.header("🤖 Machine Learning Prediction")

st.write(
    "Predicting the next index observation using "
    "historical lag values."
)

series = df["NIFTY BANK"]

features = pd.DataFrame({
    "lag_1": series.shift(1),
    "lag_2": series.shift(2),
    "lag_3": series.shift(3),
    "lag_4": series.shift(4),
    "lag_5": series.shift(5),
    "mean_5": series.shift(1).rolling(5).mean(),
    "std_5": series.shift(1).rolling(5).std()
})

features["target"] = series

features = features.dropna()

X = features.drop(columns="target")
y = features["target"]

split = int(len(features) * 0.80)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

if model_choice == "Random Forest":
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=2,
        random_state=42
    )
else:
    model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# ---------------------------------
# MODEL EVALUATION
# ---------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

m1, m2, m3 = st.columns(3)

m1.metric("MAE", f"{mae:,.2f}")
m2.metric("RMSE", f"{rmse:,.2f}")
m3.metric("R² Score", f"{r2:.3f}")

comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

fig_prediction = go.Figure()

fig_prediction.add_trace(go.Scatter(
    x=comparison.index,
    y=comparison["Actual"],
    name="Actual"
))

fig_prediction.add_trace(go.Scatter(
    x=comparison.index,
    y=comparison["Predicted"],
    name="Predicted"
))

fig_prediction.update_layout(
    title="Actual vs Predicted Values",
    template="plotly_dark"
)

st.plotly_chart(
    fig_prediction,
    use_container_width=True
)

# ---------------------------------
# FUTURE FORECAST
# ---------------------------------

st.header("🔮 Future Index Forecast")

final_model = (
    RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=2,
        random_state=42
    )
    if model_choice == "Random Forest"
    else LinearRegression()
)

final_model.fit(X, y)

history = list(series.astype(float))
future_predictions = []

for i in range(forecast_days):

    recent = np.array(history[-5:])

    next_features = pd.DataFrame([{
        "lag_1": recent[-1],
        "lag_2": recent[-2],
        "lag_3": recent[-3],
        "lag_4": recent[-4],
        "lag_5": recent[-5],
        "mean_5": np.mean(recent),
        "std_5": np.std(recent, ddof=1)
    }])

    next_value = float(
        final_model.predict(next_features)[0]
    )

    future_predictions.append(next_value)
    history.append(next_value)

future_dates = pd.date_range(
    start=df["DateTime"].iloc[-1] + pd.Timedelta(days=1),
    periods=forecast_days,
    freq="D"
)

forecast_df = pd.DataFrame({
    "Estimated Calendar Date": future_dates,
    "Predicted Index": future_predictions
})

st.dataframe(
    forecast_df,
    use_container_width=True
)

fig_forecast = go.Figure()

fig_forecast.add_trace(go.Scatter(
    x=df["DateTime"].tail(30),
    y=df["NIFTY BANK"].tail(30),
    name="Historical"
))

fig_forecast.add_trace(go.Scatter(
    x=future_dates,
    y=future_predictions,
    name="Forecast",
    line=dict(dash="dash")
))

fig_forecast.update_layout(
    title="Bank NIFTY Forecast",
    template="plotly_dark"
)

st.plotly_chart(fig_forecast, use_container_width=True)

# ---------------------------------
# DOWNLOAD REPORTS
# ---------------------------------

st.header("📥 Download Reports")

st.download_button(
    "Download Cleaned Dataset",
    df.to_csv(index=False),
    "bank_nifty_cleaned.csv",
    "text/csv"
)

st.download_button(
    "Download Forecast Report",
    forecast_df.to_csv(index=False),
    "bank_nifty_forecast.csv",
    "text/csv"
)

st.success("Bank NIFTY Analytics Dashboard Loaded Successfully!")

st.warning(
    "Educational forecasting only. The dataset contains "
    "246 index observations without OHLC or volume data. "
    "Forecast dates are calendar estimates, not exchange "
    "trading sessions. This is not investment advice."
)

st.caption(
    "Developed using Python | Pandas | Scikit-learn | "
    "Plotly | Streamlit"
)
