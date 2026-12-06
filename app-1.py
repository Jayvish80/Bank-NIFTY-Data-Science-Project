
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Bank NIFTY | Premium Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080d1a, #101a30, #0b1220);
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background: #101a2d;
    border-right: 1px solid #243653;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

h1 {
    color: #ffffff !important;
    font-size: 36px !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #e5edff !important;
}

p, label {
    color: #aabbd3;
}

.kpi-card {
    background: linear-gradient(135deg, #172943, #101a30);
    border: 1px solid #294362;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.25);
    transition: 0.3s;
    min-height: 125px;
}

.kpi-card:hover {
    border-color: #00e5ff;
    transform: translateY(-4px);
}

.kpi-title {
    color: #9bb0ce;
    font-size: 13px;
    font-weight: 600;
}

.kpi-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: 800;
    margin-top: 12px;
}

.kpi-sub {
    color: #00e5ff;
    font-size: 12px;
    margin-top: 5px;
}

.section-title {
    font-size: 21px;
    font-weight: 750;
    color: #ffffff;
    margin-top: 25px;
    margin-bottom: 15px;
}

.hero {
    background: linear-gradient(100deg, #12345b, #25316c, #172b4b);
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #31517c;
    margin-bottom: 25px;
}

.hero p {
    color: #d2e7ff;
}

div[data-testid="stPlotlyChart"] {
    background: #101c30;
    padding: 10px;
    border: 1px solid #233c5b;
    border-radius: 16px;
}

.stButton button, .stDownloadButton button {
    background: linear-gradient(90deg, #087cdb, #00c6d9);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
}

hr {
    border-color: #243b59;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# COLOR THEME
# ==========================================

BG = "#101c30"
CYAN = "#00e5ff"
BLUE = "#3485ff"
PURPLE = "#a78bfa"
GREEN = "#00e6a0"
RED = "#ff5b75"
TEXT = "#eaf2ff"


def chart_layout(fig, height=400):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(
            family="Arial",
            color=TEXT,
            size=12
        ),
        margin=dict(l=20, r=20, t=55, b=20),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.12,
            x=0
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False
        ),
        yaxis=dict(
            gridcolor="#253650",
            zeroline=False
        )
    )
    return fig


def metric_card(title, value, subtitle, color):
    st.markdown(f"""
    <div class="kpi-card" style="border-left:4px solid {color};">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>📈 BANK NIFTY ANALYTICS</h1>
    <p>
    Advanced Financial Intelligence Dashboard |
    Machine Learning | Market Performance | Forecasting
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data(file):
    return pd.read_csv(file)


uploaded = st.sidebar.file_uploader(
    "📂 Upload Bank NIFTY CSV",
    type=["csv"]
)

try:
    df = load_data(uploaded if uploaded else "chart.csv")

    required = ["DateTime", "NIFTY BANK"]

    if not all(c in df.columns for c in required):
        st.error("CSV must contain DateTime and NIFTY BANK columns.")
        st.stop()

    df = df[required].copy()
    df["DateTime"] = pd.to_datetime(
        df["DateTime"], errors="coerce"
    )
    df["NIFTY BANK"] = pd.to_numeric(
        df["NIFTY BANK"], errors="coerce"
    )

    df = (
        df.dropna()
        .drop_duplicates("DateTime")
        .sort_values("DateTime")
        .reset_index(drop=True)
    )

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()

if len(df) < 35:
    st.error("At least 35 observations are required.")
    st.stop()


# ==========================================
# FEATURE ENGINEERING
# ==========================================

df["Daily Return"] = df["NIFTY BANK"].pct_change() * 100

df["Daily Change"] = df["NIFTY BANK"].diff()

df["MA 7"] = df["NIFTY BANK"].rolling(7).mean()

df["MA 20"] = df["NIFTY BANK"].rolling(20).mean()

df["Volatility"] = (
    df["Daily Return"].rolling(10).std()
    * np.sqrt(252)
)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("## ⚙️ Dashboard Settings")

start = st.sidebar.date_input(
    "Start Date",
    df["DateTime"].min().date()
)

end = st.sidebar.date_input(
    "End Date",
    df["DateTime"].max().date()
)

model_choice = st.sidebar.selectbox(
    "Machine Learning Model",
    ["Random Forest", "Linear Regression"]
)

horizon = st.sidebar.slider(
    "Forecast observations",
    1, 20, 5
)

if start > end:
    st.error("Invalid date range.")
    st.stop()

filtered = df[
    (df["DateTime"].dt.date >= start) &
    (df["DateTime"].dt.date <= end)
].copy()

if filtered.empty:
    st.warning("No data available for selected dates.")
    st.stop()


# ==========================================
# KPI SECTION
# ==========================================

st.markdown('<div class="section-title">⚡ Market Overview</div>',
            unsafe_allow_html=True)

latest = df["NIFTY BANK"].iloc[-1]
first = df["NIFTY BANK"].iloc[0]
highest = df["NIFTY BANK"].max()
lowest = df["NIFTY BANK"].min()
avg = df["NIFTY BANK"].mean()

overall = (latest / first - 1) * 100

daily_return = df["Daily Return"].iloc[-1]

cols = st.columns(4)

with cols[0]:
    metric_card(
        "LATEST INDEX",
        f"{latest:,.2f}",
        f"Daily return: {daily_return:+.2f}%",
        CYAN
    )

with cols[1]:
    metric_card(
        "HIGHEST INDEX",
        f"{highest:,.2f}",
        "Historical maximum",
        GREEN
    )

with cols[2]:
    metric_card(
        "LOWEST INDEX",
        f"{lowest:,.2f}",
        "Historical minimum",
        RED
    )

with cols[3]:
    metric_card(
        "OVERALL CHANGE",
        f"{overall:+.2f}%",
        f"Average: {avg:,.2f}",
        PURPLE
    )


# ==========================================
# CHART 1: NEON AREA CHART
# ==========================================

st.markdown('<div class="section-title">📈 Market Performance</div>',
            unsafe_allow_html=True)

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=filtered["DateTime"],
    y=filtered["NIFTY BANK"],
    mode="lines",
    name="Bank NIFTY",
    line=dict(color=CYAN, width=3),
    fill="tozeroy",
    fillcolor="rgba(0,229,255,0.10)",
    hovertemplate="%{x|%d %b %Y}<br>Index: %{y:,.2f}<extra></extra>"
))

fig.add_trace(go.Scatter(
    x=filtered["DateTime"],
    y=filtered["MA 7"],
    name="7-Day MA",
    line=dict(color=GREEN, width=2, dash="dot")
))

fig.add_trace(go.Scatter(
    x=filtered["DateTime"],
    y=filtered["MA 20"],
    name="20-Day MA",
    line=dict(color=PURPLE, width=2)
))

chart_layout(fig, 470)

st.plotly_chart(fig, use_container_width=True)


# ==========================================
# CHART 2: RETURNS + DISTRIBUTION
# ==========================================

st.markdown('<div class="section-title">📊 Returns Intelligence</div>',
            unsafe_allow_html=True)

c1, c2 = st.columns(2)

with c1:

    returns = filtered.dropna(subset=["Daily Return"])

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=returns["DateTime"],
        y=returns["Daily Return"],
        marker=dict(
            color=returns["Daily Return"],
            colorscale=[
                [0, RED],
                [0.5, "#263c59"],
                [1, GREEN]
            ],
            showscale=True,
            colorbar=dict(title="Return %")
        ),
        name="Daily Return"
    ))

    chart_layout(fig, 380)
    fig.update_layout(title="Daily Return Performance")

    st.plotly_chart(fig, use_container_width=True)


with c2:

    fig = px.histogram(
        returns,
        x="Daily Return",
        nbins=35,
        marginal="box",
        title="Return Distribution",
        color_discrete_sequence=[PURPLE]
    )

    chart_layout(fig, 380)

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# CHART 3: MONTHLY HEATMAP
# ==========================================

st.markdown('<div class="section-title">🔥 Monthly Performance Heatmap</div>',
            unsafe_allow_html=True)

monthly = df.set_index("DateTime")["NIFTY BANK"].resample("ME").last()

monthly_return = monthly.pct_change() * 100

heat = monthly_return.dropna().to_frame("Return")

if not heat.empty:

    heat["Year"] = heat.index.year
    heat["Month"] = heat.index.month

    pivot = heat.pivot(
        index="Year",
        columns="Month",
        values="Return"
    )

    pivot = pivot.reindex(
        columns=range(1, 13)
    )

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=[
            "Jan", "Feb", "Mar", "Apr",
            "May", "Jun", "Jul", "Aug",
            "Sep", "Oct", "Nov", "Dec"
        ],
        y=pivot.index.astype(str),
        colorscale=[
            [0, RED],
            [0.5, "#1d3150"],
            [1, GREEN]
        ],
        colorbar=dict(title="Return %"),
        hovertemplate=(
            "Year: %{y}<br>Month: %{x}"
            "<br>Return: %{z:.2f}%<extra></extra>"
        )
    ))

    chart_layout(fig, 300)
    fig.update_layout(title="Monthly Returns by Year")

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# CHART 4: VOLATILITY
# ==========================================

st.markdown('<div class="section-title">🌊 Market Volatility</div>',
            unsafe_allow_html=True)

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=filtered["DateTime"],
    y=filtered["Volatility"],
    mode="lines",
    line=dict(color=PURPLE, width=3),
    fill="tozeroy",
    fillcolor="rgba(167,139,250,0.15)",
    name="Annualized Volatility"
))

chart_layout(fig, 350)
fig.update_layout(
    title="10-Observation Rolling Annualized Volatility",
    yaxis_title="Volatility (%)"
)

st.plotly_chart(fig, use_container_width=True)


# ==========================================
# MACHINE LEARNING
# ==========================================

st.markdown('<div class="section-title">🤖 Machine Learning Lab</div>',
            unsafe_allow_html=True)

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

split = int(len(X) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]


def create_model(choice):

    if choice == "Random Forest":
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=2,
            random_state=42
        )

    return LinearRegression()


model = create_model(model_choice)

model.fit(X_train, y_train)

pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)

rmse = np.sqrt(mean_squared_error(y_test, pred))

r2 = r2_score(y_test, pred)

a, b, c = st.columns(3)

with a:
    metric_card("MAE", f"{mae:,.2f}", "Mean Absolute Error", CYAN)

with b:
    metric_card("RMSE", f"{rmse:,.2f}", "Root Mean Squared Error", PURPLE)

with c:
    metric_card("R² SCORE", f"{r2:.3f}", "Test-set model score", GREEN)


# ==========================================
# CHART 5: ACTUAL VS PREDICTED
# ==========================================

comparison = pd.DataFrame({
    "Date": df.loc[y_test.index, "DateTime"].values,
    "Actual": y_test.values,
    "Predicted": pred
})

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=comparison["Date"],
    y=comparison["Actual"],
    name="Actual",
    line=dict(color=CYAN, width=3)
))

fig.add_trace(go.Scatter(
    x=comparison["Date"],
    y=comparison["Predicted"],
    name="Predicted",
    line=dict(color=RED, width=2, dash="dash")
))

chart_layout(fig, 420)
fig.update_layout(title="Actual vs Predicted Index Values")

st.plotly_chart(fig, use_container_width=True)


# ==========================================
# FUTURE FORECAST
# ==========================================

st.markdown('<div class="section-title">🔮 Future Forecasting</div>',
            unsafe_allow_html=True)

final_model = create_model(model_choice)
final_model.fit(X, y)

history = list(series.astype(float))
future_values = []

for i in range(horizon):

    recent = np.array(history[-5:])

    next_x = pd.DataFrame([{
        "lag_1": recent[-1],
        "lag_2": recent[-2],
        "lag_3": recent[-3],
        "lag_4": recent[-4],
        "lag_5": recent[-5],
        "mean_5": np.mean(recent),
        "std_5": np.std(recent, ddof=1)
    }])

    value = float(final_model.predict(next_x)[0])

    future_values.append(value)
    history.append(value)


future_dates = pd.date_range(
    start=df["DateTime"].iloc[-1] + pd.Timedelta(days=1),
    periods=horizon,
    freq="D"
)

forecast = pd.DataFrame({
    "Estimated Calendar Date": future_dates,
    "Predicted Index": future_values
})

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=df["DateTime"].tail(35),
    y=df["NIFTY BANK"].tail(35),
    name="Historical",
    line=dict(color=CYAN, width=3),
    fill="tozeroy",
    fillcolor="rgba(0,229,255,0.08)"
))

fig.add_trace(go.Scatter(
    x=future_dates,
    y=future_values,
    name="Forecast",
    line=dict(color=PURPLE, width=3, dash="dash"),
    mode="lines+markers",
    marker=dict(size=9)
))

chart_layout(fig, 420)
fig.update_layout(title="Future Bank NIFTY Forecast")

st.plotly_chart(fig, use_container_width=True)


# ==========================================
# DATA TABLE
# ==========================================

st.markdown('<div class="section-title">📁 Market Data Explorer</div>',
            unsafe_allow_html=True)

with st.expander("View Historical Data"):

    st.dataframe(
        df.style.format({
            "NIFTY BANK": "{:,.2f}",
            "Daily Return": "{:.2f}%",
            "Daily Change": "{:,.2f}",
            "MA 7": "{:,.2f}",
            "MA 20": "{:,.2f}",
            "Volatility": "{:.2f}%"
        }),
        use_container_width=True
    )


# ==========================================
# DOWNLOAD SECTION
# ==========================================

st.markdown('<div class="section-title">📥 Export Reports</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:

    st.download_button(
        "⬇ Download Complete Dataset",
        df.to_csv(index=False).encode("utf-8"),
        "Bank_NIFTY_Analysis.csv",
        "text/csv",
        use_container_width=True
    )

with col2:

    st.download_button(
        "⬇ Download Forecast",
        forecast.to_csv(index=False).encode("utf-8"),
        "Bank_NIFTY_Forecast.csv",
        "text/csv",
        use_container_width=True
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<hr>

<div style="text-align:center; padding:20px; color:#8298b5;">

<h3 style="color:#00e5ff;">
BANK NIFTY | FINANCIAL INTELLIGENCE
</h3>

<p>
Developed using Python • Machine Learning • Plotly • Streamlit
</p>

<p>
Data Science Portfolio Project | 2026
</p>

</div>
""", unsafe_allow_html=True)

st.warning(
    "Forecasts are experimental and are not investment advice. "
    "The supplied dataset contains index values only, without "
    "OHLC, volume or exchange trading-calendar information. "
    "Forecast dates are calendar estimates, not actual trading sessions."
)
