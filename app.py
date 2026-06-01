import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
import xgboost as xgb

sys.path.append(os.path.dirname(__file__))
from src.forecast import generate_forecast
from src.recommendation import generate_recommendation

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="German Grid Forecaster",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
        background-color: #0a0e1a;
        color: #e0e6f0;
    }
    .stApp { background-color: #0a0e1a; }

    h1, h2, h3 {
        font-family: 'IBM Plex Mono', monospace;
        color: #00d4ff;
        letter-spacing: -0.5px;
    }

    .metric-card {
        background: linear-gradient(135deg, #0f1629 0%, #1a2340 100%);
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        padding: 20px;
        text-align: center;
    }
    .metric-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 2rem;
        font-weight: 600;
        color: #00d4ff;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #8899aa;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }
    .metric-delta {
        font-size: 0.85rem;
        color: #00ff88;
        margin-top: 4px;
    }

    .recommendation-box {
        background: linear-gradient(135deg, #0a1628 0%, #0f2040 100%);
        border: 1px solid #00d4ff44;
        border-left: 4px solid #00d4ff;
        border-radius: 8px;
        padding: 24px;
        margin: 12px 0;
    }
    .alert-box {
        background: linear-gradient(135deg, #1a0a0a 0%, #2a1010 100%);
        border: 1px solid #ff444444;
        border-left: 4px solid #ff4444;
        border-radius: 8px;
        padding: 24px;
        margin: 12px 0;
    }
    .rec-title {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        color: #00d4ff;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 8px;
    }
    .rec-main {
        font-size: 1.1rem;
        font-weight: 600;
        color: #e0e6f0;
        margin-bottom: 6px;
    }
    .rec-sub {
        font-size: 0.9rem;
        color: #8899aa;
    }

    .sidebar-metric {
        background: #0f1629;
        border: 1px solid #1e3a5f;
        border-radius: 6px;
        padding: 12px;
        margin: 8px 0;
        text-align: center;
    }
    .stButton>button {
        background: linear-gradient(135deg, #00d4ff22, #0066ff22);
        border: 1px solid #00d4ff66;
        color: #00d4ff;
        font-family: 'IBM Plex Mono', monospace;
        border-radius: 6px;
        width: 100%;
        padding: 10px;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #00d4ff44, #0066ff44);
        border-color: #00d4ff;
    }
    div[data-testid="stTab"] button {
        font-family: 'IBM Plex Mono', monospace;
        color: #8899aa;
    }
    div[data-testid="stTab"] button[aria-selected="true"] {
        color: #00d4ff;
        border-bottom-color: #00d4ff;
    }
    .stAlert { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Grid Forecaster")
    st.markdown("**German Electricity Demand**")
    st.markdown("---")

    st.markdown("### Controls")
    show_weather    = st.toggle("Show temperature overlay", value=True)
    show_confidence = st.toggle("Show confidence band", value=True)

    st.markdown("---")
    st.markdown("### Model Info")
    st.markdown("""
    <div class="sidebar-metric">
        <div style="font-family:'IBM Plex Mono';color:#00d4ff;font-size:1.1rem;font-weight:600;">1,457 MW</div>
        <div style="font-size:0.75rem;color:#8899aa;margin-top:2px;">Overall MAE</div>
    </div>
    <div class="sidebar-metric">
        <div style="font-family:'IBM Plex Mono';color:#00d4ff;font-size:1.1rem;font-weight:600;">~2.6%</div>
        <div style="font-size:0.75rem;color:#8899aa;margin-top:2px;">% of mean demand</div>
    </div>
    <div class="sidebar-metric">
        <div style="font-family:'IBM Plex Mono';color:#00ff88;font-size:1.1rem;font-weight:600;">41%</div>
        <div style="font-size:0.75rem;color:#8899aa;margin-top:2px;">better than naive baseline</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Data Sources")
    st.markdown("""
    - [SMARD.de](https://www.smard.de) — German grid data
    - [Open-Meteo](https://open-meteo.com) — Weather forecast
    """)
    st.markdown("---")
    if st.button("🔄 Refresh Forecast"):
        st.cache_data.clear()
        st.rerun()


# ── Data loading with cache ────────────────────────────────────────────────────
@st.cache_data(ttl=3600)  # cache for 1 hour — don't hammer the APIs
def load_forecast():
    return generate_forecast(model_path="models/xgb_final.json")


# ── Main content ───────────────────────────────────────────────────────────────
st.markdown("# ⚡ Energy Grid Forecaster")
st.markdown("**7-day hourly electricity demand forecast for the German transmission grid**")
st.markdown("---")

# Load data
with st.spinner("Fetching live grid data and generating forecast..."):
    try:
        df_actuals, df_forecast = load_forecast()
        rec = generate_recommendation(df_forecast)
        data_loaded = True
    except Exception as e:
        st.error(f"Failed to load forecast: {e}")
        data_loaded = False

if not data_loaded:
    st.stop()

# ── Top metrics row ────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

current_load  = df_actuals["load_mw"].iloc[-1]
peak_forecast = df_forecast["load_mw"].max()
trough_forecast = df_forecast["load_mw"].min()
avg_forecast  = df_forecast["load_mw"].mean()

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{current_load:,.0f}</div>
        <div class="metric-label">Current Load (MW)</div>
        <div class="metric-delta">Live</div>
    </div>""", unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{avg_forecast:,.0f}</div>
        <div class="metric-label">7-Day Avg Forecast (MW)</div>
        <div class="metric-delta">Next 168 hours</div>
    </div>""", unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:#ff6b6b">{peak_forecast:,.0f}</div>
        <div class="metric-label">Peak Forecast (MW)</div>
        <div class="metric-delta">{rec['peak_fmt']}</div>
    </div>""", unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:#00ff88">{trough_forecast:,.0f}</div>
        <div class="metric-label">Trough Forecast (MW)</div>
        <div class="metric-delta">{rec['trough_fmt']}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📈 Forecast", "📊 Model Performance", "💡 Recommendation"])


# ══ TAB 1 — FORECAST CHART ════════════════════════════════════════════════════
with tab1:
    st.markdown("### 7-Day Demand Forecast")
    st.markdown("Historical actuals (solid) transitioning into 7-day forecast (dashed)")

    # Build the main forecast chart
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Historical demand — last 2 weeks
    fig.add_trace(go.Scatter(
        x=df_actuals.index,
        y=df_actuals["load_mw"],
        name="Actual Demand",
        line=dict(color="#00d4ff", width=1.5),
        hovertemplate="<b>%{x|%a %d %b %H:%M}</b><br>Actual: %{y:,.0f} MW<extra></extra>"
    ), secondary_y=False)

    # Forecast line
    fig.add_trace(go.Scatter(
        x=df_forecast.index,
        y=df_forecast["load_mw"],
        name="Forecast",
        line=dict(color="#ff9500", width=2, dash="dash"),
        hovertemplate="<b>%{x|%a %d %b %H:%M}</b><br>Forecast: %{y:,.0f} MW<extra></extra>"
    ), secondary_y=False)

    # Confidence band — ±1,457 MW (our MAE)
    if show_confidence:
        MAE = 1457
        fig.add_trace(go.Scatter(
            x=list(df_forecast.index) + list(df_forecast.index[::-1]),
            y=list(df_forecast["load_mw"] + MAE) + list((df_forecast["load_mw"] - MAE)[::-1]),
            fill="toself",
            fillcolor="rgba(255,149,0,0.08)",
            line=dict(color="rgba(255,149,0,0.2)", width=0.5),
            name=f"±{MAE:,} MW confidence",
            hoverinfo="skip",
        ), secondary_y=False)

    # "Now" vertical line — using scatter trace to avoid timezone issues
    now_ts = df_actuals.index[-1]
    y_min  = df_actuals["load_mw"].min() * 0.95
    y_max  = df_forecast["load_mw"].max() * 1.05

    fig.add_trace(go.Scatter(
        x=[now_ts, now_ts],
        y=[y_min, y_max],
        mode="lines+text",
        line=dict(color="rgba(255,255,255,0.27)", width=1, dash="dot"),
        text=["", "NOW"],
        textposition="top center",
        textfont=dict(color="rgba(255,255,255,0.53)", size=10),
        showlegend=False,
        hoverinfo="skip",
    ), secondary_y=False)

    # Peak marker
    fig.add_trace(go.Scatter(
        x=[rec["peak_ts"]],
        y=[rec["peak_mw"]],
        mode="markers",
        marker=dict(color="#ff4444", size=10, symbol="triangle-up"),
        name=f"Peak: {rec['peak_mw']:,.0f} MW",
        hovertemplate=f"<b>Peak Demand</b><br>{rec['peak_fmt']}<br>{rec['peak_mw']:,.0f} MW<extra></extra>"
    ), secondary_y=False)

    # Trough marker
    fig.add_trace(go.Scatter(
        x=[rec["trough_ts"]],
        y=[rec["trough_mw"]],
        mode="markers",
        marker=dict(color="#00ff88", size=10, symbol="triangle-down"),
        name=f"Trough: {rec['trough_mw']:,.0f} MW",
        hovertemplate=f"<b>Demand Trough</b><br>{rec['trough_fmt']}<br>{rec['trough_mw']:,.0f} MW<extra></extra>"
    ), secondary_y=False)

    fig.update_layout(
        plot_bgcolor="#0a0e1a",
        paper_bgcolor="#0a0e1a",
        font=dict(color="#8899aa", family="IBM Plex Mono"),
        legend=dict(
            bgcolor="#0f1629",
            bordercolor="#1e3a5f",
            borderwidth=1,
            font=dict(size=11)
        ),
        hovermode="x unified",
        height=500,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(
            gridcolor="#1e3a5f",
            showgrid=True,
            zeroline=False,
        ),
        yaxis=dict(
            gridcolor="#1e3a5f",
            showgrid=True,
            zeroline=False,
            title="Load (MW)",
            title_font=dict(color="#8899aa"),
        ),
    )

    st.plotly_chart(fig, use_container_width=True)

    # Day-by-day breakdown table
    st.markdown("### Day-by-Day Forecast Summary")
    df_forecast_local = df_forecast.copy()
    df_forecast_local.index = df_forecast_local.index.tz_convert("Europe/Berlin")
    df_forecast_local["date"] = df_forecast_local.index.date

    daily_summary = df_forecast_local.groupby("date")["load_mw"].agg(
        Min="min", Mean="mean", Max="max"
    ).round(0).astype(int)
    daily_summary.index = [
        pd.Timestamp(d).strftime("%A, %d %b") for d in daily_summary.index
    ]
    daily_summary.columns = ["Min (MW)", "Avg (MW)", "Peak (MW)"]
    st.dataframe(daily_summary, use_container_width=True)


# ══ TAB 2 — MODEL PERFORMANCE ═════════════════════════════════════════════════
with tab2:
    st.markdown("### Model Comparison")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Benchmark Results")
        perf_data = {
            "Model": ["Naive Baseline", "Ridge Regression", "XGBoost (final)"],
            "MAE (MW)": [2482, 1990, 1457],
            "RMSE (MW)": [3951, 2567, 1923],
            "vs Naive": ["—", "-20%", "-41%"],
        }
        df_perf = pd.DataFrame(perf_data)
        st.dataframe(df_perf, use_container_width=True, hide_index=True)

        st.markdown("#### Per-Day MAE")
        day_mae = {
            "Day": ["Day 1", "Day 2", "Day 3", "Day 4", "Day 5", "Day 6", "Day 7"],
            "MAE (MW)": [1258, 1452, 1368, 1542, 1607, 1543, 1430],
        }
        df_day = pd.DataFrame(day_mae)

        fig_day = go.Figure(go.Bar(
            x=df_day["Day"],
            y=df_day["MAE (MW)"],
            marker_color="#00d4ff",
            marker_line_color="#0a0e1a",
            marker_line_width=1,
        ))
        fig_day.add_hline(
            y=2482, line_dash="dash", line_color="#ff4444",
            annotation_text="Naive baseline", annotation_font_color="#ff4444"
        )
        fig_day.add_hline(
            y=1457, line_dash="dash", line_color="#00ff88",
            annotation_text="Model avg", annotation_font_color="#00ff88"
        )
        fig_day.update_layout(
            plot_bgcolor="#0a0e1a",
            paper_bgcolor="#0a0e1a",
            font=dict(color="#8899aa", family="IBM Plex Mono"),
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
            yaxis=dict(gridcolor="#1e3a5f", title="MAE (MW)"),
            xaxis=dict(gridcolor="#1e3a5f"),
        )
        st.plotly_chart(fig_day, use_container_width=True)

    with col2:
        st.markdown("#### Feature Importance")

        imp_model = xgb.XGBRegressor()
        imp_model.load_model("models/xgb_final.json")

        importances = pd.Series(
            imp_model.get_booster().get_score(importance_type="gain")
        ).sort_values(ascending=True)

        fig_imp = go.Figure(go.Bar(
            x=importances.values,
            y=importances.index,
            orientation="h",
            marker_color="#00d4ff",
            marker_line_color="#0a0e1a",
            marker_line_width=1,
        ))
        fig_imp.update_layout(
            plot_bgcolor="#0a0e1a",
            paper_bgcolor="#0a0e1a",
            font=dict(color="#8899aa", family="IBM Plex Mono"),
            height=450,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(gridcolor="#1e3a5f", title="Importance Score (Gain)"),
            yaxis=dict(gridcolor="#1e3a5f"),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("#### Methodology Notes")
    st.info("""
    **Validation**: TimeSeriesSplit with 5 folds — strictly no future data leakage.
    **Evaluation**: Recursive autoregressive inference loop — predictions fed back as lag inputs, simulating real deployment.
    **Tuning**: Optuna Bayesian optimisation over 30 trials on clean feature set.
    **Wind feature**: Excluded after A/B experiment showed it degraded performance — Germany's wind generation is northern-coast dominated but our weather stations were central/southern.
    """)


# ══ TAB 3 — BUSINESS RECOMMENDATION ══════════════════════════════════════════
with tab3:
    st.markdown("### Grid Optimization Recommendation")
    st.markdown("Based on the 7-day forecast, here are actionable insights for industrial energy scheduling.")

    st.markdown(f"""
    <div class="recommendation-box">
        <div class="rec-title">⚡ Optimal Scheduling Window</div>
        <div class="rec-main">Schedule heavy industrial batch processing between<br>
        <span style="color:#00d4ff;font-family:'IBM Plex Mono'">{rec['window_start_fmt']}</span> and
        <span style="color:#00d4ff;font-family:'IBM Plex Mono'"> {rec['window_end_fmt']}</span>
        </div>
        <div class="rec-sub">Predicted average grid load: <strong>{rec['window_avg_mw']:,.0f} MW</strong> during this window.
        Lower grid demand typically correlates with lower spot electricity prices on the EPEX exchange.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="alert-box">
        <div class="rec-title" style="color:#ff4444">⚠ Peak Demand Alert</div>
        <div class="rec-main">Avoid energy-intensive operations around<br>
        <span style="color:#ff6b6b;font-family:'IBM Plex Mono'">{rec['peak_fmt']}</span>
        </div>
        <div class="rec-sub">Predicted peak load: <strong>{rec['peak_mw']:,.0f} MW</strong>.
        Grid stress at peak demand periods increases risk of price spikes and supply constraints.</div>
    </div>
    """, unsafe_allow_html=True)

    # Forecast chart colored by demand level
    st.markdown("#### Demand Heatmap — Next 7 Days")

    df_fc_local = df_forecast.copy()
    df_fc_local.index = df_fc_local.index.tz_convert("Europe/Berlin")
    q33 = df_fc_local["load_mw"].quantile(0.33)
    q66 = df_fc_local["load_mw"].quantile(0.66)

    colors = ["#00ff88" if v < q33 else "#ff9500" if v < q66 else "#ff4444"
              for v in df_fc_local["load_mw"]]

    fig_heat = go.Figure(go.Bar(
        x=df_fc_local.index,
        y=df_fc_local["load_mw"],
        marker_color=colors,
        hovertemplate="<b>%{x|%a %d %b %H:%M}</b><br>%{y:,.0f} MW<extra></extra>"
    ))
    fig_heat.add_hline(
        y=rec["window_avg_mw"],
        line_dash="dash",
        line_color="#00d4ff",
        annotation_text="Optimal window avg",
        annotation_font_color="#00d4ff"
    )
    fig_heat.update_layout(
        plot_bgcolor="#0a0e1a",
        paper_bgcolor="#0a0e1a",
        font=dict(color="#8899aa", family="IBM Plex Mono"),
        height=350,
        margin=dict(l=20, r=20, t=20, b=20),
        yaxis=dict(gridcolor="#1e3a5f", title="Load (MW)"),
        xaxis=dict(gridcolor="#1e3a5f"),
        showlegend=False,
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown("""
    <div style="font-size:0.8rem;color:#8899aa;margin-top:8px">
    🟢 Low demand (&lt;33rd percentile) — optimal for scheduling<br>
    🟡 Medium demand (33rd–66th percentile) — acceptable<br>
    🔴 High demand (&gt;66th percentile) — avoid if possible
    </div>
    """, unsafe_allow_html=True)