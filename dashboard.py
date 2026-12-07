import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="STQA3013 Multi-Asset Portfolio Monitor", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("daily_timeseries_assets_5_to_7.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df

df_ts = load_data()
rf_daily = (1 + 0.03) ** (1 / 252) - 1

# Best strategy per asset locked on 2016-2025 Training + Validation
CHOSEN_MAP = {
    "FBMKLCI_MYR": "Strategy_B_AI",
    "Gold_MYR": "Strategy_A_Human",
    "Bitcoin_MYR": "Strategy_A_Human",
    "FCPO_MYR": "Strategy_A_Human",
    "Maybank_MYR": "Strategy_B_AI",
    "Tenaga_MYR": "Strategy_A_Human",
    "ABFM_Bond_MYR": "Strategy_B_AI",
}
ASSETS = list(CHOSEN_MAP.keys())

# Build aligned daily returns of selected best strategies
ret_list = []
for asset, strat in CHOSEN_MAP.items():
    sub = df_ts[(df_ts["Asset"] == asset) & (df_ts["Strategy"] == strat)][["Date", "Period", "Strategy_Net_Return"]].copy()
    sub = sub.rename(columns={"Strategy_Net_Return": asset}).set_index(["Date", "Period"])
    ret_list.append(sub)

df_ret = pd.concat(ret_list, axis=1).reset_index().sort_values("Date")

# Locked portfolio weights
train_vols = df_ret[df_ret["Period"] == "Training"][ASSETS].std(ddof=1) * np.sqrt(252)
w_inv = (1.0 / train_vols) / (1.0 / train_vols).sum()
w_eq = pd.Series(1.0 / len(ASSETS), index=ASSETS)
w_ai = pd.Series({
    "FBMKLCI_MYR": 0.06, "Gold_MYR": 0.22, "Bitcoin_MYR": 0.10, "FCPO_MYR": 0.20,
    "Maybank_MYR": 0.12, "Tenaga_MYR": 0.10, "ABFM_Bond_MYR": 0.20
})

WEIGHTS = {
    "Equal Weight": w_eq,
    "Inverse-Volatility": w_inv,
    "AI-Suggested": w_ai,
}

# --- SIDEBAR: 1. PERIOD SELECTOR & ASSET SELECTOR ---
st.sidebar.header("Dashboard Controls")
period_choice = st.sidebar.selectbox(
    "1. Select Evaluation Period",
    ["Full_2016_2026", "Training", "Validation", "Forward Test"],
    index=0
)
selected_asset = st.sidebar.selectbox(
    "2. Select Asset for Signal Chart",
    ASSETS,
    index=1
)
selected_strategy = st.sidebar.radio(
    "3. Strategy Overlay on Signal Chart",
    ["Strategy_A_Human", "Strategy_B_AI", "Buy_and_Hold"],
    index=0
)

# Filter period data and reset initial capital to RM 10,000 for isolated view
if period_choice == "Full_2016_2026":
    sub_ret = df_ret.copy()
else:
    sub_ret = df_ret[df_ret["Period"] == period_choice].copy()

port_eq = pd.DataFrame({"Date": sub_ret["Date"]})
port_dd = pd.DataFrame({"Date": sub_ret["Date"]})
metrics_rows = []

for p_name, w in WEIGHTS.items():
    r = sub_ret[ASSETS].dot(w).values
    eq = 10000.0 * np.cumprod(1.0 + r)
    dd = (eq / np.maximum.accumulate(eq) - 1.0) * 100
    port_eq[p_name] = eq
    port_dd[p_name] = dd

    n = len(r)
    tot_ret = (eq[-1] / 10000.0 - 1.0) * 100
    ann_ret = ((eq[-1] / 10000.0) ** (252.0 / n) - 1.0) * 100
    ann_vol = np.std(r, ddof=1) * np.sqrt(252.0) * 100
    ex = r - rf_daily
    sharpe = np.mean(ex) / np.std(ex, ddof=1) * np.sqrt(252.0) if np.std(ex, ddof=1) > 0 else 0.0
    mdd = float(np.min(dd))
    metrics_rows.append({
        "Portfolio Scheme": p_name,
        "Final Value (MYR)": round(eq[-1], 2),
        "Total Return (%)": round(tot_ret, 2),
        "Annualized Return (%)": round(ann_ret, 2),
        "Annualized Volatility (%)": round(ann_vol, 2),
        "Sharpe Ratio": round(sharpe, 4),
        "Max Drawdown (%)": round(mdd, 2),
    })

df_metrics = pd.DataFrame(metrics_rows)

# --- HEADER & 7. JUSTIFIED RISK ALERT FLAG ---
st.title("STQA3013 Multi-Asset Portfolio Monitoring Dashboard")
st.caption(f"Active View: **{period_choice}** | Initial Capital: **RM 10,000** | Risk-Free Rate: **3.0% p.a.**")

ai_mdd = df_metrics.loc[df_metrics["Portfolio Scheme"] == "AI-Suggested", "Max Drawdown (%)"].values[0]
ai_sharpe = df_metrics.loc[df_metrics["Portfolio Scheme"] == "AI-Suggested", "Sharpe Ratio"].values[0]
inv_sharpe = df_metrics.loc[df_metrics["Portfolio Scheme"] == "Inverse-Volatility", "Sharpe Ratio"].values[0]

if ai_mdd < -10.0:
    st.error(f" **RISK ALERT (Drawdown Breach):** AI-Suggested portfolio drawdown reached {ai_mdd:.2f}% (exceeding -10% threshold). Trigger tactical risk reduction.")
elif inv_sharpe < 0:
    st.warning(
        f" **RISK ALERT FLAG — Negative Excess-Return Efficiency in Defensive Allocation:** "
        f"While AI-Suggested ({ai_mdd:.2f}% Max DD, Sharpe {ai_sharpe:.2f}) and Equal Weight portfolios remain well within the -10% drawdown limit, "
        f"**Inverse-Volatility Weighting** exhibits a negative Sharpe Ratio (**{inv_sharpe:.2f}**). "
        f"**Justification:** Concentrating 41.88% weight in `ABFM_Bond_MYR` suppresses volatility (2.3–2.7%) but fails to clear the 3.0% risk-free hurdle rate, creating inflation/opportunity-cost drag."
    )
else:
    st.success(f" **RISK STATUS NORMAL:** Portfolio drawdowns remain within the -10% risk budget (Max DD: {ai_mdd:.2f}%).")

# --- 2. EQUITY CURVES & 3. METRICS TABLE ---
col1, col2 = st.columns([1.4, 1])
with col1:
    st.subheader("Portfolio Equity Curves (MYR)")
    fig_eq = px.line(port_eq, x="Date", y=["Equal Weight", "Inverse-Volatility", "AI-Suggested"],
                     labels={"value": "Portfolio Value (MYR)", "variable": "Weighting Scheme"})
    if period_choice == "Full_2016_2026":
        fig_eq.add_vline(x="2025-01-02", line_dash="dash", line_color="red")
        fig_eq.add_vline(x="2026-01-02", line_dash="dash", line_color="red")
    fig_eq.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_eq, use_container_width=True)

with col2:
    st.subheader(f"Performance Metrics ({period_choice})")
    st.dataframe(df_metrics, use_container_width=True, hide_index=True)
    w_display = pd.DataFrame({
        "Asset": ASSETS,
        "Best Strategy": [CHOSEN_MAP[a] for a in ASSETS],
        "Equal (%)": (w_eq.values * 100).round(1),
        "Inv-Vol (%)": (w_inv.values * 100).round(1),
        "AI-Sugg (%)": (w_ai.values * 100).round(1),
    })
    st.caption("Locked Asset Weights (%)")
    st.dataframe(w_display, use_container_width=True, hide_index=True, height=215)

# --- 4. DRAWDOWN CHART & 5. SIGNAL CHART ---
col3, col4 = st.columns(2)
with col3:
    st.subheader("Portfolio Drawdown Chart (%)")
    fig_dd = px.line(port_dd, x="Date", y=["Equal Weight", "Inverse-Volatility", "AI-Suggested"],
                     labels={"value": "Drawdown (%)", "variable": "Weighting Scheme"})
    fig_dd.add_hline(y=-10.0, line_dash="dot", line_color="red", annotation_text="-10% Alert Limit")
    fig_dd.update_layout(height=350, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_dd, use_container_width=True)

with col4:
    st.subheader(f"Asset Signal Chart: {selected_asset} ({selected_strategy})")
    sig_df = df_ts[(df_ts["Asset"] == selected_asset) & (df_ts["Strategy"] == selected_strategy)].copy()
    if period_choice != "Full_2016_2026":
        sig_df = sig_df[sig_df["Period"] == period_choice]
    sig_df["Pos_Change"] = sig_df["Position"].diff().fillna(0)
    buys = sig_df[sig_df["Pos_Change"] == 1]
    sells = sig_df[sig_df["Pos_Change"] == -1]

    fig_sig = go.Figure()
    fig_sig.add_trace(go.Scatter(x=sig_df["Date"], y=sig_df["Close_MYR"], mode="lines", name="Close (MYR)", line=dict(color="#336B87")))
    fig_sig.add_trace(go.Scatter(x=buys["Date"], y=buys["Close_MYR"], mode="markers", name="Buy Exec", marker=dict(symbol="triangle-up", size=10, color="#2E7D32")))
    fig_sig.add_trace(go.Scatter(x=sells["Date"], y=sells["Close_MYR"], mode="markers", name="Sell Exec", marker=dict(symbol="square", size=9, color="#C62828")))
    fig_sig.update_layout(height=350, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Price (MYR)")
    st.plotly_chart(fig_sig, use_container_width=True)

# --- 6. 2026 FORWARD TRACKER ---
st.divider()
st.subheader("2026 Forward Test Tracker (02 Jan 2026 – 30 Sep 2026)")
fwd_ret = df_ret[df_ret["Period"] == "Forward Test"].copy()
fwd_eq = pd.DataFrame({"Date": fwd_ret["Date"]})
for p_name, w in WEIGHTS.items():
    fwd_eq[p_name] = 10000.0 * np.cumprod(1.0 + fwd_ret[ASSETS].dot(w).values)

fcol1, fcol2 = st.columns([1.4, 1])
with fcol1:
    fig_fwd = px.line(fwd_eq, x="Date", y=["Equal Weight", "Inverse-Volatility", "AI-Suggested"],
                      title="2026 Out-of-Sample Cumulative Trajectory (RM 10,000 Base)",
                      labels={"value": "Value (MYR)", "variable": "Portfolio"})
    fig_fwd.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_fwd, use_container_width=True)

with fcol2:
    contrib = []
    for a in ASSETS:
        asset_tot = (np.prod(1.0 + fwd_ret[a].values) - 1.0) * 100
        contrib.append({
            "Asset": a,
            "2026 Strategy Return (%)": round(asset_tot, 2),
            "AI Weight (%)": round(w_ai[a] * 100, 1),
            "Weighted Contribution (%)": round(asset_tot * w_ai[a], 2)
        })
    st.markdown("**2026 Forward Return Attribution (AI-Suggested Portfolio)**")
    st.dataframe(pd.DataFrame(contrib), use_container_width=True, hide_index=True, height=285)