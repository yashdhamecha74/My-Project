"""Streamlit UI for ODI Cricket Player Rating Prediction & Analytics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="ODI Cricket Rating Predictor",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

BATTING_TIER_LABELS = {
    1: "Tier 1 — Tail / Beginner",
    2: "Tier 2 — Developing",
    3: "Tier 3 — Squad Player",
    4: "Tier 4 — Regular Contributor",
    5: "Tier 5 — Established / Elite",
}

BATTING_TIER_COLORS = {
    1: "#64748b",
    2: "#3b82f6",
    3: "#f59e0b",
    4: "#f97316",
    5: "#10b981",
}

BOWLING_TIER_LABELS = {
    1: "Tier 1 — Non-Bowler / Occasional",
    2: "Tier 2 — Part-Time / Developing",
    5: "Tier 5 — Regular / Strike Bowler",
}

BOWLING_TIER_COLORS = {
    1: "#64748b",
    2: "#3b82f6",
    5: "#10b981",
}

BATTING_PRESETS = {
    "Tail-ender": dict(
        Mat=18, Inns=7, NO=4, HS_num=9, HS_not_out=1, Ave=4.2, BF=42, SR=38.0,
        f100=0, f50=0, f4s=2, f6s=0, Ct=3, St=0, Runs=13,
    ),
    "Emerging Bat": dict(
        Mat=10, Inns=8, NO=2, HS_num=29, HS_not_out=0, Ave=14.5, BF=88, SR=74.0,
        f100=0, f50=0, f4s=7, f6s=2, Ct=4, St=0, Runs=62,
    ),
    "All-rounder": dict(
        Mat=65, Inns=50, NO=12, HS_num=72, HS_not_out=1, Ave=26.5, BF=1150, SR=88.5,
        f100=0, f50=4, f4s=88, f6s=24, Ct=28, St=0, Runs=1018,
    ),
    "ODI Legend": dict(
        Mat=220, Inns=210, NO=30, HS_num=183, HS_not_out=0, Ave=51.2, BF=9800, SR=93.8,
        f100=28, f50=52, f4s=890, f6s=140, Ct=115, St=0, Runs=9192,
    ),
}

BOWLING_PRESETS = {
    "Non-bowler": dict(
        Mat=40, Inns=1, Balls=12, Runs=18, BBI_wkts=0, BBI_runs=0,
        Ave=0.0, Econ=9.0, SR=0.0, w4=0, w5=0, Wkts=0,
    ),
    "Part-timer": dict(
        Mat=12, Inns=6, Balls=138, Runs=126, BBI_wkts=1, BBI_runs=22,
        Ave=63.0, Econ=5.48, SR=69.0, w4=0, w5=0, Wkts=2,
    ),
    "Support Bowler": dict(
        Mat=35, Inns=32, Balls=1450, Runs=1220, BBI_wkts=4, BBI_runs=34,
        Ave=32.1, Econ=5.05, SR=38.2, w4=1, w5=0, Wkts=38,
    ),
    "Strike Bowler": dict(
        Mat=140, Inns=137, Balls=7200, Runs=5600, BBI_wkts=6, BBI_runs=28,
        Ave=25.8, Econ=4.67, SR=33.2, w4=7, w5=3, Wkts=217,
    ),
}


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .hero-card {
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(59, 130, 246, 0.10));
            border: 1px solid rgba(16, 185, 129, 0.35);
            margin-bottom: 1.2rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            margin: 0 0 0.35rem 0;
        }
        .hero-sub {
            font-size: 1rem;
            opacity: 0.88;
            margin: 0;
        }
        .pred-card {
            padding: 1.25rem 1.4rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.35);
            background: rgba(148, 163, 184, 0.08);
            margin-bottom: 1rem;
        }
        .tier-badge {
            display: inline-block;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.9rem;
            color: #ffffff;
            margin-bottom: 0.45rem;
        }
        .kpi-box {
            padding: 1rem 1.1rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: rgba(148, 163, 184, 0.06);
        }
        .note-box {
            padding: 0.9rem 1.1rem;
            border-left: 4px solid #10b981;
            border-radius: 6px;
            background: rgba(16, 185, 129, 0.08);
            font-size: 0.92rem;
            margin: 0.6rem 0 1rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers & Cached Loaders
# ---------------------------------------------------------------------------
def parse_high_score(value: Any) -> tuple[int, int]:
    text = str(value).strip()
    not_out = 1 if text.endswith("*") else 0
    try:
        score = int(float(text.rstrip("*").strip()))
    except ValueError:
        score = 0
    return score, not_out


def parse_best_bowling(value: Any) -> tuple[int, int]:
    text = str(value).strip()
    if "/" not in text:
        return 0, 0
    parts = text.split("/", 1)
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return 0, 0


def raw_batting_rule_tier(runs: int) -> int:
    if runs < 25:
        return 1
    if runs < 50:
        return 2
    if runs < 75:
        return 3
    if runs < 100:
        return 4
    return 5


def raw_bowling_rule_tier(wkts: int) -> int:
    if wkts <= 1:
        return 1
    if wkts <= 3:
        return 2
    return 5


@st.cache_data
def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    bat = pd.read_csv(DATA_DIR / "output.csv")
    hs_parsed = bat["HS"].apply(parse_high_score)
    bat["HS_num"] = hs_parsed.apply(lambda t: t[0])
    bat["HS_not_out"] = hs_parsed.apply(lambda t: t[1])
    bat["Player_ID"] = [f"BAT-{i + 1:03d}" for i in range(len(bat))]
    bat["Tier_Label"] = bat["output"].map(BATTING_TIER_LABELS)

    bowl = pd.read_csv(DATA_DIR / "outputB.csv")
    bbi_parsed = bowl["BBI"].apply(parse_best_bowling)
    bowl["BBI_wkts"] = bbi_parsed.apply(lambda t: t[0])
    bowl["BBI_runs"] = bbi_parsed.apply(lambda t: t[1])
    bowl["Player_ID"] = [f"BOWL-{i + 1:03d}" for i in range(len(bowl))]
    bowl["Tier_Label"] = bowl["output"].map(BOWLING_TIER_LABELS)
    return bat, bowl


@st.cache_resource
def load_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    bat_art = joblib.load(MODELS_DIR / "batting_model.joblib")
    bowl_art = joblib.load(MODELS_DIR / "bowling_model.joblib")
    with (MODELS_DIR / "metrics.json").open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    return bat_art, bowl_art, metrics


def render_chart(fig: go.Figure) -> None:
    fig.update_layout(
        template="plotly_dark" if False else "plotly",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=42, b=20),
    )
    st.plotly_chart(fig, width="stretch")


def build_percentile_radar(
    df: pd.DataFrame,
    player_values: dict[str, float],
    metrics_cols: list[str],
    labels: list[str],
    title: str,
) -> go.Figure:
    percentiles = []
    for col in metrics_cols:
        arr = df[col].to_numpy(dtype=float)
        val = float(player_values[col])
        pct = float((arr <= val).mean() * 100.0)
        percentiles.append(round(pct, 1))

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=[50.0] * len(labels) + [50.0],
            theta=labels + [labels[0]],
            fill="toself",
            fillcolor="rgba(148, 163, 184, 0.14)",
            line=dict(color="#94a3b8", dash="dash"),
            name="Dataset Median (50th pct)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=percentiles + [percentiles[0]],
            theta=labels + [labels[0]],
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.28)",
            line=dict(color="#10b981", width=2.5),
            name="Input Player",
        )
    )
    fig.update_layout(
        title=title,
        polar=dict(radialaxis=dict(visible=True, range=[0, 100], ticksuffix="%")),
        legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
        height=390,
    )
    return fig


def init_preset_state(prefix: str, preset: dict[str, Any]) -> None:
    for k, v in preset.items():
        key = f"{prefix}_{k}"
        if key not in st.session_state:
            st.session_state[key] = v


def apply_preset(prefix: str, preset: dict[str, Any]) -> None:
    for k, v in preset.items():
        st.session_state[f"{prefix}_{k}"] = v


# ---------------------------------------------------------------------------
# Load Assets
# ---------------------------------------------------------------------------
if not (MODELS_DIR / "batting_model.joblib").exists() or not (MODELS_DIR / "bowling_model.joblib").exists():
    st.error("Trained model files not found in `models/`. Run `python models/train_models.py` first.")
    st.stop()

bat_df, bowl_df = load_datasets()
bat_art, bowl_art, metrics = load_artifacts()


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏏 Cricket Rating AI")
    st.caption("ODI Batting & Bowling Tier Predictor")
    page = st.radio(
        "Navigate",
        [
            "Overview",
            "Batting Predictor",
            "Bowling Predictor",
            "Dataset Explorer",
            "Model Performance",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Loaded Models**")
    st.write(f"• Batting: `{metrics['batting']['best_model']}`")
    st.write(f"• Bowling: `{metrics['bowling']['best_model']}`")
    st.divider()
    st.caption("Source: `output.csv` & `outputB.csv` (656 ODI player records each)")


# ---------------------------------------------------------------------------
# Page: Overview
# ---------------------------------------------------------------------------
if page == "Overview":
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🏏 ODI Cricket Player Rating Dashboard</div>
            <p class="hero-sub">
                Predict batting (Tiers 1–5) and bowling (Tiers 1, 2, 5) ratings from career ODI profiles,
                benchmark players against 656 historical records, and audit model performance without data leakage.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bat_best = metrics["batting"]["model_comparison"][0]
    bowl_best = metrics["bowling"]["model_comparison"][0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Batting Records", f"{len(bat_df):,}", f"{len(bat_art['feature_cols'])} ML features")
    c2.metric(
        "Best Batting CV Macro-F1",
        f"{bat_best['cv_f1_macro_mean'] * 100:.1f}%",
        f"Test Acc {bat_best['test_accuracy'] * 100:.1f}%",
    )
    c3.metric("Bowling Records", f"{len(bowl_df):,}", f"{len(bowl_art['feature_cols'])} ML features")
    c4.metric(
        "Best Bowling CV Macro-F1",
        f"{bowl_best['cv_f1_macro_mean'] * 100:.1f}%",
        f"Test Acc {bowl_best['test_accuracy'] * 100:.1f}%",
    )

    st.markdown(
        """
        <div class="note-box">
            <strong>Data Integrity & Leakage Prevention:</strong><br/>
            Exploratory analysis showed that the raw <code>output</code> label follows exact career thresholds:
            <code>Runs</code> in <code>output.csv</code> (0–24→1, 25–49→2, 50–74→3, 75–99→4, 100+→5) and
            <code>Wkts</code> in <code>outputB.csv</code> (0–1→1, 2–3→2, 4+→5). Bowling also contains derived
            columns (<code>output1</code>, <code>output2</code>, <code>output3</code>, <code>output5</code>).
            All threshold/derived columns are <strong>excluded from ML training</strong> so models genuinely learn
            from player profile stats.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns(2)
    with col_l:
        bat_counts = bat_df["output"].value_counts().sort_index().reset_index()
        bat_counts.columns = ["Tier", "Players"]
        bat_counts["Tier_Str"] = bat_counts["Tier"].apply(lambda t: f"Tier {t}")
        fig_bat = px.bar(
            bat_counts,
            x="Tier_Str",
            y="Players",
            color="Tier_Str",
            text="Players",
            title="Batting Rating Tier Distribution (output.csv)",
            color_discrete_sequence=[BATTING_TIER_COLORS[t] for t in bat_counts["Tier"]],
        )
        fig_bat.update_layout(showlegend=False, xaxis_title="", yaxis_title="Number of Players", height=360)
        fig_bat.update_traces(textposition="outside")
        render_chart(fig_bat)

    with col_r:
        bowl_counts = bowl_df["output"].value_counts().sort_index().reset_index()
        bowl_counts.columns = ["Tier", "Players"]
        bowl_counts["Tier_Str"] = bowl_counts["Tier"].apply(lambda t: f"Tier {t}")
        fig_bowl = px.bar(
            bowl_counts,
            x="Tier_Str",
            y="Players",
            color="Tier_Str",
            text="Players",
            title="Bowling Rating Tier Distribution (outputB.csv)",
            color_discrete_sequence=[BOWLING_TIER_COLORS[t] for t in bowl_counts["Tier"]],
        )
        fig_bowl.update_layout(showlegend=False, xaxis_title="", yaxis_title="Number of Players", height=360)
        fig_bowl.update_traces(textposition="outside")
        render_chart(fig_bowl)

    st.subheader("Quick Start")
    st.markdown(
        """
        - Open **Batting Predictor** or **Bowling Predictor** to test player stats (or click a preset profile).
        - Open **Dataset Explorer** to filter players, inspect correlations, and download cleaned CSV data.
        - Open **Model Performance** to compare Random Forest, Extra Trees, Gradient Boosting, and Logistic Regression.
        """
    )


# ---------------------------------------------------------------------------
# Page: Batting Predictor
# ---------------------------------------------------------------------------
elif page == "Batting Predictor":
    st.title("🏏 Batting Rating Predictor")
    st.caption(
        f"Model: **{bat_art['best_model_name']}** trained on career profile features "
        "(`Runs` excluded to prevent rule leakage)."
    )

    init_preset_state("bat", BATTING_PRESETS["All-rounder"])

    st.markdown("**Quick Presets:**")
    pcols = st.columns(len(BATTING_PRESETS))
    for col, (name, preset) in zip(pcols, BATTING_PRESETS.items()):
        col.button(name, key=f"bat_btn_{name}", on_click=apply_preset, args=("bat", preset), width="stretch")

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.subheader("Enter Player Batting Stats")
        with st.expander("Career Volume", expanded=True):
            c1, c2, c3 = st.columns(3)
            mat = c1.number_input("Matches (Mat)", min_value=1, max_value=500, step=1, key="bat_Mat")
            inns = c2.number_input("Innings (Inns)", min_value=0, max_value=500, step=1, key="bat_Inns")
            no = c3.number_input("Not Outs (NO)", min_value=0, max_value=300, step=1, key="bat_NO")

        with st.expander("Batting Rates & High Score", expanded=True):
            c1, c2, c3 = st.columns(3)
            ave = c1.number_input("Average (Ave)", min_value=0.0, max_value=200.0, step=0.5, key="bat_Ave")
            bf = c2.number_input("Balls Faced (BF)", min_value=0, max_value=20000, step=10, key="bat_BF")
            sr = c3.number_input("Strike Rate (SR)", min_value=0.0, max_value=300.0, step=0.5, key="bat_SR")

            c4, c5 = st.columns(2)
            hs_num = c4.number_input("High Score (HS)", min_value=0, max_value=300, step=1, key="bat_HS_num")
            hs_not_out = c5.selectbox(
                "HS Not Out (*)?",
                options=[0, 1],
                format_func=lambda v: "Yes (*)" if v == 1 else "No",
                key="bat_HS_not_out",
            )

        with st.expander("Milestones, Boundaries & Fielding", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            f100 = c1.number_input("100s", min_value=0, max_value=100, step=1, key="bat_f100")
            f50 = c2.number_input("50s", min_value=0, max_value=150, step=1, key="bat_f50")
            f4s = c3.number_input("4s", min_value=0, max_value=2500, step=1, key="bat_f4s")
            f6s = c4.number_input("6s", min_value=0, max_value=600, step=1, key="bat_f6s")

            c5, c6, c7 = st.columns(3)
            ct = c5.number_input("Catches (Ct)", min_value=0, max_value=500, step=1, key="bat_Ct")
            st_cnt = c6.number_input("Stumpings (St)", min_value=0, max_value=200, step=1, key="bat_St")
            runs_check = c7.number_input(
                "Runs (rule check only)",
                min_value=0,
                max_value=20000,
                step=10,
                key="bat_Runs",
                help="Not passed to the ML model. Used only to compare with the raw dataset Runs bucket rule.",
            )

    input_row = {
        "Mat": mat,
        "Inns": inns,
        "NO": no,
        "HS_num": hs_num,
        "HS_not_out": hs_not_out,
        "Ave": ave,
        "BF": bf,
        "SR": sr,
        "100": f100,
        "50": f50,
        "4s": f4s,
        "6s": f6s,
        "Ct": ct,
        "St": st_cnt,
    }
    X_in = pd.DataFrame([input_row])[bat_art["feature_cols"]]
    pipe = bat_art["pipeline"]
    pred_tier = int(pipe.predict(X_in)[0])
    probs = pipe.predict_proba(X_in)[0]
    classes = [int(c) for c in bat_art["classes"]]
    conf = float(probs[classes.index(pred_tier)] * 100.0)
    rule_tier = raw_batting_rule_tier(int(runs_check))

    with right_col:
        st.subheader("Prediction Result")
        badge_color = BATTING_TIER_COLORS.get(pred_tier, "#10b981")
        st.markdown(
            f"""
            <div class="pred-card">
                <span class="tier-badge" style="background:{badge_color};">
                    {BATTING_TIER_LABELS[pred_tier]}
                </span>
                <div style="font-size:1.85rem;font-weight:800;">Confidence: {conf:.1f}%</div>
                <div style="opacity:0.85;margin-top:0.25rem;">
                    ML profile prediction based on 14 career stats (excluding <code>Runs</code>).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("ML Predicted Tier", f"Tier {pred_tier}")
        m2.metric("Raw Runs Rule Tier", f"Tier {rule_tier}", f"{runs_check:,} Runs")
        m3.metric("Implied Est. Runs", f"{int(round(bf * sr / 100)):,}", "BF × SR / 100")

        if pred_tier == rule_tier:
            st.success(f"Agreement: Both the ML profile model and the raw Runs rule place this player in **Tier {pred_tier}**.")
        else:
            st.info(
                f"Comparison: The ML profile suggests **Tier {pred_tier}** while the raw `Runs` threshold ({runs_check:,}) "
                f"maps to **Tier {rule_tier}**."
            )

        prob_df = pd.DataFrame(
            {
                "Tier": [f"Tier {c}" for c in classes],
                "Probability (%)": [round(float(p * 100), 2) for p in probs],
                "Color": [BATTING_TIER_COLORS[c] for c in classes],
            }
        )
        fig_prob = px.bar(
            prob_df,
            x="Probability (%)",
            y="Tier",
            orientation="h",
            text="Probability (%)",
            title="Class Probability Breakdown",
            color="Tier",
            color_discrete_sequence=prob_df["Color"].tolist(),
        )
        fig_prob.update_layout(showlegend=False, xaxis_range=[0, 105], yaxis_title="", height=270)
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        render_chart(fig_prob)

        radar_fig = build_percentile_radar(
            bat_df,
            input_row,
            ["Mat", "Ave", "SR", "HS_num", "BF", "4s", "6s"],
            ["Matches", "Average", "Strike Rate", "High Score", "Balls Faced", "4s", "6s"],
            "Percentile Rank vs. 656 ODI Batters",
        )
        render_chart(radar_fig)

    st.divider()
    st.subheader("Top 5 Most Similar ODI Batting Profiles")
    X_scaled = bat_art["scaler"].transform(X_in)
    dists, indices = bat_art["nn_model"].kneighbors(X_scaled, n_neighbors=5)
    peers = bat_df.iloc[indices[0]][
        ["Player_ID", "Mat", "Inns", "Runs", "HS", "Ave", "SR", "100", "50", "4s", "6s", "output"]
    ].copy()
    peers.insert(1, "Distance", np.round(dists[0], 2))
    peers = peers.rename(columns={"output": "Tier"})
    st.dataframe(peers, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Page: Bowling Predictor
# ---------------------------------------------------------------------------
elif page == "Bowling Predictor":
    st.title("🎯 Bowling Rating Predictor")
    st.caption(
        f"Model: **{bowl_art['best_model_name']}** trained on leak-free bowling features "
        "(`Wkts` and `output1/2/3/5` excluded)."
    )

    init_preset_state("bowl", BOWLING_PRESETS["Support Bowler"])

    st.markdown("**Quick Presets:**")
    pcols = st.columns(len(BOWLING_PRESETS))
    for col, (name, preset) in zip(pcols, BOWLING_PRESETS.items()):
        col.button(name, key=f"bowl_btn_{name}", on_click=apply_preset, args=("bowl", preset), width="stretch")

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.subheader("Enter Player Bowling Stats")
        with st.expander("Match & Bowling Volume", expanded=True):
            c1, c2 = st.columns(2)
            mat = c1.number_input("Matches (Mat)", min_value=1, max_value=500, step=1, key="bowl_Mat")
            inns = c2.number_input("Bowling Innings (Inns)", min_value=0, max_value=400, step=1, key="bowl_Inns")
            c3, c4 = st.columns(2)
            balls = c3.number_input("Balls Bowled (Balls)", min_value=0, max_value=20000, step=6, key="bowl_Balls")
            runs = c4.number_input("Runs Conceded (Runs)", min_value=0, max_value=20000, step=10, key="bowl_Runs")

        with st.expander("Effectiveness & Best Figures", expanded=True):
            c1, c2, c3 = st.columns(3)
            ave = c1.number_input("Bowling Ave", min_value=0.0, max_value=300.0, step=0.5, key="bowl_Ave")
            econ = c2.number_input("Economy (Econ)", min_value=0.0, max_value=25.0, step=0.1, key="bowl_Econ")
            sr = c3.number_input("Strike Rate (SR)", min_value=0.0, max_value=300.0, step=0.5, key="bowl_SR")

            c4, c5 = st.columns(2)
            bbi_wkts = c4.number_input("BBI Wickets", min_value=0, max_value=10, step=1, key="bowl_BBI_wkts")
            bbi_runs = c5.number_input("BBI Runs", min_value=0, max_value=120, step=1, key="bowl_BBI_runs")

        with st.expander("Hauls & Rule Check", expanded=True):
            c1, c2, c3 = st.columns(3)
            w4 = c1.number_input("4-Wicket Hauls (4w)", min_value=0, max_value=50, step=1, key="bowl_w4")
            w5 = c2.number_input("5-Wicket Hauls (5w)", min_value=0, max_value=50, step=1, key="bowl_w5")
            wkts_check = c3.number_input(
                "Wkts (rule check only)",
                min_value=0,
                max_value=600,
                step=1,
                key="bowl_Wkts",
                help="Not passed to the ML model. Used only to compare with the raw dataset Wkts bucket rule.",
            )

    input_row = {
        "Mat": mat,
        "Inns": inns,
        "Balls": balls,
        "Runs": runs,
        "BBI_wkts": bbi_wkts,
        "BBI_runs": bbi_runs,
        "Ave": ave,
        "Econ": econ,
        "SR": sr,
        "4w": w4,
        "5w": w5,
    }
    X_in = pd.DataFrame([input_row])[bowl_art["feature_cols"]]
    pipe = bowl_art["pipeline"]
    pred_tier = int(pipe.predict(X_in)[0])
    probs = pipe.predict_proba(X_in)[0]
    classes = [int(c) for c in bowl_art["classes"]]
    conf = float(probs[classes.index(pred_tier)] * 100.0)
    rule_tier = raw_bowling_rule_tier(int(wkts_check))

    with right_col:
        st.subheader("Prediction Result")
        badge_color = BOWLING_TIER_COLORS.get(pred_tier, "#10b981")
        st.markdown(
            f"""
            <div class="pred-card">
                <span class="tier-badge" style="background:{badge_color};">
                    {BOWLING_TIER_LABELS[pred_tier]}
                </span>
                <div style="font-size:1.85rem;font-weight:800;">Confidence: {conf:.1f}%</div>
                <div style="opacity:0.85;margin-top:0.25rem;">
                    ML profile prediction based on 11 leak-free bowling stats.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        overs = balls / 6.0 if balls > 0 else 0.0
        m1, m2, m3 = st.columns(3)
        m1.metric("ML Predicted Tier", f"Tier {pred_tier}")
        m2.metric("Raw Wkts Rule Tier", f"Tier {rule_tier}", f"{wkts_check} Wkts")
        m3.metric("Overs Bowled", f"{overs:.1f}", f"BBI {bbi_wkts}/{bbi_runs}" if bbi_wkts > 0 else "BBI 0")

        if pred_tier == rule_tier:
            st.success(f"Agreement: Both the ML profile model and the raw Wkts rule place this bowler in **Tier {pred_tier}**.")
        else:
            st.info(
                f"Comparison: The ML profile suggests **Tier {pred_tier}** while the raw `Wkts` threshold ({wkts_check}) "
                f"maps to **Tier {rule_tier}**."
            )

        prob_df = pd.DataFrame(
            {
                "Tier": [f"Tier {c}" for c in classes],
                "Probability (%)": [round(float(p * 100), 2) for p in probs],
                "Color": [BOWLING_TIER_COLORS[c] for c in classes],
            }
        )
        fig_prob = px.bar(
            prob_df,
            x="Probability (%)",
            y="Tier",
            orientation="h",
            text="Probability (%)",
            title="Class Probability Breakdown",
            color="Tier",
            color_discrete_sequence=prob_df["Color"].tolist(),
        )
        fig_prob.update_layout(showlegend=False, xaxis_range=[0, 105], yaxis_title="", height=250)
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        render_chart(fig_prob)

        radar_fig = build_percentile_radar(
            bowl_df,
            input_row,
            ["Mat", "Inns", "Balls", "Runs", "BBI_wkts", "4w", "5w"],
            ["Matches", "Innings", "Balls", "Runs Conc.", "BBI Wkts", "4w", "5w"],
            "Percentile Rank vs. 656 ODI Bowlers",
        )
        render_chart(radar_fig)

    st.divider()
    st.subheader("Top 5 Most Similar ODI Bowling Profiles")
    X_scaled = bowl_art["scaler"].transform(X_in)
    dists, indices = bowl_art["nn_model"].kneighbors(X_scaled, n_neighbors=5)
    peers = bowl_df.iloc[indices[0]][
        ["Player_ID", "Mat", "Inns", "Balls", "Runs", "Wkts", "BBI", "Ave", "Econ", "SR", "4w", "5w", "output"]
    ].copy()
    peers.insert(1, "Distance", np.round(dists[0], 2))
    peers = peers.rename(columns={"output": "Tier"})
    st.dataframe(peers, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Page: Dataset Explorer
# ---------------------------------------------------------------------------
elif page == "Dataset Explorer":
    st.title("📊 Dataset Explorer")
    tab_bat, tab_bowl = st.tabs(["Batting Dataset (output.csv)", "Bowling Dataset (outputB.csv)"])

    with tab_bat:
        f1, f2, f3 = st.columns([1.1, 1.2, 1.2])
        tiers = f1.multiselect("Filter Tiers", options=[1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5], key="exp_bat_tiers")
        min_mat, max_mat = f2.slider(
            "Matches Range",
            int(bat_df["Mat"].min()),
            int(bat_df["Mat"].max()),
            (int(bat_df["Mat"].min()), int(bat_df["Mat"].max())),
            key="exp_bat_mat",
        )
        min_runs, max_runs = f3.slider(
            "Runs Range",
            int(bat_df["Runs"].min()),
            int(bat_df["Runs"].max()),
            (int(bat_df["Runs"].min()), int(bat_df["Runs"].max())),
            key="exp_bat_runs",
        )
        filt = bat_df[
            bat_df["output"].isin(tiers)
            & bat_df["Mat"].between(min_mat, max_mat)
            & bat_df["Runs"].between(min_runs, max_runs)
        ]

        st.caption(f"Showing **{len(filt)}** of {len(bat_df)} batting records")
        sc1, sc2 = st.columns([1, 2.2])
        num_cols = ["Mat", "Inns", "NO", "Runs", "HS_num", "Ave", "BF", "SR", "100", "50", "4s", "6s", "Ct", "St"]
        with sc1:
            x_axis = st.selectbox("X Axis", num_cols, index=num_cols.index("BF"), key="bat_x")
            y_axis = st.selectbox("Y Axis", num_cols, index=num_cols.index("Runs"), key="bat_y")
            log_x = st.checkbox("Log scale X", value=False, key="bat_logx")
            log_y = st.checkbox("Log scale Y", value=False, key="bat_logy")
        with sc2:
            fig_sc = px.scatter(
                filt,
                x=x_axis,
                y=y_axis,
                color=filt["output"].astype(str),
                hover_data=["Player_ID", "Mat", "Runs", "Ave", "SR", "HS"],
                title=f"Batting: {y_axis} vs {x_axis}",
                labels={"color": "Tier"},
                log_x=log_x,
                log_y=log_y,
                height=390,
            )
            render_chart(fig_sc)

        corr = filt[num_cols + ["output"]].corr(numeric_only=True).round(2)
        fig_corr = px.imshow(corr, text_auto=True, aspect="auto", title="Batting Feature Correlation Heatmap", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        fig_corr.update_layout(height=480)
        render_chart(fig_corr)

        display_cols = ["Player_ID", "Mat", "Inns", "NO", "Runs", "HS", "Ave", "BF", "SR", "100", "50", "4s", "6s", "Ct", "St", "output"]
        st.dataframe(filt[display_cols], hide_index=True, width="stretch")
        st.download_button(
            "Download Filtered Batting CSV",
            filt[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="filtered_odi_batting.csv",
            mime="text/csv",
        )

    with tab_bowl:
        f1, f2, f3 = st.columns([1.1, 1.2, 1.2])
        tiers_b = f1.multiselect("Filter Tiers", options=[1, 2, 5], default=[1, 2, 5], key="exp_bowl_tiers")
        min_mat_b, max_mat_b = f2.slider(
            "Matches Range",
            int(bowl_df["Mat"].min()),
            int(bowl_df["Mat"].max()),
            (int(bowl_df["Mat"].min()), int(bowl_df["Mat"].max())),
            key="exp_bowl_mat",
        )
        min_wkts_b, max_wkts_b = f3.slider(
            "Wickets Range",
            int(bowl_df["Wkts"].min()),
            int(bowl_df["Wkts"].max()),
            (int(bowl_df["Wkts"].min()), int(bowl_df["Wkts"].max())),
            key="exp_bowl_wkts",
        )
        filt_b = bowl_df[
            bowl_df["output"].isin(tiers_b)
            & bowl_df["Mat"].between(min_mat_b, max_mat_b)
            & bowl_df["Wkts"].between(min_wkts_b, max_wkts_b)
        ]

        st.caption(f"Showing **{len(filt_b)}** of {len(bowl_df)} bowling records")
        sc1, sc2 = st.columns([1, 2.2])
        num_cols_b = ["Mat", "Inns", "Balls", "Runs", "Wkts", "BBI_wkts", "Ave", "Econ", "SR", "4w", "5w"]
        with sc1:
            x_axis_b = st.selectbox("X Axis", num_cols_b, index=num_cols_b.index("Balls"), key="bowl_x")
            y_axis_b = st.selectbox("Y Axis", num_cols_b, index=num_cols_b.index("Wkts"), key="bowl_y")
            log_xb = st.checkbox("Log scale X", value=False, key="bowl_logx")
            log_yb = st.checkbox("Log scale Y", value=False, key="bowl_logy")
        with sc2:
            fig_sc_b = px.scatter(
                filt_b,
                x=x_axis_b,
                y=y_axis_b,
                color=filt_b["output"].astype(str),
                hover_data=["Player_ID", "Mat", "Balls", "Wkts", "BBI", "Econ", "Ave"],
                title=f"Bowling: {y_axis_b} vs {x_axis_b}",
                labels={"color": "Tier"},
                log_x=log_xb,
                log_y=log_yb,
                height=390,
            )
            render_chart(fig_sc_b)

        corr_b = filt_b[num_cols_b + ["output"]].corr(numeric_only=True).round(2)
        fig_corr_b = px.imshow(corr_b, text_auto=True, aspect="auto", title="Bowling Feature Correlation Heatmap", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        fig_corr_b.update_layout(height=460)
        render_chart(fig_corr_b)

        display_cols_b = ["Player_ID", "Mat", "Inns", "Balls", "Runs", "Wkts", "BBI", "Ave", "Econ", "SR", "4w", "5w", "output"]
        st.dataframe(filt_b[display_cols_b], hide_index=True, width="stretch")
        st.download_button(
            "Download Filtered Bowling CSV",
            filt_b[display_cols_b].to_csv(index=False).encode("utf-8"),
            file_name="filtered_odi_bowling.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Page: Model Performance
# ---------------------------------------------------------------------------
elif page == "Model Performance":
    st.title("🧪 Model Performance & Evaluation")
    st.caption("5-fold Stratified Cross-Validation & 80/20 stratified holdout split (leak-free feature sets).")

    def render_model_tab(section_key: str, label: str, rule_note: str) -> None:
        m = metrics[section_key]
        st.markdown(f"<div class='note-box'>{rule_note}</div>", unsafe_allow_html=True)

        comp_df = pd.DataFrame(m["model_comparison"])
        best_row = comp_df.iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Selected Model", m["best_model"])
        k2.metric("CV Accuracy", f"{best_row['cv_accuracy_mean'] * 100:.2f}%", f"± {best_row['cv_accuracy_std'] * 100:.2f}%")
        k3.metric("CV Macro-F1", f"{best_row['cv_f1_macro_mean'] * 100:.2f}%", f"± {best_row['cv_f1_macro_std'] * 100:.2f}%")
        k4.metric("Holdout Test Macro-F1", f"{best_row['test_f1_macro'] * 100:.2f}%", f"Acc {best_row['test_accuracy'] * 100:.2f}%")

        st.subheader("Model Comparison")
        melted = comp_df.melt(
            id_vars="model",
            value_vars=["cv_accuracy_mean", "cv_f1_macro_mean", "test_accuracy", "test_f1_macro"],
            var_name="Metric",
            value_name="Score",
        )
        metric_labels = {
            "cv_accuracy_mean": "CV Accuracy",
            "cv_f1_macro_mean": "CV Macro-F1",
            "test_accuracy": "Test Accuracy",
            "test_f1_macro": "Test Macro-F1",
        }
        melted["Metric"] = melted["Metric"].map(metric_labels)
        fig_comp = px.bar(
            melted,
            x="model",
            y="Score",
            color="Metric",
            barmode="group",
            title=f"{label} Model Benchmark",
            range_y=[0, 1.08],
            height=360,
        )
        fig_comp.update_layout(xaxis_title="", yaxis_tickformat=".0%")
        render_chart(fig_comp)

        st.dataframe(comp_df, hide_index=True, width="stretch")

        c_left, c_right = st.columns(2)
        with c_left:
            class_labels = [f"Tier {c}" for c in m["classes"]]
            cm_arr = np.asarray(m["confusion_matrix"])
            fig_cm = px.imshow(
                cm_arr,
                x=class_labels,
                y=class_labels,
                text_auto=True,
                color_continuous_scale="Greens",
                title=f"Holdout Confusion Matrix ({m['best_model']})",
                labels=dict(x="Predicted", y="Actual", color="Count"),
                height=380,
            )
            render_chart(fig_cm)

        with c_right:
            fi_df = pd.DataFrame(
                list(m["feature_importance"].items()),
                columns=["Feature", "Importance"],
            ).sort_values("Importance", ascending=True)
            fig_fi = px.bar(
                fi_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title=f"Feature Importance ({m['best_model']})",
                color="Importance",
                color_continuous_scale="Tealgrn",
                height=380,
            )
            fig_fi.update_layout(coloraxis_showscale=False, yaxis_title="")
            render_chart(fig_fi)

        st.subheader("Per-Class Classification Report (Holdout Set)")
        report_rows = []
        for cls in m["classes"]:
            stats = m["classification_report"].get(str(cls), {})
            report_rows.append(
                {
                    "Tier": f"Tier {cls}",
                    "Precision": round(float(stats.get("precision", 0.0)), 4),
                    "Recall": round(float(stats.get("recall", 0.0)), 4),
                    "F1-Score": round(float(stats.get("f1-score", 0.0)), 4),
                    "Support": int(stats.get("support", 0)),
                }
            )
        st.dataframe(pd.DataFrame(report_rows), hide_index=True, width="stretch")

    t1, t2 = st.tabs(["Batting Model", "Bowling Model"])
    with t1:
        render_model_tab("batting", "Batting", metrics["notes"]["batting_rule"])
    with t2:
        render_model_tab("bowling", "Bowling", metrics["notes"]["bowling_rule"])
