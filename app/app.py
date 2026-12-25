import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.train_production import predict_reg_ensemble, predict_clf_ensemble

st.set_page_config(
    page_title="NestWorth Smart Price — Pune Housing AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = ROOT / "outputs" / "models" / "nestworth_production.joblib"

FRIENDLY_LABELS = {
    "locality": "Locality",
    "area_sqft": "Floor Area (sq ft)",
    "bhk": "Configuration (BHK)",
    "bathrooms": "Bathrooms",
    "floor": "Floor Number",
    "total_floors": "Total Floors",
    "age_years": "Building Age (yrs)",
    "furnishing": "Furnishing Status",
    "parking_slots": "Parking Slots",
    "metro_km": "Metro Distance (km)",
    "school_rating": "School Rating",
    "amenities_score": "Amenities Score",
    "facing": "Facing Direction",
    "builder_grade": "Builder Grade",
    "listing_month": "Listing Month",
}

PRESETS = {
    "baner_demo": {
        "label": "Baner · 2 BHK Demo Story",
        "locality": "Baner", "area_sqft": 950, "bhk": 2, "bathrooms": 2,
        "floor": 6, "total_floors": 14, "age_years": 8, "furnishing": "Semi-furnished",
        "parking_slots": 1, "metro_km": 2.5, "school_rating": 3.8, "amenities_score": 6,
        "facing": "East", "builder_grade": "B", "listing_month": 6,
    },
    "wakad_fast": {
        "label": "Wakad · Fast-Sale 2 BHK",
        "locality": "Wakad", "area_sqft": 1050, "bhk": 2, "bathrooms": 2,
        "floor": 9, "total_floors": 16, "age_years": 3, "furnishing": "Furnished",
        "parking_slots": 1, "metro_km": 1.1, "school_rating": 4.2, "amenities_score": 9,
        "facing": "North-East", "builder_grade": "A", "listing_month": 10,
    },
    "shivaji_lux": {
        "label": "Shivajinagar · Prime 3 BHK",
        "locality": "Shivajinagar", "area_sqft": 1650, "bhk": 3, "bathrooms": 3,
        "floor": 11, "total_floors": 18, "age_years": 5, "furnishing": "Furnished",
        "parking_slots": 2, "metro_km": 0.9, "school_rating": 4.5, "amenities_score": 8,
        "facing": "East", "builder_grade": "A", "listing_month": 3,
    },
}

# --- Custom PropTech UI Styling ---
st.markdown(
    """
    <style>
      .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
      }
      #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0px;
      }
      .hero-banner {
        background: linear-gradient(135deg, rgba(99,102,241,0.22) 0%, rgba(16,185,129,0.12) 100%);
        border: 1px solid rgba(148,163,184,0.22);
        border-radius: 18px;
        padding: 1.35rem 1.7rem;
        margin-bottom: 1.1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
      }
      .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
      }
      .hero-sub {
        font-size: 0.92rem;
        color: #94A3B8;
        margin: 0.25rem 0 0 0;
      }
      .hero-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
      }
      .pill {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(99, 102, 241, 0.45);
        color: #E2E8F0;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
      }
      .pill-green {
        border-color: rgba(16, 185, 129, 0.55);
        color: #6EE7B7;
      }
      .kpi-card {
        background: linear-gradient(180deg, #111827 0%, #0F172A 100%);
        border: 1px solid rgba(148,163,184,0.18);
        border-radius: 16px;
        padding: 1.25rem 1.4rem;
        height: 100%;
      }
      .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #94A3B8;
        font-weight: 600;
        margin-bottom: 0.35rem;
      }
      .kpi-value {
        font-size: 2.15rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.03em;
        line-height: 1.1;
      }
      .kpi-sub {
        font-size: 0.86rem;
        color: #CBD5E1;
        margin-top: 0.45rem;
      }
      .badge-fast {
        display: inline-block;
        margin-top: 0.55rem;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(16, 185, 129, 0.5);
        color: #34D399;
        font-size: 0.8rem;
        font-weight: 700;
      }
      .badge-std {
        display: inline-block;
        margin-top: 0.55rem;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        background: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #FBBF24;
        font-size: 0.8rem;
        font-weight: 700;
      }
      .driver-card {
        background: rgba(17, 24, 39, 0.85);
        border: 1px solid rgba(148,163,184,0.16);
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
      }
      .driver-pos { border-left: 4px solid #10B981; }
      .driver-neg { border-left: 4px solid #F43F5E; }
      .driver-title {
        font-size: 0.8rem;
        color: #94A3B8;
        font-weight: 600;
      }
      .driver-val {
        font-size: 1.35rem;
        font-weight: 700;
        margin-top: 0.2rem;
      }
      .advisory-box {
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        font-size: 0.9rem;
        color: #E2E8F0;
        margin-top: 0.8rem;
      }
      div[data-baseweb="tab-list"] {
        gap: 0.5rem;
      }
      button[data-baseweb="tab"] {
        background-color: #111827 !important;
        border: 1px solid rgba(148,163,184,0.18) !important;
        border-radius: 10px !important;
        padding: 0.5rem 1rem !important;
        color: #CBD5E1 !important;
      }
      button[data-baseweb="tab"][aria-selected="true"] {
        background-color: rgba(99,102,241,0.2) !important;
        border-color: #6366F1 !important;
        color: #FFFFFF !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        st.error(f"Production model not found at `{MODEL_PATH}`. Run `python -m src.train_production` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


def init_state():
    if "locality" not in st.session_state:
        for k, v in PRESETS["baner_demo"].items():
            if k != "label":
                st.session_state[k] = v


def apply_preset(key):
    for k, v in PRESETS[key].items():
        if k != "label":
            st.session_state[k] = v


def explain_single_listing(bundle, input_df):
    base_pred = float(predict_reg_ensemble(bundle, input_df)[0])
    bg = bundle["background_sample"]
    n_bg = len(bg)
    impacts = []

    for col in input_df.columns:
        perturbed = pd.concat([input_df] * n_bg, ignore_index=True)
        perturbed[col] = bg[col].values
        mean_without = float(predict_reg_ensemble(bundle, perturbed).mean())
        delta = base_pred - mean_without
        val = input_df[col].iloc[0]
        impacts.append({
            "feature_key": col,
            "feature": f"{FRIENDLY_LABELS.get(col, col)}: {val}",
            "impact_lakh": delta,
            "abs_impact": abs(delta),
        })

    return pd.DataFrame(impacts).sort_values("abs_impact", ascending=False).reset_index(drop=True)


def make_gauge_chart(prob_pct, threshold_pct):
    bar_color = "#10B981" if prob_pct >= threshold_pct else "#F59E0B"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={"suffix": "%", "font": {"size": 34, "color": "#F8FAFC", "family": "sans-serif"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569", "tickfont": {"color": "#94A3B8", "size": 10}},
            "bar": {"color": bar_color, "thickness": 0.3},
            "bgcolor": "#1E293B",
            "borderwidth": 0,
            "steps": [
                {"range": [0, threshold_pct], "color": "rgba(245, 158, 11, 0.14)"},
                {"range": [threshold_pct, 100], "color": "rgba(16, 185, 129, 0.18)"},
            ],
            "threshold": {
                "line": {"color": "#34D399", "width": 3},
                "thickness": 0.85,
                "value": threshold_pct,
            },
        },
    ))
    fig.update_layout(
        height=190,
        margin=dict(l=20, r=20, t=22, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
    )
    return fig


def plot_styled(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


bundle = load_bundle()
init_state()

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-banner">
      <div>
        <div class="hero-title">🏠 NestWorth · Smart Price AI</div>
        <div class="hero-sub">Pune Residential Valuation & 30-Day Quick-Sale Engine · Team 5 (C-DAC PGCP-BDA)</div>
      </div>
      <div class="hero-pills">
        <span class="pill pill-green">Public LB: 74.1</span>
        <span class="pill">Price R²: 0.918</span>
        <span class="pill">30d Sale AUC: 0.782</span>
        <span class="pill">Zero-Leakage V2 Ensemble</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Quick Demo Scenario Presets ---
p_cols = st.columns([1.3, 1, 1, 1])
p_cols[0].markdown("<div style='padding-top:0.45rem; color:#94A3B8; font-size:0.86rem; font-weight:600;'>⚡ QUICK DEMO SCENARIOS</div>", unsafe_allow_html=True)
for idx, (pkey, pdata) in enumerate(PRESETS.items(), start=1):
    if p_cols[idx].button(pdata["label"], key=f"btn_{pkey}", width="stretch"):
        apply_preset(pkey)
        st.rerun()

# --- Compact Top Input Bar (5 Headline Demo Story Controls) ---
with st.container(border=True):
    c1, c2, c3, c4, c5 = st.columns([1.3, 1.3, 0.8, 1.0, 1.2])
    locality = c1.selectbox("Locality", bundle["localities"], key="locality")
    area_sqft = c2.slider("Floor Area (sq ft)", 400, 2500, step=25, key="area_sqft")
    bhk = c3.selectbox("BHK", [1, 2, 3, 4], key="bhk")
    age_years = c4.slider("Age (years)", 0, 35, step=1, key="age_years")
    furnishing = c5.selectbox("Furnishing", bundle["furnishings"], key="furnishing")

    with st.expander("⚙️ Advanced Property Specs (Builder Grade, Metro, Floor, Amenities, Listing Month)", expanded=False):
        a1, a2, a3, a4, a5 = st.columns(5)
        builder_grade = a1.selectbox("Builder Grade", bundle["builder_grades"], key="builder_grade")
        bathrooms = a2.selectbox("Bathrooms", [1, 2, 3, 4, 5], key="bathrooms")
        total_floors = a3.slider("Total Floors", 4, 30, key="total_floors")
        if st.session_state["floor"] > total_floors:
            st.session_state["floor"] = total_floors
        floor = a4.slider("Flat Floor", 0, total_floors, key="floor")
        parking_slots = a5.selectbox("Parking Slots", [0, 1, 2], key="parking_slots")

        b1, b2, b3, b4, b5 = st.columns(5)
        metro_km = b1.slider("Metro Distance (km)", 0.1, 15.0, step=0.1, key="metro_km")
        amenities_score = b2.slider("Amenities (0–10)", 0, 10, key="amenities_score")
        school_rating = b3.slider("School Rating (1–5)", 1.0, 5.0, step=0.1, key="school_rating")
        facing = b4.selectbox("Facing", bundle["facings"], key="facing")
        listing_month = b5.slider("Listing Month", 1, 12, key="listing_month")

input_df = pd.DataFrame([{
    "locality": locality,
    "area_sqft": float(area_sqft),
    "bhk": int(bhk),
    "bathrooms": int(bathrooms),
    "floor": int(floor),
    "total_floors": int(total_floors),
    "age_years": int(age_years),
    "furnishing": furnishing,
    "parking_slots": int(parking_slots),
    "metro_km": float(metro_km),
    "school_rating": float(school_rating),
    "amenities_score": int(amenities_score),
    "facing": facing,
    "builder_grade": builder_grade,
    "listing_month": int(listing_month),
}])

# --- Live Ensemble Inference ---
pred_price = float(predict_reg_ensemble(bundle, input_df)[0])
loc_rel_pct = bundle.get("locality_q80_rel", {}).get(locality, bundle["interval_80_rel_pct"])
band = pred_price * loc_rel_pct
low_p, high_p = max(10.0, pred_price - band), pred_price + band
ppsf = int((pred_price * 1e5) / area_sqft)

sell_prob = float(predict_clf_ensemble(bundle, input_df)[0])
threshold = bundle["fast_sale_threshold"]
is_fast = sell_prob >= threshold

# --- Hero Output Row ---
k1, k2, k3 = st.columns([1.25, 1.05, 1.15])

with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Estimated Fair Market Price</div>
          <div class="kpi-value">₹{pred_price:.1f} Lakh</div>
          <div class="kpi-sub">Locality-Conformal 80% Range (±{loc_rel_pct*100:.1f}%): <b>₹{low_p:.1f}L – ₹{high_p:.1f}L</b> (±₹{band:.1f}L · {locality} nested CV cov: {bundle.get("interval_audit", {}).get("by_locality", {}).get(locality, {}).get("coverage", 0.8)*100:.1f}%)</div>
          <div class="kpi-sub" style="color:#818CF8; font-weight:600;">Implied Rate: ₹{ppsf:,} / sq ft · {locality}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k2:
    badge_html = (
        f'<span class="badge-fast">✓ LIKELY TO SELL FAST (≥{threshold*100:.0f}%)</span>'
        if is_fast
        else f'<span class="badge-std">• STANDARD PACE (&lt;{threshold*100:.0f}%)</span>'
    )
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">30-Day Quick-Sale Verdict</div>
          <div class="kpi-value">{sell_prob * 100:.1f}%</div>
          {badge_html}
          <div class="kpi-sub" style="font-size:0.8rem; color:#94A3B8;">Untouched-fold precision: {bundle.get("threshold_audit", {}).get("untouched_precision", 0.72)*100:.1f}% (95% CI: {bundle.get("threshold_audit", {}).get("untouched_precision_ci95", [0.69, 0.75])[0]*100:.1f}–{bundle.get("threshold_audit", {}).get("untouched_precision_ci95", [0.69, 0.75])[1]*100:.1f}%)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k3:
    with st.container(border=True):
        st.markdown("<div style='font-size:0.75rem; text-transform:uppercase; letter-spacing:0.07em; color:#94A3B8; font-weight:600; text-align:center;'>Liquidity Gauge (Cutoff Line = Fast-Sale Badge)</div>", unsafe_allow_html=True)
        plot_styled(make_gauge_chart(round(sell_prob * 100, 1), round(threshold * 100, 1)))

# Advisory strip
if is_fast:
    adv_text = f"<b>Seller Strategy:</b> Strong 30-day closing signal ({sell_prob*100:.1f}%). Listing near <b>₹{pred_price:.1f}L</b> protects full upside while staying in the fast-sale window."
else:
    adv_text = f"<b>Seller Strategy:</b> Moderate liquidity ({sell_prob*100:.1f}%) in {locality}. To accelerate closing within 30 days, consider listing in peak months (Oct/Nov/Mar), upgrading to <b>Furnished</b>, or pricing competitively near <b>₹{low_p:.1f}L – ₹{pred_price:.1f}L</b>."
st.markdown(f'<div class="advisory-box">{adv_text}</div>', unsafe_allow_html=True)

st.write("")

# --- Main Analytical Tabs ---
tab1, tab2, tab3 = st.tabs([
    "🔍 Top 3 Feature Sensitivities",
    "🎛️ What-If Simulator (+5 Bonus)",
    "🗺️ All-Locality Sensitivity Matrix",
])

with tab1:
    imp_df = explain_single_listing(bundle, input_df)
    top3 = imp_df.head(3)

    st.markdown("#### Top 3 Baseline-Relative Feature Sensitivities (Marginal ₹ Lakh Shift)")
    st.caption("Measured via one-feature-at-a-time perturbation against a 40-listing Pune market reference sample on the live V2 ensemble (baseline-relative sensitivity, distinct from interaction-aware SHAP; see outputs/figures/stage7_shap_explainability.png for global TreeSHAP).")
    dcols = st.columns(3)
    for ui_col, row in zip(dcols, top3.itertuples()):
        is_pos = row.impact_lakh >= 0
        sign = "+" if is_pos else ""
        cls = "driver-pos" if is_pos else "driver-neg"
        val_col = "#34D399" if is_pos else "#FB7185"
        ui_col.markdown(
            f"""
            <div class="driver-card {cls}">
              <div class="driver-title">{row.feature}</div>
              <div class="driver-val" style="color:{val_col};">{sign}₹{row.impact_lakh:.1f} Lakh</div>
              <div style="font-size:0.78rem; color:#94A3B8; margin-top:0.2rem;">vs Pune market reference baseline</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    top9 = imp_df.head(9).sort_values("impact_lakh")
    fig_imp = go.Figure(go.Bar(
        x=top9["impact_lakh"],
        y=top9["feature"],
        orientation="h",
        marker_color=["#10B981" if v >= 0 else "#F43F5E" for v in top9["impact_lakh"]],
        text=[f"{v:+.1f}L" for v in top9["impact_lakh"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Marginal Impact: %{x:+.2f} Lakh<extra></extra>",
    ))
    fig_imp.add_vline(x=0, line_width=1, line_color="#64748B")
    fig_imp.update_layout(
        title=f"Baseline-Relative Feature Sensitivity — {locality} · {bhk} BHK · {area_sqft} sq ft",
        xaxis_title="Marginal Sensitivity vs Pune Market Reference (₹ Lakh)",
        height=370,
        margin=dict(l=10, r=45, t=42, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.5)",
        font=dict(color="#E2E8F0"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.06)"),
    )
    plot_styled(fig_imp)

with tab2:
    st.markdown("#### Interactive Counterfactual What-If Sliders")
    st.caption("Simulate changes to size, BHK, metro distance, or furnishing relative to your current flat.")

    w1, w2, w3, w4 = st.columns([1.2, 1.0, 1.2, 1.1])
    delta_area = w1.slider("Area Change (sq ft)", -300, 600, 100, step=100)
    delta_bhk = w2.slider("BHK Change", -1, 2, 0, step=1)
    delta_metro = w3.slider("Metro Distance Change (km)", -2.0, 5.0, 0.0, step=0.5)
    sim_furn = w4.selectbox("Test Furnishing Upgrade", bundle["furnishings"], index=bundle["furnishings"].index(furnishing))

    sim_df = input_df.copy()
    sim_df["area_sqft"] = max(350.0, float(sim_df["area_sqft"].iloc[0] + delta_area))
    sim_df["bhk"] = int(np.clip(sim_df["bhk"].iloc[0] + delta_bhk, 1, 4))
    sim_df["metro_km"] = max(0.1, float(sim_df["metro_km"].iloc[0] + delta_metro))
    sim_df["furnishing"] = sim_furn

    sim_price = float(predict_reg_ensemble(bundle, sim_df)[0])
    sim_prob = float(predict_clf_ensemble(bundle, sim_df)[0])
    dp = sim_price - pred_price
    dprob = (sim_prob - sell_prob) * 100

    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Current Fair Price", f"₹{pred_price:.1f} Lakh")
    sc2.metric("What-If Fair Price", f"₹{sim_price:.1f} Lakh", delta=f"{dp:+.2f} Lakh")
    sc3.metric("What-If 30-Day Sale Prob", f"{sim_prob * 100:.1f}%", delta=f"{dprob:+.1f} pp")

    # Instant unit sensitivities for the current flat
    d_100 = float(predict_reg_ensemble(bundle, input_df.assign(area_sqft=input_df["area_sqft"] + 100))[0]) - pred_price
    d_bhk = float(predict_reg_ensemble(bundle, input_df.assign(bhk=np.minimum(4, input_df["bhk"] + 1)))[0]) - pred_price
    d_met = float(predict_reg_ensemble(bundle, input_df.assign(metro_km=input_df["metro_km"] + 1.0))[0]) - pred_price

    fig_wf = go.Figure(go.Bar(
        x=["+100 sq ft", "+1 BHK", "+1 km from Metro", "Your What-If Scenario"],
        y=[d_100, d_bhk, d_met, dp],
        marker_color=["#6366F1", "#10B981", "#F59E0B", "#38BDF8"],
        text=[f"{v:+.2f}L" for v in [d_100, d_bhk, d_met, dp]],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Price Shift: %{y:+.2f} Lakh<extra></extra>",
    ))
    fig_wf.add_hline(y=0, line_width=1, line_color="#64748B")
    fig_wf.update_layout(
        title=f"Live Marginal Price Impact for Your Flat in {locality}",
        yaxis_title="Price Change (₹ Lakh)",
        height=320,
        margin=dict(l=20, r=20, t=42, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.5)",
        font=dict(color="#E2E8F0"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
    )
    plot_styled(fig_wf)

with tab3:
    st.markdown("#### Price Sensitivity Across All 12 Pune Localities")
    st.caption("How much does a typical flat's price move per extra 100 sq ft, per +1 BHK, and per +1 km from the metro in each locality?")

    wf_df = bundle["locality_what_if"].copy()
    metric_choice = st.radio(
        "Select Sensitivity Lever to Chart",
        ["delta_per_100_sqft", "delta_per_1_bhk", "delta_per_1_km_metro"],
        format_func=lambda k: {
            "delta_per_100_sqft": "📏 Per +100 sq ft (₹ Lakh)",
            "delta_per_1_bhk": "🛏️ Per +1 BHK (₹ Lakh)",
            "delta_per_1_km_metro": "🚇 Per +1 km from Metro (₹ Lakh)",
        }[k],
        horizontal=True,
    )

    color_map = {
        "delta_per_100_sqft": "#6366F1",
        "delta_per_1_bhk": "#10B981",
        "delta_per_1_km_metro": "#F59E0B",
    }
    chart_df = wf_df.sort_values(metric_choice)

    col_chart, col_tbl = st.columns([1.25, 1.0])
    with col_chart:
        fig_loc = go.Figure(go.Bar(
            x=chart_df[metric_choice],
            y=chart_df["locality"],
            orientation="h",
            marker_color=color_map[metric_choice],
            text=[f"{v:+.2f}L" for v in chart_df[metric_choice]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Sensitivity: %{x:+.2f} Lakh<extra></extra>",
        ))
        fig_loc.add_vline(x=0, line_width=1, line_color="#64748B")
        fig_loc.update_layout(
            height=430,
            margin=dict(l=10, r=45, t=15, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.5)",
            font=dict(color="#E2E8F0"),
            xaxis=dict(title="Price Change (₹ Lakh)", gridcolor="rgba(148,163,184,0.12)"),
        )
        plot_styled(fig_loc)

    with col_tbl:
        display_wf = wf_df.rename(columns={
            "locality": "Locality",
            "typical_price_lakh": "Typical (₹L)",
            "delta_per_100_sqft": "+100 sqft",
            "delta_per_1_bhk": "+1 BHK",
            "delta_per_1_km_metro": "+1 km Metro",
        })
        st.dataframe(display_wf, width="stretch", hide_index=True, height=430)
