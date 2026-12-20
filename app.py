"""
AquaFarm: Water-Aware Crop Recommendation and Yield Prediction System
Streamlit Application with Intelligent District-Level Auto-Fill
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import pipeline

# ---------------------------------------------------------------------------------
# PAGE CONFIGURATION & GLOBAL STYLING
# ---------------------------------------------------------------------------------
st.set_page_config(
    page_title="AquaFarm — Crop & Yield Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Global typography & spacing */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #064e3b 0%, #0f766e 55%, #047857 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(6, 78, 59, 0.25);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #d1fae5;
        margin: 0 0 1rem 0;
        line-height: 1.5;
        max-width: 900px;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #ecfdf5;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Section headers */
    .section-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #064e3b;
        border-left: 4px solid #10b981;
        padding-left: 0.7rem;
        margin: 1.25rem 0 0.75rem 0;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #10b981;
        padding: 0.85rem 1rem;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetric"] label {
        font-size: 0.8rem !important;
        color: #475569 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        color: #0f172a !important;
        font-weight: 700 !important;
    }

    /* Crop Recommendation Cards */
    .crop-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        transition: transform 0.15s ease;
    }
    .crop-card-top {
        border-left: 5px solid #059669;
        background: linear-gradient(90deg, #ecfdf5 0%, #ffffff 35%);
    }
    .crop-card-mid {
        border-left: 5px solid #0284c7;
    }
    .crop-card-low {
        border-left: 5px solid #d97706;
    }
    .crop-card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.45rem;
    }
    .crop-rank {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #065f46;
        background: #d1fae5;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
    }
    .crop-name {
        font-size: 1.2rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0.25rem 0;
    }
    .crop-stats {
        display: flex;
        gap: 1.5rem;
        font-size: 0.88rem;
        color: #334155;
        margin-top: 0.35rem;
    }
    .conf-bar-bg {
        width: 100%;
        height: 7px;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
        margin-top: 0.55rem;
    }
    .conf-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #10b981, #059669);
        border-radius: 999px;
    }

    /* Dark mode compatibility */
    @media (prefers-color-scheme: dark) {
        .section-header { color: #6ee7b7; }
        div[data-testid="stMetric"] {
            background: rgba(30, 41, 59, 0.7);
            border-color: rgba(148, 163, 184, 0.2);
        }
        div[data-testid="stMetric"] label { color: #94a3b8 !important; }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] { color: #f8fafc !important; }
        .crop-card {
            background: rgba(30, 41, 59, 0.75);
            border-color: rgba(148, 163, 184, 0.2);
        }
        .crop-card-top {
            background: linear-gradient(90deg, rgba(6, 78, 59, 0.55) 0%, rgba(30, 41, 59, 0.75) 45%);
        }
        .crop-name { color: #f8fafc; }
        .crop-stats { color: #cbd5e1; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------------
# CACHED LOADERS
# ---------------------------------------------------------------------------------
@st.cache_resource
def get_supported_states():
    normals_path = os.path.join("models", "rainfall", "climatology_normals_full.csv")
    df_norm = pd.read_csv(normals_path)
    return sorted(df_norm["state"].unique())


@st.cache_data
def load_rainfall_history():
    return pd.read_parquet(os.path.join("processed", "rainfall", "state_seasonal_rainfall.parquet"))


supported_states = get_supported_states()

# ---------------------------------------------------------------------------------
# SIDEBAR: REGION, SEASON & SOIL OVERRIDES
# ---------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌍 Region & Season")
    default_state_idx = supported_states.index("Punjab") if "Punjab" in supported_states else 0
    selected_state = st.selectbox("Indian State", supported_states, index=default_state_idx)

    districts = pipeline.get_districts_for_state(selected_state) or ["Default District"]
    default_dist_idx = districts.index("Ludhiana") if "Ludhiana" in districts else 0
    selected_district = st.selectbox("District (652 Covered)", districts, index=default_dist_idx)

    selected_season = st.radio("Cropping Season", ["Kharif", "Rabi"], horizontal=True)
    valid_years = [2026, 2027] if selected_season == "Kharif" else [2025, 2026]
    selected_year = st.selectbox("Target Year", valid_years)

    profile = pipeline.get_district_profile(selected_state, selected_district)

    st.markdown("---")
    with st.expander("🛠️ Soil Health Card Overrides", expanded=False):
        st.caption("Optional: adjust if you have a local lab Soil Health Card.")
        adj_ph = st.number_input(
            "Soil pH (0–30 cm)",
            min_value=3.5,
            max_value=9.5,
            value=float(round(profile["soil_ph_h2o_0_30cm"], 2)),
            step=0.1,
        )
        adj_n = st.number_input(
            "Total Nitrogen (g/kg)",
            min_value=0.1,
            max_value=5.0,
            value=float(round(profile["soil_total_n_g_kg_0_30cm"], 2)),
            step=0.05,
        )
        user_overrides = {
            "soil_ph_h2o_0_30cm": adj_ph,
            "soil_total_n_g_kg_0_30cm": adj_n,
        }

    btn_predict = st.button("🚀 Run Prediction", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown(
        "**Pipeline Architecture**\n"
        "- **Rainfall:** Ridge Regression ($R^2 = 0.933$)\n"
        "- **Crop Rec.:** Random Forest (`96.61%` Top-3)\n"
        "- **Yield:** XGBoost ($R^2 = 0.8671$)"
    )

# ---------------------------------------------------------------------------------
# HERO HEADER
# ---------------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🌾 AquaFarm: Water-Aware Crop &amp; Yield Intelligence</div>
        <div class="hero-subtitle">
            Bridging 45 years of IMD gridded meteorology with SoilGrids &amp; ERA5 district profiles.
            Select your State and District in the sidebar to auto-load local soil properties, forecast seasonal rainfall,
            and get top-3 crop recommendations with projected yields.
        </div>
        <div class="badge-row">
            <span class="hero-badge">📡 45-Year IMD + HF Rainfall</span>
            <span class="hero-badge">🗺️ 652 Indian Districts</span>
            <span class="hero-badge">🌱 24 Major Crops</span>
            <span class="hero-badge">⚡ 3-Stage ML Pipeline</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------------
tab1, tab2 = st.tabs(["🌱 District Crop & Yield Dashboard", "📊 Model Evaluation & Benchmarks"])

# ---------------------------------------------------------------------------------
# TAB 1: RECOMMENDATION & PREDICTION
# ---------------------------------------------------------------------------------
with tab1:
    st.markdown(
        f'<div class="section-header">📍 Auto-Filled Soil &amp; Climate Profile — {selected_district}, {selected_state}</div>',
        unsafe_allow_html=True,
    )
    st.caption("Automatically retrieved from SoilGrids (0–30 cm root zone) and ERA5 reanalysis surveys.")

    scol1, scol2, scol3, scol4, scol5, scol6 = st.columns(6)
    scol1.metric("Elevation", f"{profile['elevation_m']:.0f} m")
    scol2.metric("Soil pH", f"{profile['soil_ph_h2o_0_30cm']:.2f}")
    scol3.metric("Clay %", f"{profile['soil_clay_pct_0_30cm']:.1f}%")
    scol4.metric("Nitrogen", f"{profile['soil_total_n_g_kg_0_30cm']:.2f} g/kg")
    scol5.metric("Org. Carbon", f"{profile['soil_soc_g_kg_0_30cm']:.1f} g/kg")
    scol6.metric("Mean Temp", f"{profile.get('temp_mean_c', 25.0):.1f} °C")

    # Auto-run on initial load or when button clicked
    if btn_predict or "aquafarm_initialized" not in st.session_state:
        st.session_state["aquafarm_initialized"] = True
        with st.spinner(f"Running 3-stage ML pipeline for {selected_district}, {selected_state}..."):
            try:
                res = pipeline.run_district_pipeline(
                    selected_state, selected_district, selected_season, selected_year, user_overrides
                )
                rf = res["rainfall_forecast"]

                # 1. Rainfall Forecast Section
                st.markdown(
                    f'<div class="section-header">🌧️ Seasonal Rainfall Forecast — {selected_state} ({selected_season} {selected_year})</div>',
                    unsafe_allow_html=True,
                )

                m_col1, m_col2, m_col3 = st.columns(3)
                m_col1.metric("Forecast Rainfall", f"{rf['forecast_rainfall_mm']} mm/mo")
                m_col2.metric("30-Year Normal", f"{rf['normal_rainfall_mm']} mm/mo")
                diff_val = rf["difference_from_normal_mm"]
                m_col3.metric(
                    "Anomaly vs. Normal",
                    f"{'+' if diff_val >= 0 else ''}{diff_val} mm/mo",
                    delta=f"{'+' if diff_val >= 0 else ''}{diff_val} mm/mo",
                )

                st.caption(
                    f"Model: **{rf['model_name']}** · Historical Test RMSE: **±{rf['typical_test_rmse_mm']} mm/month** · "
                    f"Unit: Average monthly precipitation across the {selected_season} season."
                )

                # Smart agronomic interpretation banner
                if diff_val >= 10:
                    st.success(f"💧 **Above-Normal {selected_season} Moisture:** Forecast is **+{diff_val} mm/mo** above the 30-year normal — favorable for water-intensive crops.")
                elif diff_val <= -10:
                    st.warning(f"☀️ **Drier {selected_season} Expected:** Forecast is **{diff_val} mm/mo** below the 30-year normal — prioritize drought-tolerant or lower-water crops.")
                else:
                    st.info(f"🌤️ **Near-Normal {selected_season} Rainfall:** Forecast is within **±10 mm/mo** of the 30-year climatological normal.")

                # Rainfall Trajectory Chart inside a clean bordered container
                hist_df = load_rainfall_history()
                st_hist = hist_df[
                    (hist_df["state"] == selected_state) & (hist_df["season"] == selected_season)
                ].sort_values("season_year")

                with st.container(border=True):
                    st.markdown(f"**📈 Historical {selected_season} Rainfall & {selected_year} Forecast — {selected_state}**")
                    plt.rcParams["axes.edgecolor"] = "#cbd5e1"
                    plt.rcParams["axes.linewidth"] = 0.8
                    fig_rain, ax_rain = plt.subplots(figsize=(10.5, 3.5), dpi=150)
                    fig_rain.patch.set_alpha(0.0)
                    ax_rain.set_facecolor("#ffffff")

                    ax_rain.plot(
                        st_hist["season_year"],
                        st_hist["seasonal_rainfall_mm"],
                        marker="o",
                        markersize=3.5,
                        color="#0284c7",
                        lw=2,
                        label="Historical Observation",
                    )
                    ax_rain.fill_between(
                        st_hist["season_year"],
                        st_hist["seasonal_rainfall_mm"],
                        alpha=0.10,
                        color="#0284c7",
                    )
                    ax_rain.axhline(
                        rf["normal_rainfall_mm"],
                        color="#64748b",
                        linestyle="--",
                        lw=1.3,
                        alpha=0.85,
                        label=f"30-Yr Normal ({rf['normal_rainfall_mm']} mm/mo)",
                    )
                    ax_rain.scatter(
                        [selected_year],
                        [rf["forecast_rainfall_mm"]],
                        color="#dc2626",
                        s=115,
                        zorder=6,
                        edgecolors="white",
                        linewidth=1.6,
                        label=f"Forecast {selected_year} ({rf['forecast_rainfall_mm']} mm/mo)",
                    )
                    # Generous axis limits & legend placed cleanly above plot (never overlaps data)
                    max_y = max(
                        st_hist["seasonal_rainfall_mm"].max(),
                        rf["forecast_rainfall_mm"],
                        rf["normal_rainfall_mm"],
                    )
                    ax_rain.set_ylim(0, max_y * 1.15)
                    ax_rain.set_xlim(st_hist["season_year"].min() - 1, selected_year + 2)
                    ax_rain.set_ylabel("Rainfall (mm/mo)", fontsize=9.5, color="#334155")
                    ax_rain.set_xlabel("Season Year", fontsize=9.5, color="#334155")
                    ax_rain.grid(axis="y", linestyle=":", alpha=0.5, color="#cbd5e1")
                    sns.despine(ax=ax_rain)
                    ax_rain.legend(
                        loc="upper center",
                        bbox_to_anchor=(0.5, 1.15),
                        ncol=3,
                        frameon=False,
                        fontsize=8.8,
                    )
                    plt.tight_layout()
                    st.pyplot(fig_rain)

                # 2. Crop Recommendations & Yield Section
                st.markdown(
                    f'<div class="section-header">🌱 Top 3 Recommended Crops &amp; Projected Yields — {selected_district}</div>',
                    unsafe_allow_html=True,
                )

                rec_cols = st.columns([3, 2], gap="large")
                card_styles = ["crop-card-top", "crop-card-mid", "crop-card-low"]
                medals = ["🥇 Rank #1 · Best Match", "🥈 Rank #2 · Strong Alternative", "🥉 Rank #3 · Viable Option"]

                with rec_cols[0]:
                    for idx, r in enumerate(res["recommendations"]):
                        style_cls = card_styles[idx] if idx < 3 else "crop-card-low"
                        medal_txt = medals[idx] if idx < 3 else f"Rank #{idx+1}"
                        conf_val = r["confidence"]
                        st.markdown(
                            f"""
                            <div class="crop-card {style_cls}">
                                <div class="crop-card-header">
                                    <span class="crop-rank">{medal_txt}</span>
                                    <span style="font-weight:700; color:#059669; font-size:0.95rem;">{conf_val}% Confidence</span>
                                </div>
                                <div class="crop-name">{r['crop']}</div>
                                <div class="crop-stats">
                                    <span>📦 <strong>Expected Yield:</strong> {r['expected_yield_t_ha']} tonnes / hectare</span>
                                </div>
                                <div class="conf-bar-bg">
                                    <div class="conf-bar-fill" style="width: {min(100, conf_val)}%;"></div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                with rec_cols[1]:
                    with st.container(border=True):
                        st.markdown("**📊 Suitability & Yield Comparison**")
                        crops = [r["crop"] for r in res["recommendations"]]
                        confs = [r["confidence"] for r in res["recommendations"]]
                        yields = [r["expected_yield_t_ha"] for r in res["recommendations"]]

                        fig_bar, ax_bar = plt.subplots(figsize=(5.2, 3.2), dpi=150)
                        fig_bar.patch.set_alpha(0.0)
                        ax_bar.set_facecolor("#ffffff")

                        palette = ["#059669", "#0284c7", "#d97706"][: len(crops)]
                        bars = ax_bar.barh(crops[::-1], confs[::-1], color=palette[::-1], height=0.50, edgecolor="none")
                        for bar, c_val, y_val in zip(bars, confs[::-1], yields[::-1]):
                            inside = c_val >= 58
                            ax_bar.text(
                                c_val - 2.5 if inside else c_val + 2.0,
                                bar.get_y() + bar.get_height() / 2,
                                f"{c_val:.1f}% · {y_val} t/ha",
                                va="center",
                                ha="right" if inside else "left",
                                color="#ffffff" if inside else "#0f172a",
                                fontsize=8.5,
                                fontweight="bold",
                            )

                        ax_bar.set_xlim(0, 108)
                        ax_bar.set_xlabel("Model Confidence (%)", fontsize=9, color="#334155")
                        ax_bar.grid(axis="x", linestyle=":", alpha=0.5, color="#cbd5e1")
                        sns.despine(ax=ax_bar)
                        plt.tight_layout()
                        st.pyplot(fig_bar)

                st.info(
                    "⚠️ **Agricultural Disclaimer:** Rainfall predictions are seasonal estimates from historical patterns and cannot account for sudden weather extremes. "
                    "Crop recommendations reflect environmental suitability from district-level SoilGrids & ERA5 data. "
                    "Always verify fertilizer dosages with local soil test labs and Krishi Vigyan Kendra (KVK) guidance."
                )

            except Exception as e:
                st.error(f"Error executing recommendation pipeline: {e}")

# ---------------------------------------------------------------------------------
# TAB 2: MODEL EVALUATION & BENCHMARKS
# ---------------------------------------------------------------------------------
with tab2:
    st.markdown(
        '<div class="section-header">🏆 Selected Production Models (Real-World Multi-Decade Datasets)</div>',
        unsafe_allow_html=True,
    )
    k1, k2, k3 = st.columns(3)
    k1.metric("Module 1 · Rainfall (Ridge)", "R² = 0.933", delta="Test RMSE: 49.06 mm/mo")
    k2.metric("Module 2 · Crop Rec. (Random Forest)", "96.61% Top-3", delta="83.47% Top-1 · 24 Crops")
    k3.metric("Module 3 · Yield (XGBoost)", "R² = 0.8671", delta="Test RMSE: 8.016 t/ha")

    st.markdown("---")
    col_d1, col_d2 = st.columns(2, gap="large")

    with col_d1:
        st.markdown("#### 🌱 Crop Recommendation (`32,993` Clean District Rows)")
        df_real_crop = pd.DataFrame([
            {"Model": "Random Forest (Selected)", "Top-1 Acc": 83.47, "Top-3 Acc": 96.61, "Top-5 Acc": 98.65, "Macro F1": 0.7554},
            {"Model": "XGBoost Classifier", "Top-1 Acc": 81.91, "Top-3 Acc": 95.67, "Top-5 Acc": 98.11, "Macro F1": 0.7226},
            {"Model": "Decision Tree Classifier", "Top-1 Acc": 76.86, "Top-3 Acc": 88.94, "Top-5 Acc": 93.30, "Macro F1": 0.6559},
            {"Model": "Logistic Regression", "Top-1 Acc": 55.36, "Top-3 Acc": 84.38, "Top-5 Acc": 92.20, "Macro F1": 0.3541},
        ])
        st.dataframe(df_real_crop, hide_index=True, use_container_width=True)

        fig_c, ax_c = plt.subplots(figsize=(5.5, 2.9), dpi=150)
        fig_c.patch.set_alpha(0.0)
        x_pos = np.arange(len(df_real_crop))
        w = 0.36
        ax_c.bar(x_pos - w / 2, df_real_crop["Top-1 Acc"], width=w, label="Top-1 (%)", color="#0284c7")
        ax_c.bar(x_pos + w / 2, df_real_crop["Top-3 Acc"], width=w, label="Top-3 (%)", color="#059669")
        ax_c.set_xticks(x_pos)
        ax_c.set_xticklabels(["RF", "XGB", "DT", "LogReg"], fontsize=9)
        ax_c.set_ylim(0, 112)
        ax_c.set_ylabel("Accuracy (%)")
        ax_c.legend(frameon=False, fontsize=8.8, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2)
        ax_c.grid(axis="y", linestyle=":", alpha=0.5)
        sns.despine(ax=ax_c)
        plt.tight_layout()
        st.pyplot(fig_c)

    with col_d2:
        st.markdown("#### 📦 District Yield Prediction (`32,414` Clean Rows, 2012–2015 Test)")
        yield_new_path = os.path.join("models", "yield", "yield_metrics_new.csv")
        if os.path.exists(yield_new_path):
            df_yn = pd.read_csv(yield_new_path)
            st.dataframe(df_yn, hide_index=True, use_container_width=True)

            fig_y, ax_y = plt.subplots(figsize=(5.5, 2.8), dpi=140)
            fig_y.patch.set_alpha(0.0)
            colors_y = ["#059669" if "XGBoost" in m else "#64748b" for m in df_yn["Model"]]
            ax_y.barh(df_yn["Model"][::-1], df_yn["Test R2 Score"][::-1], color=colors_y[::-1], height=0.5)
            ax_y.set_xlim(0.75, 0.90)
            ax_y.set_xlabel("Test R² Score")
            ax_y.set_title("District Yield R² Comparison", fontsize=10, fontweight="bold")
            ax_y.grid(axis="x", linestyle=":", alpha=0.5)
            sns.despine(ax=ax_y)
            plt.tight_layout()
            st.pyplot(fig_y)

    st.markdown("---")
    st.markdown("#### 🌧️ Seasonal Rainfall Estimation Models (1984–2016 Train / 2017–2025 Test)")
    rain_metrics_path = os.path.join("models", "rainfall", "rainfall_test_metrics.csv")
    if os.path.exists(rain_metrics_path):
        df_rm = pd.read_csv(rain_metrics_path)
        st.dataframe(df_rm.round(4), hide_index=True, use_container_width=True)
        st.caption("✅ **Selected: Ridge Regression** — Lowest CV RMSE (58.60 mm), Test RMSE 49.06 mm, and highest Skill Score (+0.0449).")

    crop_metrics_path = os.path.join("models", "crop", "crop_metrics.csv")
    if os.path.exists(crop_metrics_path):
        with st.expander("📁 Curated 2,200-Sample Benchmark Results"):
            st.dataframe(pd.read_csv(crop_metrics_path), hide_index=True, use_container_width=True)
