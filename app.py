"""Streamlit dashboard for AquaFarm's district-level inference pipeline."""

import logging
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import pipeline

LOGGER = logging.getLogger(__name__)
REQUIRED_ARTIFACTS = (
    "models/rainfall/rainfall_model.pkl",
    "models/rainfall/rainfall_preprocessor.pkl",
    "models/rainfall/climatology_normals_full.csv",
    "models/crop/crop_model_new.pkl",
    "models/crop/label_encoder_new.pkl",
    "models/yield/yield_model_new.pkl",
    "processed/rainfall/state_seasonal_rainfall.parquet",
    "processed/district_soil_profiles.csv",
)
PH = "soil_ph_h2o_0_30cm"
NITROGEN = "soil_total_n_g_kg_0_30cm"

st.set_page_config(
    page_title="AquaFarm | Seasonal crop planner",
    page_icon="🌾",
    layout="wide",
)

st.html("""
<style>
    .block-container {max-width: 76rem; padding-top: 3.4rem; padding-bottom: 3rem;}
    .farm-hero {
        position: relative; overflow: hidden; isolation: isolate;
        background: #173b31; color: #f9f8ec;
        border: 1px solid #2d5043; border-radius: 1.35rem;
        padding: clamp(1.5rem, 5vw, 3.65rem);
    }
    .farm-hero::after {
        content: ""; position: absolute; z-index: -1; inset: 0;
        background: repeating-radial-gradient(ellipse 90% 180% at 110% 130%,
            transparent 0 14px, #aed59625 15px 16px, transparent 17px 27px);
        mask-image: linear-gradient(90deg, transparent 31%, #000 82%);
        pointer-events: none;
    }
    .farm-brand {
        color: #d2e4ae; font-size: .78rem; font-weight: 750; letter-spacing: .14em;
        text-transform: uppercase; margin: 0 0 .7rem;
    }
    .farm-hero h1 {
        color: inherit; font: 500 clamp(2.15rem, 5vw, 4.15rem)/1.04 Georgia, serif;
        letter-spacing: -.037em; margin: 0 0 .75rem; padding: 0;
    }
    .farm-hero p:last-child {
        color: #e4eddb; max-width: 34rem; line-height: 1.55; margin: 0;
    }
    [data-testid="stTabs"] [role="tablist"] {gap: 1rem;}
    [data-testid="stMetricValue"] {font-size: clamp(1.22rem, 2.4vw, 1.85rem);}
    [data-testid="stMetricLabel"] {color: inherit;}
    .crop-card {
        background: #fffefa; color: #20342a; border: 1px solid #dbe3d6;
        border-radius: .95rem; padding: 1rem 1.05rem; min-height: 9rem;
    }
    .crop-card.lead {background: #edf5df; border-color: #aebf96;}
    .crop-card h4 {color: inherit; font-size: 1.25rem; padding: .3rem 0 .65rem; margin: 0;}
    .crop-card p {font-size: .8rem; color: #42564c; margin: 0;}
    .crop-card strong {font-size: 1rem; color: #20342a;}
    .crop-card progress {
        display: block; appearance: none; width: 100%; height: .35rem; margin: .6rem 0 0;
        border: 0; border-radius: 1rem; background: #e1e8d9; color: #417554;
    }
    .crop-card progress::-webkit-progress-bar {background: #e1e8d9; border-radius: 1rem;}
    .crop-card progress::-webkit-progress-value {background: #417554; border-radius: 1rem;}
    .crop-card progress::-moz-progress-bar {background: #417554; border-radius: 1rem;}
</style>
<header class="farm-hero">
    <p class="farm-brand">AquaFarm</p>
    <h1>Seasonal crop planner</h1>
    <p>Explore seasonal rainfall, district soil conditions, and model estimates for crop choice and yield.</p>
</header>
""")


@st.cache_data
def load_planner_data():
    history = pd.read_parquet(Path(pipeline.PROCESSED_DIR) / "rainfall/state_seasonal_rainfall.parquet")
    normals = pd.read_csv(Path(pipeline.MODELS_DIR) / "rainfall/climatology_normals_full.csv")
    coverage = history[["state", "season"]].drop_duplicates().merge(
        normals[["state", "season"]].drop_duplicates(), on=["state", "season"]
    )
    states = {
        state: districts
        for state in sorted(coverage["state"].unique())
        if (districts := pipeline.get_districts_for_state(state))
    }
    return history, coverage, states


def choose_scenario(states, coverage, history):
    with st.container(border=True):
        st.subheader("Plan a season")
        state_list = list(states)
        state = st.selectbox(
            "State", state_list, index=state_list.index("Punjab") if "Punjab" in states else 0
        )
        districts = states[state]
        district = st.selectbox(
            "District", districts, index=districts.index("Ludhiana") if "Ludhiana" in districts else 0
        )
        seasons = coverage.loc[coverage["state"] == state, "season"].sort_values().tolist()
        season = st.radio("Season", seasons, horizontal=True)
        rows = history.loc[(history["state"] == state) & (history["season"] == season)]
        last_year = int(rows["season_year"].max())
        year = st.selectbox(
            "Season start year", [last_year + 1, last_year + 2],
            help=f"The latest season in the model history starts in {last_year}.",
        )

        profile = pipeline.get_district_profile(state, district)
        overrides = {}
        with st.expander("Adjust soil inputs"):
            st.caption("Use values from a local soil test at 0–30 cm depth.")
            if st.checkbox("Use my soil test"):
                location = f"{state}:{district}"
                overrides[PH] = st.number_input(
                    "Soil pH", min_value=0.0, max_value=14.0, step=0.1,
                    value=float(profile[PH]), key=f"ph:{location}",
                )
                overrides[NITROGEN] = st.number_input(
                    "Total nitrogen (g/kg)", min_value=0.0, step=0.05,
                    value=float(profile[NITROGEN]), key=f"nitrogen:{location}",
                )
        run = st.button("Generate outlook", type="primary", width="stretch")
    return (state, district, season, year), overrides, rows, run


def render_rainfall(history, forecast):
    rainfall = forecast["forecast_rainfall_mm"]
    normal = forecast["normal_rainfall_mm"]
    anomaly = forecast["difference_from_normal_mm"]
    year = forecast["target_year"]
    first, second, third = st.columns(3)
    first.metric("Rainfall outlook", f"{rainfall:,.1f}", help="Millimeters per month")
    second.metric("30-year normal", f"{normal:,.1f}", help="Millimeters per month")
    third.metric("Difference", f"{anomaly:+,.1f}", help="Millimeters per month")

    year_axis = alt.X("Year:Q", axis=alt.Axis(format="d", tickMinStep=1))
    rain_axis = alt.Y("Rainfall:Q", title="Rainfall (mm/month)")
    series = history.rename(
        columns={"season_year": "Year", "seasonal_rainfall_mm": "Rainfall"}
    )[["Year", "Rainfall"]]
    observed = alt.Chart(series).mark_line(color="#257e85", point=True).encode(
        x=year_axis, y=rain_axis,
        tooltip=["Year:Q", alt.Tooltip("Rainfall:Q", format=".1f")],
    )
    baseline = alt.Chart(pd.DataFrame({"Rainfall": [normal]})).mark_rule(
        color="#7e8775", strokeDash=[5, 4], strokeWidth=1.5,
    ).encode(y=rain_axis)
    estimate = alt.Chart(pd.DataFrame({"Year": [year], "Rainfall": [rainfall]})).mark_point(
        color="#b57129", filled=True, shape="diamond", size=145, opacity=1,
    ).encode(
        x=year_axis, y=rain_axis,
        tooltip=["Year:Q", alt.Tooltip("Rainfall:Q", title="Model outlook", format=".1f")],
    )
    st.altair_chart((baseline + observed + estimate).properties(height=245), width="stretch")
    st.caption(
        "Teal line · historical seasons. Dashed line · 30-year normal. "
        "Ochre diamond · model outlook. Values are season averages in mm/month."
    )


def render_outlook(result, history):
    forecast = result["rainfall_forecast"]
    st.subheader(f"{result['district']}, {result['state']}")
    st.caption(f"{result['season']} {result['target_year']} · District crop estimates and state rainfall outlook")

    st.markdown("#### Top crop matches")
    recommendations = result["recommendations"]
    for rank, (column, recommendation) in enumerate(
        zip(st.columns(len(recommendations)), recommendations), 1
    ):
        score = float(recommendation["confidence"])
        expected_yield = recommendation["expected_yield_t_ha"]
        yield_label = f"{expected_yield:,.2f} t/ha" if expected_yield is not None else "Unavailable"
        crop = escape(str(recommendation["crop"]))
        column.html(
            f'<article class="crop-card{" lead" if rank == 1 else ""}">'
            f'<p>Rank {rank} · {score:.1f}% model score</p><h4>{crop}</h4>'
            f'<p>Estimated yield <strong>{yield_label}</strong></p>'
            f'<progress aria-label="{crop} model score" value="{score}" max="100"></progress>'
            '</article>'
        )
    st.caption("Scores reflect the model’s ranking of historically dominant crops. Field conditions can differ.")

    with st.container(border=True):
        st.markdown("#### Seasonal rainfall")
        render_rainfall(history, forecast)

    with st.expander("Soil and climate inputs"):
        profile = result["district_profile"]
        soil = pd.DataFrame(
            {
                "Input": ["Elevation", "Soil pH", "Clay", "Total nitrogen", "Organic carbon", "Mean temperature"],
                "Value": [
                    f"{profile['elevation_m']:.0f} m",
                    f"{profile[PH]:.2f}",
                    f"{profile['soil_clay_pct_0_30cm']:.1f}%",
                    f"{profile[NITROGEN]:.2f} g/kg",
                    f"{profile['soil_soc_g_kg_0_30cm']:.1f} g/kg",
                    f"{profile['temp_mean_c']:.1f} °C",
                ],
            }
        )
        st.dataframe(soil, hide_index=True, width="stretch")


def render_planner():
    root = Path(pipeline.BASE_DIR)
    missing = [path for path in REQUIRED_ARTIFACTS if not (root / path).is_file()]
    if missing:
        st.warning("The forecast models and data files need to be installed before you can run the planner.")
        with st.expander("Missing files"):
            st.code("\n".join(missing), language=None)
        st.caption("Follow the deployment section in the project README to install the model and data files.")
        return

    history, coverage, states = load_planner_data()
    if not states:
        st.info("No districts have both a soil profile and rainfall history.")
        return

    controls, outlook = st.columns([1, 2.65], gap="large")
    with controls:
        scenario, overrides, observations, run = choose_scenario(states, coverage, history)

    request = (scenario, tuple(overrides.items()))
    with outlook:
        if run or "outlook_request" not in st.session_state:
            st.session_state["outlook_request"] = request
            st.session_state["outlook_result"] = None
            with st.spinner("Calculating your outlook…"):
                try:
                    st.session_state["outlook_result"] = pipeline.run_district_pipeline(
                        *scenario, user_overrides=overrides
                    )
                except Exception:
                    LOGGER.exception("AquaFarm inference failed")
        if st.session_state["outlook_request"] != request:
            st.info("Select Generate outlook to apply your changes.")
        elif st.session_state["outlook_result"] is None:
            st.error("AquaFarm could not generate an outlook. Try again or contact the app maintainer.")
        else:
            render_outlook(st.session_state["outlook_result"], observations)


def render_evaluation():
    st.subheader("Model evaluation")
    rain, crop, crop_yield = st.columns(3)
    rain.metric("Rainfall test RMSE", "49.06 mm/mo", help="Ridge regression")
    crop.metric("Crop top-3 accuracy", "96.61%", help="Random Forest · held-out crop rows")
    crop_yield.metric("Yield test RMSE", "8.02 t/ha", help="XGBoost · historical 2012–2015 test rows")
    st.caption("Historical test results. Crop scores should be validated on districts and seasons held out together.")

    crop_comparison = pd.DataFrame(
        [
            ("Random Forest", 83.47, 96.61, 98.65, 0.7554),
            ("XGBoost", 81.91, 95.67, 98.11, 0.7226),
            ("Decision Tree", 76.86, 88.94, 93.30, 0.6559),
            ("Logistic Regression", 55.36, 84.38, 92.20, 0.3541),
        ],
        columns=["Model", "Top-1 (%)", "Top-3 (%)", "Top-5 (%)", "Macro F1"],
    )
    with st.expander("Crop recommendation benchmarks", expanded=True):
        st.dataframe(crop_comparison, hide_index=True, width="stretch")

    for label, relative_path in (
        ("Rainfall benchmarks", "rainfall/rainfall_test_metrics.csv"),
        ("District yield benchmarks", "yield/yield_metrics_new.csv"),
        ("Curated crop benchmarks", "crop/crop_metrics.csv"),
    ):
        path = Path(pipeline.MODELS_DIR) / relative_path
        if path.is_file():
            with st.expander(label):
                st.dataframe(pd.read_csv(path).round(4), hide_index=True, width="stretch")

    st.caption("AquaFarm is a research prototype. Review field-level soil tests and local advisories before planting.")


planner, evaluation = st.tabs(["Crop planner", "Model evaluation"])
with planner:
    render_planner()
with evaluation:
    render_evaluation()
