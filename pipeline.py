"""
AquaFarm Core Machine Learning Inference Pipeline
------------------------------------------------
This module provides reusable functions for:
1. State-level seasonal rainfall forecasting (Kharif / Rabi).
2. Multi-class crop suitability recommendation.
3. Crop yield prediction in tonnes per hectare.
4. Intelligent District-Level Soil & Geography Auto-fill.
5. End-to-end integration through run_pipeline() and run_district_pipeline().
"""

import os
import joblib
import numpy as np
import pandas as pd

# Paths to models and processed artifacts
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")

# Lazy-loaded global cache to ensure fast execution
_CACHE = {}


def _load_rainfall_artifacts():
    if "rainfall_model" not in _CACHE:
        model_path = os.path.join(MODELS_DIR, "rainfall", "rainfall_model.pkl")
        prep_path = os.path.join(MODELS_DIR, "rainfall", "rainfall_preprocessor.pkl")
        norm_path = os.path.join(MODELS_DIR, "rainfall", "climatology_normals_full.csv")
        hist_path = os.path.join(PROCESSED_DIR, "rainfall", "state_seasonal_rainfall.parquet")

        _CACHE["rainfall_model"] = joblib.load(model_path)
        _CACHE["rainfall_preprocessor"] = joblib.load(prep_path)
        _CACHE["rainfall_normals"] = pd.read_csv(norm_path)
        _CACHE["rainfall_history"] = pd.read_parquet(hist_path)
    return (
        _CACHE["rainfall_model"],
        _CACHE["rainfall_preprocessor"],
        _CACHE["rainfall_normals"],
        _CACHE["rainfall_history"],
    )


def _load_crop_artifacts():
    if "crop_model" not in _CACHE:
        model_path = os.path.join(MODELS_DIR, "crop", "crop_model.pkl")
        encoder_path = os.path.join(MODELS_DIR, "crop", "label_encoder.pkl")

        _CACHE["crop_model"] = joblib.load(model_path)
        _CACHE["crop_encoder"] = joblib.load(encoder_path)
    return _CACHE["crop_model"], _CACHE["crop_encoder"]


def _load_crop_new_artifacts():
    if "crop_model_new" not in _CACHE:
        model_path = os.path.join(MODELS_DIR, "crop", "crop_model_new.pkl")
        encoder_path = os.path.join(MODELS_DIR, "crop", "label_encoder_new.pkl")
        _CACHE["crop_model_new"] = joblib.load(model_path)
        _CACHE["crop_encoder_new"] = joblib.load(encoder_path)
    return _CACHE["crop_model_new"], _CACHE["crop_encoder_new"]


def _load_yield_artifacts():
    if "yield_model" not in _CACHE:
        model_path = os.path.join(MODELS_DIR, "yield", "yield_model.pkl")
        norm_path = os.path.join(MODELS_DIR, "yield", "yield_climatology_normals.csv")
        data_path = os.path.join(PROCESSED_DIR, "yield", "yield_full.parquet")

        _CACHE["yield_model"] = joblib.load(model_path)
        _CACHE["yield_normals"] = pd.read_csv(norm_path)
        _CACHE["yield_history"] = pd.read_parquet(data_path)
    return (
        _CACHE["yield_model"],
        _CACHE["yield_normals"],
        _CACHE["yield_history"],
    )


def _load_yield_new_artifacts():
    if "yield_model_new" not in _CACHE:
        model_path = os.path.join(MODELS_DIR, "yield", "yield_model_new.pkl")
        _CACHE["yield_model_new"] = joblib.load(model_path)
    return _CACHE["yield_model_new"]


def _load_district_profiles():
    if "district_profiles" not in _CACHE:
        path = os.path.join(PROCESSED_DIR, "district_soil_profiles.csv")
        _CACHE["district_profiles"] = pd.read_csv(path)
    return _CACHE["district_profiles"]


# ==============================================================================
# DISTRICT AUTO-FILL LOOKUP FUNCTIONS
# ==============================================================================

def get_districts_for_state(state: str) -> list:
    """Returns sorted list of districts for a given Indian state."""
    df_dist = _load_district_profiles()
    matches = df_dist[df_dist["state"].str.upper() == state.upper()]
    if len(matches) == 0:
        matches = df_dist[df_dist["state"].str.contains(state, case=False, na=False)]
    return sorted(matches["district"].unique().tolist())


def get_district_profile(state: str, district: str) -> dict:
    """
    Looks up the precomputed SoilGrids & geography profile for a selected district.
    """
    df_dist = _load_district_profiles()
    sub = df_dist[
        (df_dist["state"].str.upper() == state.upper())
        & (df_dist["district"].str.lower() == district.lower())
    ]
    if len(sub) == 0:
        sub = df_dist[df_dist["district"].str.lower() == district.lower()]
    if len(sub) == 0:
        # Fallback to state average
        sub = df_dist[df_dist["state"].str.upper() == state.upper()]
        
    if len(sub) > 0:
        return sub.iloc[0].to_dict()
    
    # Generic national default
    return {
        "elevation_m": 250.0,
        "soil_ph_h2o_0_30cm": 6.8,
        "soil_total_n_g_kg_0_30cm": 1.1,
        "soil_soc_g_kg_0_30cm": 11.0,
        "soil_cec_cmol_kg_0_30cm": 18.0,
        "soil_clay_pct_0_30cm": 25.0,
        "soil_sand_pct_0_30cm": 40.0,
        "soil_silt_pct_0_30cm": 35.0,
        "temp_mean_c": 25.0,
        "humidity_pct": 70.0,
        "solar_mj_m2_day": 17.5,
        "wind_m_s": 2.0,
        "annual_rainfall_mm": 1000.0,
    }


# ==============================================================================
# RAINFALL FORECASTING
# ==============================================================================

def forecast_rainfall(state: str, season: str, target_year: int) -> dict:
    model, ct, normals, hist_df = _load_rainfall_artifacts()

    valid_states = sorted(normals["state"].unique())
    # Case-insensitive match
    state_match = None
    for s in valid_states:
        if s.lower() == state.lower():
            state_match = s
            break
    if state_match is None:
        raise ValueError(f"State '{state}' is not supported. Supported states: {valid_states}")
    state = state_match

    if season not in ["Kharif", "Rabi"]:
        raise ValueError(f"Season '{season}' must be 'Kharif' or 'Rabi'.")

    st_hist = hist_df[(hist_df["state"] == state) & (hist_df["season"] == season)].sort_values("season_year")
    if len(st_hist) == 0:
        raise ValueError(f"No historical records found for {state} ({season}).")

    last_year = st_hist["season_year"].max()

    if target_year <= last_year:
        raise ValueError(f"Target year {target_year} is historical. Latest complete {season} season is {last_year}.")
    if target_year > last_year + 2:
        raise ValueError(f"Target year {target_year} exceeds the maximum allowed 2-step horizon (up to {last_year + 2}).")

    norm_row = normals.loc[(normals["state"] == state) & (normals["season"] == season), "normal_rainfall_mm"]
    norm_val = norm_row.values[0]

    curr_data = dict(zip(st_hist["season_year"], st_hist["seasonal_rainfall_mm"]))

    for step_yr in range(last_year + 1, target_year + 1):
        l1 = curr_data.get(step_yr - 1)
        l2 = curr_data.get(step_yr - 2)
        l3 = curr_data.get(step_yr - 3)
        roll = np.mean([l1, l2, l3])

        row_dict = {
            "state": state,
            "SEASON_CODE": 0 if season == "Kharif" else 1,
            "LAG_1_ANOM": l1 - norm_val,
            "LAG_2_ANOM": l2 - norm_val,
            "LAG_3_ANOM": l3 - norm_val,
            "ROLL_MEAN_ANOM": roll - norm_val,
        }
        df_step = pd.DataFrame([row_dict])
        X_step = ct.transform(df_step)
        pred_anom = model.predict(X_step)[0]
        pred_rain = max(0.0, float(pred_anom + norm_val))
        curr_data[step_yr] = pred_rain

    final_pred = curr_data[target_year]
    diff = final_pred - norm_val

    return {
        "state": state,
        "season": season,
        "target_year": target_year,
        "forecast_rainfall_mm": round(final_pred, 2),
        "normal_rainfall_mm": round(norm_val, 2),
        "difference_from_normal_mm": round(diff, 2),
        "model_name": "Ridge Linear Regression",
        "typical_test_rmse_mm": 49.06,
    }


# ==============================================================================
# CROP RECOMMENDATION
# ==============================================================================

def recommend_crops(
    N: float, P: float, K: float, temperature: float, humidity: float, ph: float, rainfall: float
) -> list:
    """Original benchmark recommendation."""
    model, encoder = _load_crop_artifacts()
    input_df = pd.DataFrame([{
        "N": float(N), "P": float(P), "K": float(K),
        "temperature": float(temperature), "humidity": float(humidity),
        "ph": float(ph), "rainfall": float(rainfall),
    }])
    probs = model.predict_proba(input_df)[0]
    top3_idx = np.argsort(probs)[-3:][::-1]
    recommendations = []
    for idx in top3_idx:
        crop_name = encoder.inverse_transform([idx])[0]
        conf = float(probs[idx])
        recommendations.append({"crop": crop_name, "confidence": round(conf * 100, 2)})
    return recommendations


def recommend_crops_district(soil_params: dict, climate_params: dict) -> list:
    """
    Real-world crop recommendation using SoilGrids and ERA5 parameters.
    """
    model, encoder = _load_crop_new_artifacts()

    input_df = pd.DataFrame([{
        "soil_ph_h2o_0_30cm": float(soil_params.get("soil_ph_h2o_0_30cm", 6.8)),
        "soil_total_n_g_kg_0_30cm": float(soil_params.get("soil_total_n_g_kg_0_30cm", 1.0)),
        "soil_soc_g_kg_0_30cm": float(soil_params.get("soil_soc_g_kg_0_30cm", 10.0)),
        "soil_cec_cmol_kg_0_30cm": float(soil_params.get("soil_cec_cmol_kg_0_30cm", 18.0)),
        "soil_clay_pct_0_30cm": float(soil_params.get("soil_clay_pct_0_30cm", 25.0)),
        "soil_sand_pct_0_30cm": float(soil_params.get("soil_sand_pct_0_30cm", 40.0)),
        "soil_silt_pct_0_30cm": float(soil_params.get("soil_silt_pct_0_30cm", 35.0)),
        "temp_mean_c": float(climate_params.get("temp_mean_c", 25.0)),
        "humidity_pct": float(climate_params.get("humidity_pct", 70.0)),
        "rainfall_mm": float(climate_params.get("rainfall_mm", 200.0)),
        "solar_mj_m2_day": float(climate_params.get("solar_mj_m2_day", 17.5)),
        "wind_m_s": float(climate_params.get("wind_m_s", 2.0)),
        "elevation_m": float(climate_params.get("elevation_m", 200.0)),
    }])

    probs = model.predict_proba(input_df)[0]
    top3_idx = np.argsort(probs)[-3:][::-1]
    recommendations = []
    for idx in top3_idx:
        crop_name = encoder.inverse_transform([idx])[0]
        conf = float(probs[idx])
        recommendations.append({"crop": crop_name, "confidence": round(conf * 100, 2)})
    return recommendations


# ==============================================================================
# YIELD PREDICTION
# ==============================================================================

def predict_yield(state: str, crop: str, season: str, rainfall: float, year: int):
    """Original state-level yield model."""
    pipe, normals, history = _load_yield_artifacts()
    matches = history[
        (history["state"].str.lower() == state.lower())
        & (history["crop"].str.lower() == crop.lower())
        & (history["season"].str.lower() == season.lower())
    ]
    if len(matches) < 3:
        return None, f"Not available: Insufficient state historical yield data for {crop} in {state}."

    norm_match = normals[
        (normals["state"].str.lower() == state.lower())
        & (normals["season"].str.lower() == season.lower())
    ]
    norm_val = norm_match["normal_rainfall_mm"].values[0] if len(norm_match) > 0 else rainfall
    rain_anom = rainfall - norm_val

    input_df = pd.DataFrame([{
        "state": state,
        "crop": crop.lower(),
        "season": season,
        "RAIN_MM_AVG": rainfall,
        "RAIN_ANOM": rain_anom,
        "YEAR": min(year, 2014),
    }])
    predicted_yield = max(0.05, round(float(pipe.predict(input_df)[0]), 2))
    return predicted_yield, "Available"


def predict_district_yield(crop: str, season: str, soil_params: dict, climate_params: dict, year: int = 2026):
    """Real-world district-level yield predictor."""
    model = _load_yield_new_artifacts()
    input_row = pd.DataFrame([{
        "dominant_crop": crop,
        "season": season,
        "soil_ph_h2o_0_30cm": float(soil_params.get("soil_ph_h2o_0_30cm", 6.8)),
        "soil_total_n_g_kg_0_30cm": float(soil_params.get("soil_total_n_g_kg_0_30cm", 1.0)),
        "soil_soc_g_kg_0_30cm": float(soil_params.get("soil_soc_g_kg_0_30cm", 10.0)),
        "soil_cec_cmol_kg_0_30cm": float(soil_params.get("soil_cec_cmol_kg_0_30cm", 18.0)),
        "soil_clay_pct_0_30cm": float(soil_params.get("soil_clay_pct_0_30cm", 25.0)),
        "soil_sand_pct_0_30cm": float(soil_params.get("soil_sand_pct_0_30cm", 40.0)),
        "temp_mean_c": float(climate_params.get("temp_mean_c", 25.0)),
        "humidity_pct": float(climate_params.get("humidity_pct", 70.0)),
        "rainfall_mm": float(climate_params.get("rainfall_mm", 200.0)),
        "solar_mj_m2_day": float(climate_params.get("solar_mj_m2_day", 17.5)),
        "wind_m_s": float(climate_params.get("wind_m_s", 2.0)),
        "elevation_m": float(climate_params.get("elevation_m", 200.0)),
        "crop_year": min(year, 2015),
    }])
    pred = float(model.predict(input_row)[0])
    return max(0.1, round(pred, 2))


# ==============================================================================
# END-TO-END PIPELINES
# ==============================================================================

def run_pipeline(state: str, season: str, target_year: int, soil_inputs: dict) -> dict:
    rain_result = forecast_rainfall(state, season, target_year)
    est_rainfall = rain_result["forecast_rainfall_mm"]

    crops = recommend_crops(
        N=soil_inputs.get("N", 50.0),
        P=soil_inputs.get("P", 50.0),
        K=soil_inputs.get("K", 50.0),
        temperature=soil_inputs.get("temperature", 25.0),
        humidity=soil_inputs.get("humidity", 70.0),
        ph=soil_inputs.get("ph", 6.5),
        rainfall=est_rainfall,
    )

    recommendations_with_yield = []
    for c in crops:
        crop_name = c["crop"]
        y_val, y_status = predict_yield(state, crop_name, season, est_rainfall, target_year)
        recommendations_with_yield.append({
            "crop": crop_name,
            "confidence": c["confidence"],
            "expected_yield_t_ha": y_val,
            "yield_status": y_status,
        })

    return {
        "state": state,
        "season": season,
        "target_year": target_year,
        "rainfall_forecast": rain_result,
        "recommendations": recommendations_with_yield,
    }


def run_district_pipeline(state: str, district: str, season: str, target_year: int, user_overrides: dict = None) -> dict:
    """
    Intelligent pipeline with automatic SoilGrids & geography lookup for any Indian district!
    """
    # 1. Look up district profile
    profile = get_district_profile(state, district)
    
    # 2. Allow user overrides if provided
    if user_overrides:
        profile.update(user_overrides)
        
    # 3. Forecast state-level seasonal rainfall
    rain_result = forecast_rainfall(state, season, target_year)
    est_rainfall = rain_result["forecast_rainfall_mm"]
    profile["rainfall_mm"] = est_rainfall

    # 4. Recommend crops using real-world 35k dataset
    crops = recommend_crops_district(soil_params=profile, climate_params=profile)

    # 5. Predict yield for each recommended crop
    recommendations_with_yield = []
    for c in crops:
        crop_name = c["crop"]
        y_val = predict_district_yield(
            crop=crop_name, season=season, soil_params=profile, climate_params=profile, year=target_year
        )
        recommendations_with_yield.append({
            "crop": crop_name,
            "confidence": c["confidence"],
            "expected_yield_t_ha": y_val,
            "yield_status": "Available",
        })

    return {
        "state": state,
        "district": district,
        "season": season,
        "target_year": target_year,
        "district_profile": profile,
        "rainfall_forecast": rain_result,
        "recommendations": recommendations_with_yield,
    }


if __name__ == "__main__":
    print("=== AQUAFARM DISTRICT INTELLIGENCE PIPELINE DEMO ===")
    test_state = "Punjab"
    test_dist = "Ludhiana"
    test_season = "Kharif"
    test_year = 2026

    res = run_district_pipeline(test_state, test_dist, test_season, test_year)
    prof = res["district_profile"]
    print(f"\nRegion: {res['state']}, {res['district']} | Season: {res['season']} {res['target_year']}")
    print(f"Auto-filled Geography: Elevation={prof['elevation_m']}m, Soil pH={prof['soil_ph_h2o_0_30cm']}, Clay={prof['soil_clay_pct_0_30cm']}%, Nitrogen={prof['soil_total_n_g_kg_0_30cm']} g/kg")
    print(f"Forecast Rainfall: {res['rainfall_forecast']['forecast_rainfall_mm']} mm/mo (Normal: {res['rainfall_forecast']['normal_rainfall_mm']} mm/mo)")

    print("\nTop 3 Recommended Crops & Yield Estimates:")
    for i, rec in enumerate(res["recommendations"], 1):
        print(f"  {i}. {rec['crop']:18s} | Confidence: {rec['confidence']}% | Expected Yield: {rec['expected_yield_t_ha']} t/ha")
