# AquaFarm: Water-Aware Crop Recommendation and Yield Prediction System

**AquaFarm** is a machine learning system designed to help Indian farmers, agronomists, and agricultural planners make water-conscious crop choices. It bridges the gap between regional meteorological trends and agronomic decision-making by forecasting seasonal rainfall at the state level, recommending the top three suitable crops using soil and environmental conditions, and estimating expected crop yield in tonnes per hectare.

The system features **District Intelligence with Automatic SoilGrids Lookups**: when a user selects their Indian State and District (from 650+ districts nationwide), the system **automatically retrieves their local root-zone soil properties (pH, Nitrogen, Organic Carbon, Clay %, Sand %, CEC) and topography (Elevation)**, eliminating the need for farmers to manually measure or guess complex soil parameters.

---

## 1. Project Objective

Indian agriculture is heavily rain-fed and exposed to monsoon volatility. Traditional crop recommendation systems often treat rainfall as an arbitrary static input. **AquaFarm** connects multi-decade historical weather patterns to agricultural modeling:
1. **Forecasts Upcoming Seasonal Rainfall:** Estimates average monthly precipitation (in mm/month) for any Indian state during **Kharif** (monsoon) or **Rabi** (winter) using 45 years of gridded data.
2. **Automates Soil & Geographic Lookups:** Retrieves high-resolution SoilGrids and ERA5 parameters across 652 Indian districts.
3. **Recommends the Top 3 Suitable Crops:** Evaluates regional suitability using Random Forest classification with model-estimated confidence percentages.
4. **Predicts Expected Crop Yield:** Estimates crop productivity in tonnes per hectare ($t/\text{ha}$) using multi-decade production statistics.
5. **Interactive Streamlit Dashboard:** Delivers end-to-end insights via an accessible two-tab user interface.

---

## 2. How AquaFarm Works

```mermaid
flowchart TD
    A["User Selects: State, District, Season & Target Year"] --> B["Automatic SoilGrids & Geography Lookup (650+ Districts)"]
    B --> C["Precomputed: Elevation, Soil pH, Clay %, Nitrogen, Organic Carbon"]
    A --> D["Module 1: Rainfall Forecast (Ridge Regression / 45-Year IMD Grids)"]
    D -->|"Forecasted Seasonal Rain (mm/mo)"| E["Module 2: Crop Recommendation (Random Forest Classifier)"]
    C --> E
    E -->|"Top 3 Recommended Crops"| F["Module 3: Yield Prediction (Random Forest Regressor)"]
    C --> F
    D --> F
    F --> G["Streamlit Dashboard (app.py): Metrics, Rain Trajectory & Yield (t/ha)"]
```

1. **Step 1:** The user selects an Indian state and district (e.g. *Punjab $\rightarrow$ Ludhiana*, *Maharashtra $\rightarrow$ Pune*, *Rajasthan $\rightarrow$ Jaipur*).
2. **Step 2:** The system automatically loads that district's true elevation, soil pH, nitrogen, and clay percentage.
3. **Step 3:** The rainfall model calculates historical seasonal anomalies and estimates expected monthly rainfall for that state and season.
4. **Step 4:** The estimated rainfall, together with the auto-populated soil properties, is evaluated by the crop recommendation model to identify the **top 3 suitable crops**.
5. **Step 5:** The yield prediction module projects the productivity in tonnes per hectare for each recommended crop.
6. **Step 6:** Results are presented in Streamlit alongside historical trends and model evaluation benchmarks.

---

## 3. Folder Structure

```text
AquaFarm-antigravity/
│
├── data/
│   ├── rainfall/
│   │   ├── processed_imd/              # 2000–2014 yearly Parquets & 2015–2025 daily Parquet
│   │   └── raw_imd/                    # 1981–2015 raw IMD NetCDF files (.nc)
│   ├── crop/
│   │   ├── Crop_recommendation.csv     # Curated benchmark dataset (2,200 rows)
│   │   └── Crop_recomendation_new.csv  # Real-world district dataset (34,903 rows, 48 cols)
│   ├── yield/
│   │   └── crop_production.csv         # Ministry of Agriculture historical production (246k rows)
│   └── boundaries/
│       └── india_state.geojson         # Official state boundary polygons
│
├── notebooks/
│   ├── 01_rainfall.ipynb               # Rainfall data engineering, 6 EDA plots & anomaly modeling
│   ├── 02_crop.ipynb                   # Curated crop classification & top-3 ranking
│   ├── 02_crop_recommendation_new.ipynb# Large real-world 35k crop recommendation notebook
│   ├── 03_yield.ipynb                  # State-level aggregation, rainfall joining & yield modeling
│   └── 03_yield_new.ipynb              # District-level yield modeling on 35k real-world dataset
│
├── processed/
│   ├── district_soil_profiles.csv      # Auto-fill lookup table for 652 Indian districts
│   ├── rainfall/                       # Monthly grid (2.68M rows), state seasonal rainfall & features
│   ├── crop/                           # Cleaned, train & test crop datasets
│   └── yield/                          # Cleaned state-level yield & joined feature parquets
│
├── models/
│   ├── rainfall/                       # Ridge model, preprocessor, climatology normals & metrics
│   ├── crop/                           # Random Forest models (benchmark & real-world 35k), encoders
│   └── yield/                          # Random Forest yield models (state & district), metrics
│
├── pipeline.py                         # Reusable inference functions with district intelligence
├── app.py                              # Streamlit dashboard with district auto-fill
├── requirements.txt                    # Project dependencies
└── README.md                           # Complete documentation & presentation guide
```

---

## 4. Dataset Sources & Descriptions

| Dataset | Source | Records | Features | Purpose in Project |
| :--- | :--- | :---: | :--- | :--- |
| **Gridded Rainfall (IMD)** | India Meteorological Department | 1981–2014 | `point, lat, lon, date, rain_mm` | 0.25° grid (~4,964 land points), daily mm |
| **Gridded Rainfall (HF)** | HuggingFace Daily India Rain | 2015–2025 | `point, lat, lon, date, rain_mm` | 0.25° grid, daily mm (20M rows) |
| **District Profiles (New)** | SoilGrids (ISRIC) + ERA5 Reanalysis | 34,903 rows | 48 features (Soil texture, nutrients, climate, elevation) | Real-world district intelligence across 652 districts in 34 states (1997–2015) |
| **Crop Production Yield** | Ministry of Agriculture & Farmers Welfare | 246,091 rows | `State_Name, District_Name, Crop_Year, Season, Crop, Area, Production` | Historical agricultural productivity statistics |
| **State Boundaries** | Survey of India / Community Vector Boundaries | 35 polygons | `NAME_1, geometry` | Spatial joining of 4,964 grid points to states |

---

## 5. Rainfall Season Definitions & Compatibility

- **Geographical Scope:** Indian State Level (district records aggregated to state level).
- **Kharif Season:** June, July, August, September (4 months).  
  $$\text{Seasonal Rainfall} = \frac{\sum_{m=6}^9 \text{Monthly Rain}}{4} \quad (\text{mm/month})$$
- **Rabi Season:** October, November, December of year $Y$, and January, February, March of year $Y+1$ (6 months). Season year = start year $Y$.  
  $$\text{Seasonal Rainfall} = \frac{\sum \text{Rainfall over 6 months}}{6} \quad (\text{mm/month})$$
- **Rainfall Compatibility Note:** The crop dataset contains a feature labeled `rainfall`. In Notebook 1, rainfall is expressed as average monthly precipitation. While distributions overlap, they represent different observational contexts; recommendations should be treated as guidance rather than identical physical quantities.

---

## 6. Models Evaluated and Results

### A. Seasonal Rainfall Estimation (Target: Seasonal Anomaly in mm/month)
- Chronological Split: 1984–2016 (Training, 80%), 2017–2025 (Testing, 20%).
- Validation: 4 expanding-window folds inside training years (last 12 years in 3-year blocks).

| Model | Mean CV RMSE (mm) | Test MAE (mm) | Test RMSE (mm) | Test $R^2$ | Skill Score | Selection Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Normal Reference (Baseline)** | 59.25 | 29.70 | 51.37 | 0.926 | 0.000 | Baseline |
| **Linear Regression (OLS)** | 58.61 | 28.44 | 49.07 | 0.933 | +0.045 | Evaluated |
| **Ridge Regression** | **58.60** | **28.44** | **49.06** | **0.933** | **+0.045** | **SELECTED (Lowest CV RMSE & stable L2 penalty)** |
| **Random Forest Regressor** | 60.19 | 29.51 | 51.40 | 0.926 | -0.000 | Evaluated |
| **XGBoost Regressor** | 62.60 | 30.56 | 56.87 | 0.909 | -0.107 | Overfitted to Anomaly Noise |

---

### B. Real-World District Crop Recommendation (34,903 Records, 24 Major Crops)
Tested on **6,599 unseen test district observations** (evaluated in `notebooks/02_crop_recommendation_new.ipynb`):

| Model | Top-1 Accuracy | Top-3 Accuracy | Top-5 Accuracy | Macro F1 | Selection Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | 55.36% | 84.38% | 92.20% | 0.3541 | Evaluated |
| **Decision Tree Classifier** | 76.86% | 88.94% | 93.30% | 0.6559 | Evaluated |
| **XGBoost Classifier** | 81.91% | 95.67% | 98.11% | 0.7226 | Evaluated |
| **Random Forest Classifier** | **83.47%** | **96.61%** | **98.65%** | **0.7554** | **SELECTED (Best Real-World Generalization)** |

*Key Insight:* In real-world agriculture, multiple crops can thrive in the same district and season. The **96.61% Top-3 Accuracy** proves that the model almost always identifies the true viable crop within its top 3 recommendations.

---

### C. Real-World District Yield Prediction (32,414 Records, Target: $t/\text{ha}$)
Tested on **4,890 unseen district observations** across chronological test years 2012–2015 (evaluated in `notebooks/03_yield_new.ipynb` without hardware-dependent fit times):

| Model | Test MAE ($t/\text{ha}$) | Test RMSE ($t/\text{ha}$) | Test $R^2$ Score | Selection Status |
| :--- | :---: | :---: | :---: | :--- |
| **Ridge Linear Regression** | 3.604 | 9.089 | 0.8292 | Baseline |
| **Random Forest Regressor** | 2.487 | 8.941 | 0.8347 | Evaluated |
| **Artificial Neural Network (ANN)** | 3.114 | 8.236 | 0.8597 | Evaluated (Strong Non-linear Fit) |
| **XGBoost Regressor** | **2.496** | **8.016** | **0.8671** | **SELECTED (Lowest RMSE & Highest $R^2$)** |

---

### D. Benchmark Models (Original 2,200 Sample Benchmark)
Evaluated in `notebooks/02_crop.ipynb` and `notebooks/03_yield.ipynb`:
- **Benchmark Crop Model (Random Forest):** 99.55% Test Accuracy, 100.0% Top-3 Accuracy.
- **State-Level Yield Model (Random Forest):** Test RMSE = 0.849 $t/\text{ha}$, $R^2 = 0.978$.

---

## 7. Installation and Execution

### Prerequisites
- Python 3.10 to 3.13
- Git

### Installation
```bash
git clone <repo-url>
cd Aquafarm-antigravity
pip install -r requirements.txt
```

### Notebook Execution Order
Run the notebooks in this order to regenerate their outputs and charts:
```bash
# 1. Rainfall Estimation (45-year IMD gridded series)
python -m nbconvert --to notebook --execute --inplace notebooks/01_rainfall.ipynb

# 2. Crop Recommendation (Real-world 35k dataset & benchmark)
python -m nbconvert --to notebook --execute --inplace notebooks/02_crop_recommendation_new.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/02_crop.ipynb

# 3. Yield Prediction (District-level 32k dataset & state benchmark)
python -m nbconvert --to notebook --execute --inplace notebooks/03_yield_new.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/03_yield.ipynb
```

### Launch the Streamlit App
```bash
streamlit run app.py
```

---

## 8. District Intelligence Auto-Fill Feature

In standard crop recommendation tools, farmers are expected to enter obscure numbers like Soil Organic Carbon, Cation Exchange Capacity (CEC), or Clay %. In reality, Indian farmers only have access to basic Soil Health Cards.

AquaFarm solves this by incorporating a **District Intelligence Lookup** covering **652 districts**:
- The user selects: **State** (e.g. *Punjab*) $\rightarrow$ **District** (e.g. *Ludhiana*).
- The app automatically fills:
  - **Elevation:** $240\text{ m}$
  - **Soil pH:** $7.80$
  - **Clay Percentage:** $28.02\%$
  - **Total Nitrogen:** $0.84\text{ g/kg}$
  - **Organic Carbon:** $10.28\text{ g/kg}$
- Farmers who have an official Soil Health Card can optionally adjust Nitrogen or pH via an expander.

---

## 9. Limitations and Assumptions

1. **Rainfall Predictability:** Autoregressive lags provide statistical climatology baselines (+4.5% skill over normal). Long-range atmospheric phenomena (such as El Niño / La Niña) require numerical weather prediction models.
2. **Aggregated District Statistics:** District yields reflect broad agricultural reporting. Micro-farm management practices, seed varieties, and localized drip irrigation will influence individual farm yields.
3. **Fertiliser Advice:** Recommended soil inputs reflect general agronomic suitability; actual fertilizer application must follow local Krishi Vigyan Kendra (KVK) soil test reports.

---

## 10. How to Explain AquaFarm in 2 Minutes (Presentation Script)

> *"Good morning, respected teacher and evaluators. Today I am presenting **AquaFarm: A Water-Aware Crop Recommendation and Yield Prediction System with District Intelligence**.*
>
> *### 1. The Problem*
> *Indian agriculture depends heavily on the monsoon, but traditional crop tools treat rainfall as a static, disconnected number and demand obscure soil parameters that farmers do not know. Recommending high-water crops without checking regional water outlooks leads to severe crop failure.*
>
> *### 2. How the Rainfall Model Works*
> *We analyzed 45 years of daily gridded meteorological data from IMD and HuggingFace across 4,964 land points. We aggregated this into Kharif and Rabi seasons for all Indian states. Using chronological expanding-window validation to prevent future data leakage, our Ridge Regression model estimates upcoming seasonal rainfall, achieving a positive skill score of +4.5% over the climatological normal.*
>
> *### 3. District Intelligence & Auto-Fill*
> *Instead of forcing farmers to measure complex soil properties, we built a geographical lookup covering **652 Indian districts across 34 states**. When a farmer selects their state and district (for example, Punjab and Ludhiana), the system automatically populates high-resolution SoilGrids measurements: elevation (240 m), soil clay content (28%), soil pH (7.8), and organic carbon.*
>
> *### 4. How the Crop Recommendation Model Works*
> *Rather than relying solely on a small synthetic Kaggle dataset, we conducted a comparative study using a **34,903-record real-world district dataset spanning 18 years across 24 major crops**. Our Random Forest model achieves **83.5% Top-1 accuracy** and **96.6% Top-3 accuracy**, ensuring that the farmer is presented with realistic, agronomically viable crop choices.*
>
> *### 5. How the Yield Model Works*
> *For each recommended crop, our yield regression model projects expected productivity in tonnes per hectare, achieving an $R^2$ of up to 0.87 on unseen future years.*
>
> *### 6. Summary*
> *Through our clean Streamlit app, a farmer simply selects their state, district, and season. The app automatically looks up their soil, forecasts the monsoon, recommends the top 3 crops, and estimates expected yield. It is a scientifically grounded, data-driven tool designed for real Indian agriculture.*

