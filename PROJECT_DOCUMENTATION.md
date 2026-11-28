# Road Accident Risk Predictor — Project Documentation

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Project Structure](#2-project-structure)
3. [Dataset Description](#3-dataset-description)
4. [Step-by-Step Pipeline](#4-step-by-step-pipeline)
   - [Step 1: Environment Setup & Dependencies](#step-1-environment-setup--dependencies)
   - [Step 2: Data Loading & Exploration](#step-2-data-loading--exploration)
   - [Step 3: Data Preprocessing](#step-3-data-preprocessing)
   - [Step 4: Feature Engineering (One-Hot Encoding)](#step-4-feature-engineering-one-hot-encoding)
   - [Step 5: Train/Test Split](#step-5-traintest-split)
   - [Step 6: Baseline Model — Random Forest Regressor](#step-6-baseline-model--random-forest-regressor)
   - [Step 7: Model Evaluation (MAE)](#step-7-model-evaluation-mae)
   - [Step 8: Hyperparameter Tuning (GridSearchCV)](#step-8-hyperparameter-tuning-gridsearchcv)
   - [Step 9: Multi-Model Comparison](#step-9-multi-model-comparison)
   - [Step 10: Model Saving](#step-10-model-saving)
5. [Streamlit Web Application](#5-streamlit-web-application)
   - [UI Inputs](#ui-inputs)
   - [Feature Construction](#feature-construction)
   - [Prediction & Risk Classification](#prediction--risk-classification)
6. [Model Files](#6-model-files)
7. [How to Run](#7-how-to-run)
8. [Key Results](#8-key-results)
9. [Technology Stack](#9-technology-stack)

---

## 1. Project Overview

This project builds a **Road Accident Risk Predictor** — a machine learning system that predicts the **number of reported road accidents** based on road and environmental conditions.

The system:
- Trains a **Random Forest Regressor** (tuned via GridSearchCV) on a large dataset of road accident records.
- Compares multiple ML models (Decision Tree, Random Forest, AdaBoost, XGBoost).
- Deploys the best model as an interactive **Streamlit web application**.
- Classifies predictions into **Low / Medium / High** risk levels.

---

## 2. Project Structure

```
ingu'sproject/
├── data_sets.csv            # Raw dataset (172,585 records, 13 columns)
├── data_sets.ipynb          # Jupyter Notebook: full ML pipeline
├── app.py                   # Streamlit web application
├── rf_tuned_model.pkl       # Saved tuned Random Forest model (used in app)
├── accident_risk_model.pkl  # Saved XGBoost model (alternative)
└── PROJECT_DOCUMENTATION.md # This file
```

---

## 3. Dataset Description

**File:** `data_sets.csv`
**Size:** 172,585 rows × 13 columns
**No missing values** in any column.

| Column | Type | Description |
|---|---|---|
| `id` | int64 | Unique record identifier |
| `road_type` | object | Type of road: `highway`, `urban`, `rural` |
| `num_lanes` | int64 | Number of lanes (1–6) |
| `curvature` | float64 | Road curvature score (0.0–1.0) |
| `speed_limit` | int64 | Speed limit in km/h: 25, 35, 45, 55, 65, 70, 80 |
| `lighting` | object | Lighting condition: `daylight`, `dim`, `night` |
| `weather` | object | Weather condition: `clear`, `foggy`, `rainy` |
| `road_signs_present` | bool | Whether road signs are present |
| `public_road` | bool | Whether it is a public road |
| `time_of_day` | object | Time period: `morning`, `afternoon`, `evening` |
| `holiday` | bool | Whether it is a holiday |
| `school_season` | bool | Whether it is school season |
| `num_reported_accidents` | int64 | **Target variable** — number of reported accidents |

**Categorical unique values:**
- `road_type`: highway, urban, rural
- `lighting`: night, dim, daylight
- `weather`: clear, foggy, rainy
- `time_of_day`: afternoon, evening, morning

---

## 4. Step-by-Step Pipeline

### Step 1: Environment Setup & Dependencies

```python
pip install numpy pandas scikit-learn xgboost
```

**Libraries used:**
- `pandas` — data loading and manipulation
- `numpy` — numerical operations
- `scikit-learn` — ML models, preprocessing, evaluation
- `xgboost` — gradient boosting model
- `joblib` — model serialization
- `streamlit` — web app deployment

---

### Step 2: Data Loading & Exploration

```python
import pandas as pd
df = pd.read_csv("data_sets.csv")
df.head()       # Preview first 5 rows
df.shape        # (172585, 13)
df.info()       # Column types and non-null counts
df.isnull().sum()  # All zeros — no missing values
df.columns      # List all column names
```

**Key findings:**
- Dataset has **172,585 records** with **13 columns**.
- **Zero missing values** — no imputation needed.
- Mix of `int64`, `float64`, `bool`, and `object` types.

---

### Step 3: Data Preprocessing

**3a. Copy original data for safety:**
```python
df1 = df.copy()
```

**3b. Convert boolean columns to integers (0/1):**
```python
bool_cols = ['road_signs_present', 'public_road', 'holiday', 'school_season']
for col in bool_cols:
    df[col] = df[col].astype(int)
```

This converts `True/False` values to `1/0` for model compatibility.

---

### Step 4: Feature Engineering (One-Hot Encoding)

Categorical text columns are converted to binary dummy variables using **one-hot encoding** with `drop_first=True` to avoid multicollinearity.

```python
categorical_cols = ['road_type', 'lighting', 'weather', 'time_of_day']
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
```

**Resulting dummy columns:**
| Original Column | Dropped (Reference) | Kept Dummies |
|---|---|---|
| `road_type` | `highway` | `road_type_rural`, `road_type_urban` |
| `lighting` | `daylight` | `lighting_dim`, `lighting_night` |
| `weather` | `clear` | `weather_foggy`, `weather_rainy` |
| `time_of_day` | `afternoon` | `time_of_day_evening`, `time_of_day_morning` |

**3c. Convert remaining bool dummy columns to int:**
```python
bool_cols = df.select_dtypes(include='bool').columns
df[bool_cols] = df[bool_cols].astype(int)
```

**3d. Drop the `id` column (not a feature):**
```python
df = df.drop('id', axis=1)
```

**Final feature set (15 features):**
`num_lanes`, `curvature`, `speed_limit`, `road_signs_present`, `public_road`, `holiday`, `school_season`, `road_type_rural`, `road_type_urban`, `lighting_dim`, `lighting_night`, `weather_foggy`, `weather_rainy`, `time_of_day_evening`, `time_of_day_morning`

---

### Step 5: Train/Test Split

```python
from sklearn.model_selection import train_test_split

y = df['num_reported_accidents']
X = df.drop('num_reported_accidents', axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

| Split | Size |
|---|---|
| Training set | 138,068 rows × 15 features |
| Test set | 34,517 rows × 15 features |

---

### Step 6: Baseline Model — Random Forest Regressor

```python
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

---

### Step 7: Model Evaluation (MAE)

```python
from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_test, predictions)
# MAE: 0.74
```

**Mean Absolute Error (MAE) = 0.74**
This means the model's predictions differ from actual accident counts by ~0.74 on average.

---

### Step 8: Hyperparameter Tuning (GridSearchCV)

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100, 200],      # Number of trees
    'max_depth': [None, 5, 10, 20],      # Tree depth
    'min_samples_split': [2, 5, 10]      # Min samples to split a node
}

rf_model = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid,
    cv=3,
    scoring='neg_mean_absolute_error',
    n_jobs=1
)
grid_search.fit(X_train, y_train)
```

**Best Parameters Found:**
```
{'max_depth': 10, 'min_samples_split': 10, 'n_estimators': 200}
```

**Tuned Model MAE = 0.69** (improved from 0.74 baseline)

---

### Step 9: Multi-Model Comparison

Four regression models were trained and compared:

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from xgboost import XGBRegressor

models = {
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "AdaBoost":      AdaBoostRegressor(random_state=42),
    "XGBoost":       XGBRegressor(random_state=42)
}
```

**Results:**

| Model | MAE |
|---|---|
| Decision Tree | 0.9519 |
| Random Forest | 0.7388 |
| AdaBoost | 0.7280 |
| **XGBoost** | **0.6933** ✅ Best |

**XGBoost achieved the lowest MAE (0.6933)** among all tested models.

---

### Step 10: Model Saving

**Tuned Random Forest (used in Streamlit app):**
```python
import joblib
joblib.dump(best_model, 'rf_tuned_model.pkl')
loaded_model = joblib.load('rf_tuned_model.pkl')
```

**XGBoost model (alternative):**
```python
joblib.dump(models['XGBoost'], 'accident_risk_model.pkl')
```

---

## 5. Streamlit Web Application

**File:** `app.py`

The app loads the tuned Random Forest model and provides an interactive UI for real-time accident risk prediction.

### UI Inputs

The form is split into two columns:

**Left Column:**
| Input | Type | Options/Range |
|---|---|---|
| Road Type | Dropdown | highway, urban, rural |
| Number of Lanes | Slider | 1–6 |
| Curvature | Slider | 0.0–1.0 (step 0.01) |
| Speed Limit (km/h) | Dropdown | 25, 35, 45, 55, 65, 70, 80 |
| Lighting | Dropdown | daylight, dim, night |

**Right Column:**
| Input | Type | Options |
|---|---|---|
| Weather | Dropdown | clear, foggy, rainy |
| Time of Day | Dropdown | morning, afternoon, evening |
| Road Signs Present | Checkbox | True/False |
| Public Road | Checkbox | True/False |
| Holiday | Checkbox | True/False |
| School Season | Checkbox | True/False |

### Feature Construction

The `build_features()` function manually applies the same one-hot encoding logic used during training:

```python
def build_features(road_type, num_lanes, curvature, speed_limit, lighting,
                   weather, time_of_day, road_signs_present, public_road, holiday, school_season):
    features = {
        "num_lanes": num_lanes,
        "curvature": curvature,
        "speed_limit": speed_limit,
        "road_signs_present": int(road_signs_present),
        "public_road": int(public_road),
        "holiday": int(holiday),
        "school_season": int(school_season),
        "road_type_rural": int(road_type == "rural"),
        "road_type_urban": int(road_type == "urban"),
        "lighting_dim": int(lighting == "dim"),
        "lighting_night": int(lighting == "night"),
        "weather_foggy": int(weather == "foggy"),
        "weather_rainy": int(weather == "rainy"),
        "time_of_day_evening": int(time_of_day == "evening"),
        "time_of_day_morning": int(time_of_day == "morning"),
    }
    return pd.DataFrame([features])
```

### Prediction & Risk Classification

```python
prediction = model.predict(input_df)[0]
rounded = round(prediction, 2)

if prediction < 1:
    risk_level, color = "Low Risk 🟢", "green"
elif prediction < 2:
    risk_level, color = "Medium Risk 🟡", "orange"
else:
    risk_level, color = "High Risk 🔴", "red"
```

| Predicted Accidents | Risk Level |
|---|---|
| < 1.0 | 🟢 Low Risk |
| 1.0 – 1.99 | 🟡 Medium Risk |
| ≥ 2.0 | 🔴 High Risk |

---

## 6. Model Files

| File | Description |
|---|---|
| `rf_tuned_model.pkl` | Tuned Random Forest (MAE: 0.69) — **used in the app** |
| `accident_risk_model.pkl` | XGBoost model (MAE: 0.6933) — alternative |

---

## 7. How to Run

### Prerequisites
```bash
pip install streamlit pandas numpy scikit-learn xgboost joblib
```

### Run the Streamlit App
```bash
cd "path/to/ingu'sproject"
streamlit run app.py
```

Then open your browser at `http://localhost:8501`.

### Run the Notebook
Open `data_sets.ipynb` in Jupyter Notebook or JupyterLab and run all cells sequentially.

---

## 8. Key Results

| Metric | Value |
|---|---|
| Dataset size | 172,585 records |
| Number of features | 15 (after encoding) |
| Train/Test split | 80% / 20% |
| Baseline RF MAE | 0.74 |
| Tuned RF MAE | 0.69 |
| Best overall model | XGBoost (MAE: 0.6933) |
| Model used in app | Tuned Random Forest |

---

## 9. Technology Stack

| Tool | Purpose |
|---|---|
| Python 3.x | Core programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | ML models, GridSearchCV, train_test_split, MAE |
| XGBoost | Gradient boosting model |
| Joblib | Model serialization (.pkl files) |
| Streamlit | Interactive web application |
| Jupyter Notebook | Exploratory data analysis and model training |

---

*Documentation generated for the Road Accident Risk Predictor project.*
