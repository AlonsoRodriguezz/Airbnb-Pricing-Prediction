# Airbnb Europe Price Prediction

End-to-end Machine Learning library, prediction API, and web app built for nightly Airbnb listing prices prediction (2-night stay for 2 guests in EUR) across 10 European cities, leveraging data from [Kaggle's Airbnb Prices in European cities dataset](https://www.kaggle.com/datasets/thedevastator/airbnb-prices-in-european-cities/data).

---
## Repository structure

```bash
├── src/
│   └── airbnb_pricing/
│       ├── __init__.py
│       ├── train.py 
│       ├── metrics.py
│       ├── loader.py
│       ├── preprocess.py
│       └── feature_engineering.py
├── artifacts/
│   └── model.pkl
├── data/
│   └── airbnb_europe.csv
├── API/
│   ├── api.py
│   └── API.md
├── app/
│   └── streamlit_app.py
├── tests/
│    ├── test_feature_engineering.py
│    └── test_preprocess.py
├── extra/
│    └── EDA.ipynb
├── uv.lock
├── pyproject.toml
├── .gitignore
├── .python-version 
├── main.py
└── README.md
```

---
## Pipeline Overview

1. **Data Loading & Split:** `Loader` reads the CSV and `main.py` splits train/test (80/20) with `GroupShuffleSplit` grouped by `(lat, lng)` to prevent data leakage across repeated listings.

2. **Feature Engineering:** Five independent `sklearn`-compatible transformers (`PersonsPerBedroom`, `MetroToCenterRatio`, `LocationScore`, `HostTier`, `RatingIndex`) create new columns via `X.assign(...)`.

3. **Preprocessing:** `Transformer` applies `OneHotEncoder` to categorical columns (`city`, `room_type`), passes numerical + engineered columns through, and drops unused columns.

4. **Training & Tuning:** `LGBM` wraps the steps and a `TransformedTargetRegressor` (`log1p`/`expm1`) in a single `Pipeline`, tunes hyperparameters via Optuna using 5-fold `GroupKFold` CV (minimizing MAE), and exports the fitted pipeline to `artifacts/model.pkl` with `joblib`.

5. **Evaluation:** `Test` evaluates predictions on the holdout set using MAE, MedianAE, RMSE, RMSLE, and $R^2$.

---
## How to Run


### 1. Clone this Repository
```bash
git clone https://github.com/AlonsoRodriguezz/Final-Project-Computing-for-DS.git
cd Final-Project-Computing-for-DS
```

### 2. Setup
```bash
uv sync
```

### 3. Run the End-to-End Pipeline
Trains the model, saves `artifacts/model.pkl`, and prints test metrics:
```bash
uv run python main.py
```

### 4. Run Unit Tests
```bash
uv run pytest
```

### 5. Run the API and App
Start the FastAPI server from the repository root:
```bash
uv run uvicorn API.api:app
```
In a separate terminal, launch the Streamlit interface:
```bash
uv run streamlit run app/streamlit_app.py
```
---
## Guidelines - How to Scale this Project

All core components follow abstract base classes (`ABC`) to keep modules loosely coupled and enforce a consistent interface:

* **Add a new preprocessor:** Subclass `BasePreprocess` in `src/airbnb_pricing/preprocess.py`, implement `transform(self, X)` (and `fit(self, X, y=None)` if it learns from training data), and insert it into `steps` in `main.py`.

* **Add a new feature:** Subclass `FeatureEngineering` in `src/airbnb_pricing/feature_engineering.py`, implement `transform(self, X)` returning `X.assign(new_feature=...)`, append the column name to `FE_COLS`, and add the transformer to `steps` in `main.py`.

* **Add a new model:** Subclass `BaseModel` in `src/airbnb_pricing/train.py`, implement `fit(self, X, y)` and `predict(self, X)`, and replace `LGBM` in `main.py`.

* **Add a new metric:** Subclass `BaseMetrics` in `src/airbnb_pricing/test.py`, implement `compute(self, y_true, y_pred)`, and register it inside `Test.generate_results()`.

---
## Authorship
- Alonso Rodríguez
- Srinath Anand
- Eduardo Campos