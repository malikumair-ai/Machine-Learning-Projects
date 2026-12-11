# 🏠 California House Price Prediction

An end-to-end machine learning project that predicts the **median house value** of California census blocks using the 1990 California Housing dataset. The notebook covers the complete workflow: exploratory data analysis, preprocessing with leak-free pipelines, a baseline model, cross-validated model selection, hyperparameter tuning, final evaluation, and a reusable prediction function.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![Task](https://img.shields.io/badge/Task-Regression-informational)

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Workflow](#-workflow)
- [Key EDA Insights](#-key-eda-insights)
- [Results](#-results)
- [Installation & Usage](#-installation--usage)
- [Making a Prediction](#-making-a-prediction)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🎯 Project Overview

**Goal:** Predict `median_house_value` (in US dollars) for a block group from its location, housing characteristics, and neighbourhood income.

**Problem type:** Supervised learning – regression.

**Primary metric:** RMSE (secondary: MAE and R²).

**Highlights**

- Leak-free preprocessing using `Pipeline` and `ColumnTransformer`
- Baseline Linear Regression compared against Ridge, Lasso, Random Forest and Histogram Gradient Boosting
- 5-fold cross-validation for fair model comparison
- `GridSearchCV` over 243 hyperparameter combinations (1,215 fits)
- Test set used **only once**, for the final evaluation
- Residual analysis and a ready-to-use `predict_house_price()` function

---

## 📊 Dataset

| Property | Value |
|---|---|
| Name | California Housing Prices |
| Source | [Kaggle – camnugent/california-housing-prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices) |
| File | `housing.csv` |
| Rows | 20,640 |
| Columns | 10 (9 features + 1 target) |
| Target | `median_house_value` |
| Missing values | `total_bedrooms` (207 rows, about 1%) |
| Duplicate rows | 0 |

**Feature description**

| Column | Description |
|---|---|
| `longitude` | How far west the block is (higher = farther west) |
| `latitude` | How far north the block is (higher = farther north) |
| `housing_median_age` | Median age of houses in the block (lower = newer) |
| `total_rooms` | Total rooms in the block |
| `total_bedrooms` | Total bedrooms in the block |
| `population` | Total people living in the block |
| `households` | Total households in the block |
| `median_income` | Median household income (in tens of thousands of USD) |
| `ocean_proximity` | Location relative to the ocean (`<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`, `ISLAND`) |
| `median_house_value` | **Target:** median house value in USD |

---

## 📁 Project Structure

```
house_price_prediction/
├── house_price_prediction.ipynb   # Main notebook (EDA → modelling → inference)
├── housing.csv                    # Dataset
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## 🔄 Workflow

1. **Setup & configuration**: imports, random seed (`42`), global settings
2. **Load data**: read `housing.csv`
3. **Exploratory Data Analysis**: structure, missing values, duplicates, descriptive statistics, distributions, outliers, correlations
4. **Preprocessing**: train/test split (80/20) and a `ColumnTransformer` pipeline
   - Numeric: median imputation → standard scaling
   - Categorical: most-frequent imputation → one-hot encoding
5. **Baseline model**: Linear Regression (no CV, no tuning)
6. **Model selection**: 5-fold CV across five models
7. **Hyperparameter tuning**: `GridSearchCV` on the best model
8. **Retraining**: fit the tuned model on the full training set
9. **Final evaluation**: train vs. test metrics and residual plots
10. **Predictive system**: reusable function for new inputs

---

## 🔍 Key EDA Insights

- The dataset has 8 numeric features and one categorical feature (`ocean_proximity`).
- Only `total_bedrooms` has missing values.
- The target is **right-skewed and capped**: 965 blocks sit exactly at the ceiling value of 500,001.
- `housing_median_age` also looks capped at 52 years (1,273 blocks).
- Several features (`total_rooms`, `total_bedrooms`, `population`, `households`) are heavily skewed with large outliers.
- `median_income` is by far the strongest predictor (correlation ≈ **0.69** with the target).
- Room, bedroom, population and household counts are highly correlated with each other (multicollinearity).
- The `ISLAND` category has only 5 rows.

---

## 🏆 Results

### Cross-validated model comparison (training set, 5-fold)

| Model | CV RMSE | CV MAE | CV R² |
|---|---:|---:|---:|
| **HistGradientBoosting** | **48,190.82** | **32,197.73** | **0.826** |
| Random Forest | 49,357.99 | 32,229.76 | 0.818 |
| Ridge | 68,595.62 | 49,664.33 | 0.648 |
| Lasso | 68,603.23 | 49,667.26 | 0.648 |
| Linear Regression | 68,604.16 | 49,667.16 | 0.648 |

### Final model: tuned HistGradientBoostingRegressor

**Best hyperparameters:** `learning_rate=0.1`, `max_depth=None`, `max_leaf_nodes=63`, `min_samples_leaf=20`, `l2_regularization=0.1`

| Stage | RMSE | MAE | R² |
|---|---:|---:|---:|
| Baseline (Linear Regression) – Test | 70,059.19 | 50,670.49 | 0.625 |
| Tuned HistGB – CV (RMSE only) | 47,408.36 | – | – |
| Tuned HistGB – Train | 35,909.83 | 24,480.56 | 0.904 |
| **Tuned HistGB – Test** | **47,169.69** | **30,947.70** | **0.830** |

**Takeaway:** The tuned gradient boosting model reduces test RMSE by roughly **33%** compared to the Linear Regression baseline (about $70.1K → $47.2K), and explains about 83% of the variance in house values on unseen data.

---

## ⚙️ Installation & Usage

**1. Clone the repository**

```bash
git clone https://github.com/Malik21131918-oss/<your-repo-name>.git
cd <your-repo-name>
```

**2. Create and activate a virtual environment (recommended)**

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Launch the notebook**

```bash
jupyter notebook house_price_prediction.ipynb
```

Run all cells from top to bottom. Make sure `housing.csv` is in the same folder as the notebook (or update `CSV_PATH` in the configuration cell).

> ⏱️ The grid search runs 1,215 model fits and can take several minutes depending on your CPU.

---

## 🔮 Making a Prediction

The notebook includes a helper function that wraps the trained pipeline:

```python
price = predict_house_price(
    model=hgb_best,
    longitude=-122.23,
    latitude=37.88,
    housing_median_age=41,
    total_rooms=880,
    total_bedrooms=129,
    population=322,
    households=126,
    median_income=8.3252,
    ocean_proximity="NEAR BAY",
)

print(f"Predicted median house value: ${price:,.0f}")
```

Example output: `Predicted median house value: $460,493`

`total_bedrooms` may be passed as `np.nan`; the pipeline imputes it automatically.

---

## ⚠️ Limitations

- The data is from the **1990 census**, so predictions do not reflect current market prices.
- Each row is a **block group**, not an individual house, so predictions are for the typical home in an area.
- The target is capped at \$500,001, so the model cannot learn or predict values above that ceiling.
- A noticeable gap between train RMSE (≈ 35.9K) and test RMSE (≈ 47.2K) suggests some overfitting.
- The trained model is not saved to disk in the notebook.

---

## 🚀 Future Improvements

- Add engineered ratio features: `rooms_per_household`, `bedrooms_per_room`, `population_per_household`
- Try a log transformation of the target variable
- Tune additional `HistGradientBoostingRegressor` settings such as `max_iter` and `max_bins`
- Compare with XGBoost or LightGBM
- Perform error analysis by location and price range
- Use spatial or grouped cross-validation to account for geographic correlation
- Save the final pipeline with `joblib` and serve it through a simple API or web app

---

## 👤 Author

**Malik Umair**
Computer Science student at UMT Lahore, focused on AI, Data Science and Software Engineering.

- GitHub: [Malik21131918-oss](https://github.com/Malik21131918-oss)

---

⭐ If you found this project helpful, consider giving it a star!
