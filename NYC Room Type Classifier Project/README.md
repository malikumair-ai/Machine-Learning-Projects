# 🏙️ NYC Airbnb Room Type Classification

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6+-orange?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?logo=pandas)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

An end-to-end machine learning project that predicts the **room type** of an Airbnb listing in New York City (`Entire home/apt`, `Private room`, or `Shared room`) using listing attributes such as price, location, availability, and review activity.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Tech Stack](#-tech-stack)
- [Project Workflow](#-project-workflow)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Data Cleaning & Preprocessing](#-data-cleaning--preprocessing)
- [Modeling Strategy](#-modeling-strategy)
- [Results](#-results)
- [Installation & Usage](#-installation--usage)
- [Model Artifact & Inference](#-model-artifact--inference)
- [Project Structure](#-project-structure)
- [Key Learnings](#-key-learnings)
- [Future Improvements](#-future-improvements)
- [Acknowledgements](#-acknowledgements)
- [Author](#-author)
- [License](#-license)

---

## 🔍 Overview

This project follows the **complete machine learning lifecycle** — from raw data exploration to a serialized, production-ready inference pipeline.

The emphasis is not only on model accuracy, but on **correct ML engineering practices**:

- Leakage-free preprocessing using `ColumnTransformer` + `Pipeline`
- A held-out test set that is touched **only once**, at the very end
- Metric selection appropriate for **imbalanced multi-class** data (Macro-F1)
- Cross-validated model comparison and hyperparameter search
- A single serialized artifact containing both preprocessing and model

---

## 🎯 Problem Statement

**Task:** Multi-class classification (3 classes)
**Target:** `room_type`

Given a listing's numerical and categorical attributes, predict which type of room is being offered.

**Why this is interesting:**
The target is **imbalanced** — `Shared room` is a small minority class. This makes plain accuracy misleading and forces careful decisions around evaluation metrics and class weighting.

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| **Source** | [Kaggle — New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) |
| **File** | `AB_NYC_2019.csv` |
| **Rows** | 48,895 |
| **Columns (raw)** | 16 |
| **Target classes** | 3 |
| **Year** | 2019 |

### Features Used

| Type | Columns |
|------|---------|
| **Numerical (8)** | `latitude`, `longitude`, `price`, `minimum_nights`, `number_of_reviews`, `reviews_per_month`, `calculated_host_listings_count`, `availability_365` |
| **Categorical (2)** | `neighbourhood_group`, `neighbourhood` |
| **Target** | `room_type` |

### Columns Dropped

| Column | Reason |
|--------|--------|
| `id`, `host_id` | Pure identifiers — no generalizable signal |
| `name`, `host_name` | Free text / high-cardinality nominal |
| `last_review` | Redundant with `reviews_per_month`; 10,052 missing values |

### Missing Values (raw data)

```
name                 16
host_name            21
last_review       10,052
reviews_per_month 10,052
```

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| **Language** | Python 3.10+ |
| **Data Handling** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | scikit-learn |
| **Serialization** | joblib |
| **Data Download** | kagglehub |
| **Environment** | Jupyter Notebook / Google Colab |

---

## 🔄 Project Workflow

```
Data Loading (Kaggle API)
        │
        ▼
Exploratory Data Analysis
(missing values, distributions, skewness,
 correlations, outliers, geo-scatter)
        │
        ▼
Data Cleaning & Outlier Capping
        │
        ▼
Stratified Train / Test Split (67% / 33%)
        │
        ▼
Preprocessing Pipeline
(ColumnTransformer: numeric + categorical)
        │
        ▼
Model Comparison — 3-Fold Stratified CV
(LR · Decision Tree · Random Forest · Gradient Boosting)
        │
        ▼
Hyperparameter Tuning (RandomizedSearchCV, Macro-F1)
        │
        ▼
Final Evaluation on Untouched Test Set
        │
        ▼
Serialize Full Pipeline → Model_Pipeline.pkl
```

---

## 📈 Exploratory Data Analysis

The EDA follows a standard, structured order:

1. **Missing values** — identified `reviews_per_month` and `last_review` as the only significant gaps (10,052 rows each).
2. **Target distribution** — confirmed class imbalance; `Shared room` is a small minority.
3. **Univariate (numeric)** — histograms revealed heavy right-skew in `price`, `minimum_nights`, `number_of_reviews`, and `reviews_per_month`.
4. **Univariate (categorical)** — `neighbourhood_group` has 5 values; listings concentrate in Manhattan and Brooklyn.
5. **Bivariate** — boxplots of `price` vs `room_type` show clear separation between classes, plus extreme outliers.
6. **Correlation heatmap** — inspected relationships among all numeric features including coordinates.
7. **Outlier inspection** — `price` max = \$10,000/night, `minimum_nights` max = 1,250 (clear data-entry errors).
8. **Geographic scatter** — latitude/longitude coloured by `room_type` reveals spatial clustering.

### Key Findings

- 📊 Imbalanced target → accuracy alone is not a trustworthy metric
- 💰 Extreme outliers in `price` and `minimum_nights` → need capping, not row deletion
- 🗺️ Location is highly informative → kept `latitude` / `longitude` as features
- 🔢 Several numeric features are strongly right-skewed

---

## 🧹 Data Cleaning & Preprocessing

### Cleaning Steps

1. **Dropped** identifier and free-text columns (`id`, `name`, `host_id`, `host_name`, `last_review`).
2. **Filled** missing `reviews_per_month` with `0` — semantically correct, since missing means "no reviews yet", not "unknown".
3. **Capped outliers** at the 99th percentile using `.clip()` instead of dropping rows (preserves data volume):
   - `price` → clipped at 99th percentile
   - `minimum_nights` → clipped at 99th percentile
4. **Split** features (`X`) and target (`y`).

### Train / Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42, stratify=y
)
```

`stratify=y` preserves the original class proportions in both splits — essential for imbalanced targets.

### Preprocessing Pipeline

A **single reusable `ColumnTransformer`** is shared by every model, so preprocessing is learned only from training folds. **No data leakage.**

```python
numeric_pipeline = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale',  StandardScaler())
])

categorical_pipeline = Pipeline([
    ('impute', SimpleImputer(strategy='most_frequent')),
    ('encode', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('numerical',   numeric_pipeline,     numerical_cols),
    ('categorical', categorical_pipeline, categorical_cols)
])
```

| Branch | Steps |
|--------|-------|
| **Numerical** | Median imputation → Standard scaling |
| **Categorical** | Most-frequent imputation → One-hot encoding (`handle_unknown='ignore'`) |

---

## 🤖 Modeling Strategy

### Handling Class Imbalance

`class_weight="balanced"` was applied to Logistic Regression, Decision Tree, and Random Forest so the minority `Shared room` class receives proportionally more attention.

> `GradientBoostingClassifier` does not support `class_weight`, so it was left at default for a fair out-of-the-box comparison.

**Note on SMOTE:** Synthetic oversampling was deliberately **not** used, because it carries a high risk of overfitting and of introducing data leakage if applied outside cross-validation folds. Class weighting is the safer, cleaner approach here.

### Model Comparison (3-Fold Stratified CV on training set)

| Model | Accuracy | Macro-F1 |
|-------|:--------:|:--------:|
| Logistic Regression | 0.659 | 0.522 |
| Decision Tree | 0.782 | 0.647 |
| **Random Forest** ⭐ | **0.851** | **0.715** |
| Gradient Boosting | 0.850 | 0.705 |

**Winner: Random Forest** — best on both metrics, with the largest margin on Macro-F1.

### Why Macro-F1?

On imbalanced data, a model can score high accuracy simply by ignoring the minority class. **Macro-F1** computes F1 per class and averages them **unweighted**, so every class — including `Shared room` — counts equally. This was used as the optimization objective throughout tuning.

### Hyperparameter Tuning

```python
param_distribution = {
    'classifier__n_estimators':      [100, 150, 200, 300],
    'classifier__max_depth':         [8, 12, 15, 20, None],
    'classifier__min_samples_split': [2, 5, 10],
}

search = RandomizedSearchCV(
    estimator=best_pipeline,
    param_distributions=param_distribution,
    n_iter=10,
    cv=3,
    scoring='f1_macro',
    random_state=42
)
```

`RandomizedSearchCV` was chosen over an exhaustive grid search — it explores the space efficiently at a fraction of the compute cost.

**Best parameters found:**

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 200 |
| `max_depth` | None |
| `min_samples_split` | 10 |

**Best CV Macro-F1:** `0.7300`

---

## 🏆 Results

### Final Performance — Held-Out Test Set (33%, never used during training or tuning)

| Metric | Score |
|--------|:-----:|
| **Accuracy** | **85.59%** |
| **Macro-F1** | **0.7410** |
| Best CV Macro-F1 (train) | 0.7300 |

The test Macro-F1 (**0.741**) is slightly **higher** than the cross-validation estimate (**0.730**) — a healthy sign that the model generalizes well and is not overfit to the training folds.

### Confusion Matrix

A labelled confusion matrix heatmap was generated on the test set using the pipeline's own `classes_` attribute, confirming strong performance on `Entire home/apt` and `Private room`, with reasonable recovery of the minority `Shared room` class.

### Improvement Over Baseline

| Stage | Macro-F1 | Gain |
|-------|:--------:|:----:|
| Logistic Regression (baseline) | 0.522 | — |
| Random Forest (default) | 0.715 | +0.193 |
| Random Forest (tuned, test) | 0.741 | **+0.219** |

---

## 🚀 Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/nyc-airbnb-room-type-classification.git
cd nyc-airbnb-room-type-classification
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**`requirements.txt`**

```
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
joblib>=1.3
kagglehub
jupyter
```

### 4. Download the dataset

The notebook downloads the data automatically via `kagglehub`:

```python
import kagglehub, os, pandas as pd

path = kagglehub.dataset_download("dgomonov/new-york-city-airbnb-open-data")
df = pd.read_csv(os.path.join(path, "AB_NYC_2019.csv"))
```

### 5. Run the notebook

```bash
jupyter notebook nyc_airbnb_room_type_classification.ipynb
```

Or open it directly in [Google Colab](https://colab.research.google.com/).

> ⚠️ Run all cells top-to-bottom. The full tuning step takes roughly 10 minutes on a standard CPU.

---

## 📦 Model Artifact & Inference

The **entire pipeline** — preprocessor + tuned Random Forest — is serialized as one compressed file:

```python
import joblib
joblib.dump(best_pipeline, "Model_Pipeline.pkl", compress=3)
```

This means **no manual preprocessing is required at inference time**. Pass a raw DataFrame in, get predictions out.

### Inference Example

```python
import joblib
import pandas as pd

# Load the full pipeline (preprocessing + model)
model = joblib.load("Model_Pipeline.pkl")

# A single new, unseen listing
new_listing = pd.DataFrame([{
    'neighbourhood_group': 'Manhattan',
    'neighbourhood': 'Midtown',
    'latitude': 40.75362,
    'longitude': -73.98377,
    'price': 225,
    'minimum_nights': 1,
    'number_of_reviews': 45,
    'reviews_per_month': 0.38,
    'calculated_host_listings_count': 2,
    'availability_365': 355
}])

prediction = model.predict(new_listing)
probabilities = model.predict_proba(new_listing)

print(f"Predicted room type: {prediction[0]}")
print(f"Class probabilities: {probabilities}")
```

**Required input columns** (must match training schema):

```
neighbourhood_group, neighbourhood, latitude, longitude, price,
minimum_nights, number_of_reviews, reviews_per_month,
calculated_host_listings_count, availability_365
```

> 💡 `OneHotEncoder(handle_unknown='ignore')` means unseen neighbourhoods won't crash the pipeline — they're simply encoded as all-zeros.

---

## 📁 Project Structure

```
nyc-airbnb-room-type-classification/
│
├── nyc_airbnb_room_type_classification.ipynb   # Full ML pipeline notebook
├── Model_Pipeline.pkl                          # Serialized pipeline (preprocessor + model)
├── requirements.txt                            # Python dependencies
├── README.md                                   # Project documentation
├── LICENSE                                     # MIT License
└── .gitignore
```

---

## 🎓 Key Learnings

1. **Pipelines prevent leakage.** Wrapping preprocessing and the model in one `Pipeline` guarantees that imputation, scaling, and encoding are fit only on training folds during every CV split.
2. **Accuracy lies on imbalanced data.** Macro-F1 was the right north star for this problem.
3. **Cap, don't delete.** Percentile clipping handled extreme outliers without throwing away ~1% of the dataset.
4. **Semantic imputation beats statistical imputation.** `reviews_per_month` missing means zero reviews — filling with `0` is more correct than median.
5. **Class weighting > SMOTE (here).** `class_weight="balanced"` is simpler and avoids the leakage/overfitting risks of synthetic oversampling.
6. **Randomized search is efficient.** 10 sampled configurations found a strong optimum at a fraction of grid-search cost.
7. **Serialize the whole pipeline, not just the model.** This eliminates train/serve skew at inference time.

---

## 🔮 Future Improvements

- [ ] **Feature importance analysis** — extract and visualize importances from the tuned Random Forest (aggregate one-hot features back to their parent column)
- [ ] **Advanced feature engineering** — `price_per_neighbourhood_avg`, `review_activity_ratio`, geospatial clustering (K-Means / DBSCAN on coordinates)
- [ ] **Gradient boosting libraries** — benchmark XGBoost, LightGBM, and CatBoost (CatBoost handles high-cardinality categoricals natively)
- [ ] **Text features** — reincorporate the dropped `name` column via TF-IDF or sentence embeddings
- [ ] **Error analysis** — deep-dive into misclassified `Shared room` listings; tune the decision threshold per class
- [ ] **Skew correction** — experiment with `PowerTransformer` / `log1p` on heavily skewed numeric features
- [ ] **Deployment** — wrap the pipeline in a FastAPI service, containerize with Docker
- [ ] **Experiment tracking & monitoring** — MLflow for runs, Evidently AI for prediction drift

---

## 🙏 Acknowledgements

- **Dataset:** [Dmitry Gomonov — NYC Airbnb Open Data (Kaggle)](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
- **Libraries:** scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, joblib, kagglehub
- **Inspiration:** Airbnb's open data initiative for urban analytics

---

## 👤 Author

**Your Name**

- GitHub: [@devops21131918](https://github.com/devops21131918)
- Email: malik21131918@gmail.com | devops21131918@gmail.com

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**If you found this project useful, please consider giving it a ⭐**

Made with ❤️ and ☕

</div>