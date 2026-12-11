<div align="center">

# ❤️ Heart Disease Prediction & Risk Intelligence System

**An end-to-end machine-learning workflow that predicts heart disease, stratifies patients into risk levels, and explains *why* — with preventive recommendations.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-success)

</div>

---

## 📌 Overview

Most heart-disease projects stop at "train a model, print accuracy". This project goes further and behaves like a small **clinical decision-support tool**:

| Capability | What it does |
|---|---|
| 🎯 **Disease prediction** | Compares 7 ML algorithms with cross-validation and tunes the best one |
| 🔍 **Hidden risk discovery** | Finds risk *combinations* (e.g. smoking + family history) that single-factor EDA misses |
| 🧠 **Explainability** | Permutation importance shows which factors really drive predictions |
| 🚦 **Risk Intelligence Engine** | Converts probability into **Low / Moderate / High / Critical**, lists the reasons and generates recommendations |
| 💾 **Reusable model** | Saves the full preprocessing + model pipeline as `heart_disease_model.joblib` |

## 📊 Results

Evaluated on a **hold-out test set** (200 patients) that was never used for training or model selection:

| Metric | Score |
|---|---|
| Accuracy | **97.5 %** |
| Precision | 97.0 % |
| Recall | 98.0 % |
| F1-score | 97.5 % |
| ROC-AUC | 0.993 |

**Model comparison** (5-fold stratified CV on the training set):

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| **Gradient Boosting** ✅ | **0.953** | **0.948** | **0.990** |
| HistGradient Boosting | 0.930 | 0.935 | 0.983 |
| Random Forest | 0.913 | 0.930 | 0.976 |
| SVM (RBF) | 0.860 | 0.888 | 0.945 |
| Logistic Regression | 0.838 | 0.841 | 0.921 |
| Decision Tree | 0.808 | 0.786 | 0.862 |
| KNN (k=7) | 0.781 | 0.706 | 0.842 |

> The first version of this project used only KNN (~77 % accuracy). Switching to a leak-free pipeline and boosting models lifted accuracy by roughly **20 percentage points**.

<p align="center">
  <img src="assets/01_risk_factors.png" width="85%" alt="Disease rate by risk factor"><br>
  <img src="assets/02_model_comparison.png" width="55%" alt="Model comparison">
</p>
<p align="center">
  <img src="assets/03_confusion_roc.png" width="70%" alt="Confusion matrix and ROC curve"><br>
  <img src="assets/04_feature_importance.png" width="50%" alt="Permutation feature importance">
</p>

## 🔑 Key Insights

- **Physical activity** is the strongest lifestyle signal: disease rate drops from ~75 % (low activity) to ~33 % (high activity).
- **Smoking** and **family history** each raise disease rate by about 28 percentage points, and the risk **compounds** when both are present.
- Top model drivers: **glucose, physical activity, age, smoking, family history**. Heart rate and gender add almost nothing.
- Even non-smokers without family history can be diseased — those patients are ~10 years older and have clearly higher glucose.

## 🧪 Methodology

```
Data audit → EDA → Hidden risk patterns → Feature engineering
          → Leak-free Pipeline → 7-model CV comparison → GridSearch tuning
          → Hold-out evaluation → Explainability → Risk Intelligence Engine
```

Engineering decisions that make the results trustworthy:

1. **No data leakage** – scaling and encoding live inside a scikit-learn `Pipeline`, fitted on training folds only.
2. **Correct encoding** – `physical_activity` is encoded `Low < Medium < High` (not alphabetically).
3. **Identifier removed** – `patient_id` is excluded so the model cannot learn row order.
4. **Honest model selection** – the best model is chosen with cross-validation, and the test set is used only once at the end.
5. **Validated risk engine** – risk levels are checked with out-of-fold predictions; the real disease rate rises at every level (0.4 % → 14 % → 82 % → 100 %).

## 🚦 Risk Intelligence Engine

| Predicted probability | Level |
|---|---|
| < 25 % | 🟢 Low |
| 25 – 50 % | 🟡 Moderate |
| 50 – 75 % | 🟠 High |
| ≥ 75 % | 🔴 Critical |

```python
report = assess_patient(patient_df)
# {'probability': 1.0,
#  'risk_level': 'Critical',
#  'reasons': ['Age 60+', 'Diabetic-range glucose', 'High cholesterol', 'Smoking', ...],
#  'recommendations': ['⚠️ Priority clinical evaluation', 'Diabetes screening (HbA1c) ...', ...]}
```

## 📂 Project Structure

```
Heart_Disease_Prediction_and_Risk_Intelligence_System/
├── Heart Disease Prediction and Risk Intelligence System.ipynb   # Main notebook
├── disease_prediction.csv                                        # Dataset (1,000 patients)
├── heart_disease_model.joblib                                    # Saved trained pipeline
├── requirements.txt
├── assets/                                                       # Charts used in this README
└── README.md
```

## 🗃️ Dataset

- **Source:** [Kaggle – Heart Disease](https://www.kaggle.com/datasets/oktayrdeki/heart-disease)
- **Size:** 1,000 patients × 14 columns · **Target:** `disease` (Yes / No) · balanced 50.1 % / 49.9 %
- **Features:** age, gender, glucose, cholesterol, systolic/diastolic BP, BMI, heart rate, smoking, alcohol, physical activity, family history

## 🚀 Getting Started

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd Heart_Disease_Prediction_and_Risk_Intelligence_System

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the notebook
jupyter notebook "Heart Disease Prediction and Risk Intelligence System.ipynb"
```

Load the saved model without retraining:

```python
import joblib, pandas as pd
model = joblib.load("heart_disease_model.joblib")
# input columns: age, gender, glucose_mg_dl, cholesterol_mg_dl, systolic_bp, diastolic_bp,
#                bmi, heart_rate, smoking, alcohol_consumption, physical_activity,
#                family_history, pulse_pressure (= systolic_bp - diastolic_bp)
model.predict_proba(patient_df)[:, 1]
```

## ⚠️ Limitations & Disclaimer

- The dataset is small (1,000 rows) and appears **synthetic/clean** (no missing values, some profiles with exactly 0 % or 100 % disease rate). Real-world clinical performance would be lower, and probabilities would need calibration.
- There is no external validation set.
- This project is for **education and portfolio purposes only**. It is **not medical advice** and must not replace a qualified clinician.

## 🛣️ Roadmap

- [ ] FastAPI service with Pydantic validation for the saved model
- [ ] SHAP-based per-patient explanations
- [ ] Probability calibration
- [ ] Interactive dashboard (Streamlit / web frontend)

## 👤 Author

**Malik Umair** — Computer Science, UMT Lahore · AI, Data Science & Software Engineering
GitHub: [Malik21131918-oss](https://github.com/Malik21131918-oss)
