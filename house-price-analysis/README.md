# 🏠 House Price Data Analysis — EDA & Data Cleaning

A **beginner-friendly** Exploratory Data Analysis (EDA) project on a house price dataset.
We clean the data, explore every column with simple charts, and find out which features (if any) are related to house price.

---

## 🎯 Project Goal

- Understand the house price data deeply
- Check data quality (missing values, duplicates, outliers)
- Create useful charts and insights
- Convert text columns into numbers (encoding)
- Save a clean dataset and write the final conclusions

---

## 📁 Project Structure

```
house-price-analysis/
│
├── data/
│   ├── house_price_data.csv        # Original dataset (raw)
│   └── house_price_cleaned.csv     # Cleaned dataset (created by the notebook)
│
├── 01_house_price_data_analysis.ipynb   # Main notebook
├── requirements.txt                # Libraries needed
└── README.md                       # This file
```

---

## 📊 Dataset Overview

- **Rows:** 2,000 houses
- **Columns:** 10 (before cleaning)
- **Target column:** `Price`

| Column | Description |
|---|---|
| `Id` | Unique house number (removed during cleaning) |
| `Area` | House size in square feet |
| `Bedrooms` | Number of bedrooms (1–5) |
| `Bathrooms` | Number of bathrooms (1–4) |
| `Floors` | Number of floors (1–3) |
| `YearBuilt` | Year the house was built (1900–2023) |
| `Location` | Downtown, Urban, Suburban, Rural |
| `Condition` | Poor, Fair, Good, Excellent |
| `Garage` | Yes / No |
| `Price` | House price |

---

## 🧭 What the Notebook Covers

| Step | Topic |
|---|---|
| 1 | Import libraries |
| 2 | Load the dataset |
| 3 | Understand the data (shape, types, summary statistics) |
| 4 | Data quality checks (missing values, duplicates) |
| 5 | Basic cleaning and feature creation (`HouseAge`) |
| 6 | Univariate analysis (one column at a time) |
| 7 | Bivariate analysis (features vs Price) |
| 8 | Correlation analysis and heatmap |
| 9 | Outlier detection using the IQR method |
| 10 | Encoding (Garage, Condition, Location) |
| 11 | Final checks |
| 12 | Save the cleaned dataset |
| 13 | Summary, limitations and conclusion |

**Style of the notebook:** one cell = one task, and one cell = one chart. No complex code.

---

## 🔍 Key Insights

1. Prices are spread evenly between about **50K and 1M**, with no extreme outliers.
2. There are **no missing values, no duplicates and no outliers**.
3. Bedrooms, Bathrooms, Floors, Location, Condition and Garage are all well balanced.
4. `Area`, `HouseAge`, `Bedrooms` and `Bathrooms` have almost **zero correlation** with Price.
5. `Floors` has the strongest relationship with Price, but it is still weak (about 0.06).
6. Condition, Garage and Location do not change the price much.
7. Features are not correlated with each other, so there is no multicollinearity problem.

---

## ⚠️ Limitations

- The dataset looks **synthetic (randomly generated)**: bigger or better-condition houses do not cost more.
- It has very little predictive power, so it is **not a good choice for a Machine Learning price model**.
- It is still an excellent dataset for **practicing EDA and preprocessing**.

---

## 🛠️ Preprocessing Done

| Task | What we did |
|---|---|
| Removed useless column | Dropped `Id` |
| New feature | `HouseAge = 2024 - YearBuilt`, then dropped `YearBuilt` |
| `Garage` | No → 0, Yes → 1 |
| `Condition` | Poor → 0, Fair → 1, Good → 2, Excellent → 3 |
| `Location` | One-Hot Encoding (`drop_first=True`) |

**Final cleaned data:** 2,000 rows × 11 columns, all numeric.

---

## ▶️ How to Run

1. **Install the libraries**
   ```bash
   pip install -r requirements.txt
   ```
2. **Start Jupyter Notebook**
   ```bash
   jupyter notebook
   ```
3. Open `01_house_price_data_analysis.ipynb`
4. Click **Run → Run All Cells** (or run cell by cell with `Shift + Enter`)

> Keep the `data/` folder next to the notebook, because the notebook reads `data/house_price_data.csv`.

---

## 🧰 Tools Used

Python • Pandas • NumPy • Matplotlib • Seaborn • Jupyter Notebook
