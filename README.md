# 🟡 Gold Price Prediction (GLD) using Random Forest (Regression)

A reproducible ML project for **predicting GLD prices** from market features (e.g., SPX, USO, SLV, EUR/USD).  
The pipeline includes **EDA**, **feature prep**, **RandomForestRegressor** training, and solid **evaluation** (R², MAE, RMSE), plus visual comparisons of **Actual vs Predicted**.

---

## 🚀 Features

- 📊 **EDA:** shape/info/describe, missing-value audit, dtype fixes (`Date → datetime`), distributions, box plots (outliers), correlation heatmap, pairplot  
- 🧹 **Preprocessing:** drop/ignore `Date` in modeling (or set as index), clean/encode numeric features  
- 🌲 **Model:** `RandomForestRegressor (n_estimators=100)` with reproducible split  
- 📈 **Evaluation:** `R²`, `MAE`, `MSE`, `RMSE` (+ optional normalized RMSE)  
- 🖼️ **Visualization:** GLD histogram + KDE, GLD box plot, correlation heatmap, pairplot, **Actual vs Predicted** line plot, (optional) residual plot  
- 🧪 **Inference:** quick prediction on hold-out set (and helper for new rows)

---

## 🧠 ML Workflow

1. **Import libraries**: pandas, numpy, matplotlib, seaborn, scikit-learn  
2. **Load dataset**: `gld_price_data.csv` → `gold_data`  
3. **Quick audit**: `shape`, `info`, `describe`, missing values  
4. **Time handling**: convert `Date` → `datetime64`; 
5. **EDA**: distributions (displot), box plot (outliers), heatmap (corr), pairplot  
6. **Split**: `X = gold_data.drop(['Date','GLD'], axis=1)`, `Y = gold_data['GLD']` → `train_test_split(test_size=0.2, random_state=42)`  
7. **Train**: `RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, Y_train)`  
8. **Evaluate**: `r2_score`, `mean_absolute_error`, `mean_squared_error` (+ `squared=False` for RMSE)  
9. **Visual check**: plot **Actual vs Predicted**; (optional) residuals = `Y_test - predict`  
---

## 🛠️ Tech Stack

| Layer       | Technology                  |
|------------|-----------------------------|
| Language    | Python 3.10+               |
| Framework   | scikit-learn               |
| EDA/Plots   | pandas, numpy, matplotlib, seaborn |
| Model       | RandomForestRegressor       |
| Dataset     | GLD price CSV (time series) |

---

## 📁 Project Structure

```text
├── Data/
│   └── gld_price_data.csv               ← Main dataset
├── Gold Price Prediction.ipynb
└── README.md
