# ✈️ Flight Price Prediction — ML Regression

> **End-to-end Machine Learning pipeline** predicting Indian domestic flight prices with 80%+ accuracy using ensemble regression models.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![R²](https://img.shields.io/badge/Model%20R²-0.80-brightgreen?style=flat)]()
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat)]()

---

## 📌 Project Overview

A supervised Machine Learning project that **predicts airline ticket prices** for domestic Indian routes. The model ingests features like airline, route, booking lead time, departure time, and travel class to forecast ticket prices — helping travelers find the best booking window and businesses optimize dynamic pricing.

---

## 🎯 Problem Statement

Flight prices are highly dynamic and volatile. Customers struggle to know:
- **When is the best time to book a flight?**
- **Which airline offers the best value for a specific route?**
- **How much does booking 3 days vs. 30 days ahead impact the price?**

---

## 💼 Business Objective

Build a regression model that:
- Predicts ticket prices with high accuracy (target R² ≥ 0.75)
- Identifies the most influential pricing factors
- Provides a reusable prediction pipeline for new inputs

---

## 🔧 Methodology

```
Raw Data (3,000 flight records)
      │
      ▼
Data Cleaning
(null removal, outlier check, type casting)
      │
      ▼
Feature Engineering
(travel_month, is_weekend, days_before_travel, log_price)
      │
      ▼
Label Encoding
(airline, source, destination, departure_time, stops, class)
      │
      ▼
Train/Test Split (80/20)
      │
      ▼
Model Training (4 algorithms)
Linear Regression | Ridge | Random Forest | Gradient Boosting
      │
      ▼
Cross-Validation (5-Fold CV)
      │
      ▼
Evaluation (MAE, RMSE, R²)
      │
      ▼
Best Model Serialized → .pkl
      │
      ▼
Prediction Pipeline (single-input inference)
```

---

## 📊 Model Results

| Model | MAE (₹) | RMSE (₹) | R² Score | CV R² |
|-------|---------|----------|----------|-------|
| Linear Regression | ₹1,351 | ₹1,895 | 0.6742 | 0.6666 |
| Ridge Regression | ₹1,349 | ₹1,894 | 0.6745 | 0.6666 |
| Random Forest | ₹1,131 | ₹1,535 | 0.7863 | 0.7922 |
| **Gradient Boosting** ✅ | **₹1,082** | **₹1,475** | **0.8027** | **0.7773** |

> 🏆 **Gradient Boosting** selected as final model — R² of 0.80, MAE of ₹1,082

---

## 🔑 Top Pricing Factors (Feature Importance)

1. **Days before travel** — strongest predictor; last-minute bookings cost 80% more
2. **Flight class** — Business class averages 2.5× economy pricing
3. **Number of stops** — Non-stop flights command a 20% premium
4. **Airline** — Vistara/Air India price higher than low-cost carriers
5. **Travel weekday** — Weekend travel is ~10% more expensive

---

## 📁 Project Structure

```
flight-price-prediction/
│
├── data/
│   ├── flight_prices.csv         # Dataset (3,000 records)
│   └── generate_data.py          # Dataset generation script
│
├── src/
│   └── model.py                  # Full ML pipeline
│
├── notebooks/
│   └── flight_price_eda.ipynb    # EDA + model notebook
│
├── models/
│   └── flight_price_model.pkl    # Serialized trained model
│
├── reports/
│   ├── 01_eda_overview.png
│   ├── 02_feature_importance.png
│   ├── 03_actual_vs_predicted.png
│   └── 04_model_comparison.png
│
├── main.py
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

```bash
git clone https://github.com/harshitarawal/flight-price-prediction.git
cd flight-price-prediction
pip install -r requirements.txt
python main.py
```

### Run Prediction on New Input

```python
from src.model import predict_price

price = predict_price({
    'airline': 'IndiGo',
    'source_city': 'Delhi',
    'destination_city': 'Mumbai',
    'departure_time': 'Morning',
    'stops': 'non-stop',
    'class': 'Economy',
    'days_before_travel': 14,
    'total_duration_mins': 120,
    'travel_month': 7,
    'travel_weekday': 2,
    'is_weekend': 0,
    'booking_month': 6
})
print(f"Predicted Price: ₹{price:,.0f}")
```

---

## 🛠️ Technologies Used

| Tool | Purpose |
|------|---------|
| **Python 3.10** | Core language |
| **Pandas / NumPy** | Data preprocessing & feature engineering |
| **Scikit-Learn** | Model training, CV, evaluation |
| **Matplotlib / Seaborn** | EDA visualizations |
| **Pickle** | Model serialization |
| **Jupyter Notebook** | Interactive development |

---

## 🔮 Future Improvements

- [ ] Hyperparameter tuning with GridSearchCV / Optuna
- [ ] XGBoost / LightGBM for better performance
- [ ] Streamlit web app for real-time price prediction
- [ ] SHAP values for model explainability
- [ ] Live data integration via flight APIs

---

## 👩‍💻 Author

**Harshita Rawal**  
📧 rawalharshita78@gmail.com | 💼 [LinkedIn](https://linkedin.com/in/harshita-rawal)  
🎓 B.Sc. Data Science | Analyst Trainee @ Cognizant
