"""
Flight Price Prediction — ML Regression Pipeline
Author: Harshita Rawal
Model: Random Forest Regressor (primary) + Linear Regression (baseline)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import warnings, os, pickle

warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': '#0f1117', 'axes.facecolor': '#1a1d27',
    'axes.labelcolor': '#e0e0e0', 'xtick.color': '#b0b0b0',
    'ytick.color': '#b0b0b0', 'text.color': '#e0e0e0',
    'grid.color': '#2a2d3a', 'grid.alpha': 0.4,
    'axes.titlecolor': '#ffffff', 'axes.titlesize': 13,
    'axes.titleweight': 'bold',
})
PALETTE  = ['#7c3aed','#06b6d4','#10b981','#f59e0b','#ef4444','#8b5cf6']
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VISUALS   = os.path.join(BASE_DIR, 'reports')
MODELS    = os.path.join(BASE_DIR, 'models')
os.makedirs(VISUALS, exist_ok=True)
os.makedirs(MODELS,  exist_ok=True)


# ─── LOAD & CLEAN ─────────────────────────────────────────────
def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=['booking_date', 'travel_date'])
    df.dropna(inplace=True)
    df = df[df['price'] > 0]
    df['travel_month']   = df['travel_date'].dt.month
    df['travel_weekday'] = df['travel_date'].dt.weekday
    df['is_weekend']     = df['travel_weekday'].isin([4, 5, 6]).astype(int)
    df['booking_month']  = df['booking_date'].dt.month
    df['log_price']      = np.log1p(df['price'])
    print(f"✅  Loaded {len(df):,} records | Price: ₹{df.price.min():,.0f} – ₹{df.price.max():,.0f}")
    return df


# ─── EDA VISUALIZATIONS ───────────────────────────────────────
def eda(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    # Price distribution
    axes[0].hist(df['price'], bins=50, color='#7c3aed', edgecolor='none', alpha=0.8)
    axes[0].set_title('Flight Price Distribution')
    axes[0].set_xlabel('Price (₹)')
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'₹{x/1000:.0f}K'))

    # Price by Airline
    airline_avg = df.groupby('airline')['price'].median().sort_values(ascending=False)
    axes[1].barh(airline_avg.index, airline_avg.values, color=PALETTE[:len(airline_avg)], edgecolor='none')
    axes[1].set_title('Median Price by Airline')
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'₹{x/1000:.0f}K'))

    # Price by Stops
    df.boxplot(column='price', by='stops', ax=axes[2],
               boxprops=dict(color='#7c3aed'), medianprops=dict(color='#10b981'),
               whiskerprops=dict(color='#b0b0b0'), capprops=dict(color='#b0b0b0'),
               flierprops=dict(markerfacecolor='#f59e0b', markersize=3))
    axes[2].set_title('Price Distribution by Stops')
    axes[2].set_xlabel('Stops')
    plt.sca(axes[2])
    plt.title('Price by Stops')

    # Days before travel vs price
    axes[3].scatter(df['days_before_travel'], df['price'], alpha=0.2, s=8, color='#06b6d4')
    axes[3].set_title('Days Before Travel vs Price')
    axes[3].set_xlabel('Days Before Travel')
    axes[3].set_ylabel('Price (₹)')
    axes[3].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'₹{x/1000:.0f}K'))

    # Price by Class
    axes[4].bar(df.groupby('class')['price'].median().index,
                df.groupby('class')['price'].median().values,
                color=['#7c3aed','#f59e0b'], edgecolor='none')
    axes[4].set_title('Median Price: Economy vs Business')
    axes[4].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'₹{x/1000:.0f}K'))

    # Price by Departure Time
    dep_avg = df.groupby('departure_time')['price'].median().sort_values(ascending=False)
    axes[5].bar(range(len(dep_avg)), dep_avg.values, color=PALETTE, edgecolor='none')
    axes[5].set_xticks(range(len(dep_avg)))
    axes[5].set_xticklabels(dep_avg.index, rotation=25, ha='right', fontsize=8)
    axes[5].set_title('Price by Departure Time')
    axes[5].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'₹{x/1000:.0f}K'))

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.suptitle('Flight Price EDA — Harshita Rawal', fontsize=14, fontweight='bold', color='white', y=1.01)
    plt.tight_layout()
    plt.savefig(f'{VISUALS}/01_eda_overview.png', dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print("  ✔ 01_eda_overview.png")


# ─── FEATURE ENGINEERING ──────────────────────────────────────
def feature_engineering(df: pd.DataFrame):
    feature_cols = [
        'airline', 'source_city', 'destination_city', 'departure_time',
        'stops', 'class', 'days_before_travel', 'total_duration_mins',
        'travel_month', 'travel_weekday', 'is_weekend', 'booking_month'
    ]
    df_model = df[feature_cols + ['price']].copy()

    cat_cols = ['airline','source_city','destination_city','departure_time','stops','class']
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col])
        le_dict[col] = le

    X = df_model.drop('price', axis=1)
    y = df_model['price']
    return X, y, le_dict


# ─── MODEL TRAINING ───────────────────────────────────────────
def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        'Linear Regression':     LinearRegression(),
        'Ridge Regression':      Ridge(alpha=10),
        'Random Forest':         RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
        'Gradient Boosting':     GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42),
    }

    results = {}
    print("\n📐 MODEL EVALUATION")
    print("─" * 65)
    print(f"{'Model':<25} {'MAE':>10} {'RMSE':>10} {'R²':>8} {'CV R²':>8}")
    print("─" * 65)

    best_model, best_r2 = None, -np.inf
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae  = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2   = r2_score(y_test, preds)
        cv   = cross_val_score(model, X_train, y_train, cv=5, scoring='r2').mean()
        results[name] = {'model': model, 'mae': mae, 'rmse': rmse, 'r2': r2, 'cv_r2': cv,
                         'preds': preds, 'y_test': y_test}
        print(f"  {name:<23} ₹{mae:>8,.0f} ₹{rmse:>8,.0f} {r2:>7.4f} {cv:>7.4f}")
        if r2 > best_r2:
            best_r2, best_model = r2, name

    print("─" * 65)
    print(f"  🏆 Best Model: {best_model} (R² = {best_r2:.4f})")
    return results, best_model, X_test, y_test


# ─── FEATURE IMPORTANCE ───────────────────────────────────────
def plot_feature_importance(model, feature_names):
    if not hasattr(model, 'feature_importances_'):
        return
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(imp.index, imp.values, color='#7c3aed', edgecolor='none', height=0.6)
    ax.set_title('Feature Importance — Random Forest')
    ax.set_xlabel('Importance Score')
    ax.grid(axis='x', alpha=0.4)
    plt.tight_layout()
    plt.savefig(f'{VISUALS}/02_feature_importance.png', dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print("  ✔ 02_feature_importance.png")


# ─── ACTUAL vs PREDICTED ──────────────────────────────────────
def plot_actual_vs_predicted(results: dict, best_model: str):
    res = results[best_model]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scatter
    axes[0].scatter(res['y_test'], res['preds'], alpha=0.3, s=15, color='#06b6d4')
    lim = [min(res['y_test'].min(), res['preds'].min()),
           max(res['y_test'].max(), res['preds'].max())]
    axes[0].plot(lim, lim, 'r--', linewidth=1.5, label='Perfect prediction')
    axes[0].set_xlabel('Actual Price (₹)')
    axes[0].set_ylabel('Predicted Price (₹)')
    axes[0].set_title(f'Actual vs Predicted — {best_model}')
    axes[0].legend()

    # Residuals
    residuals = res['y_test'] - res['preds']
    axes[1].hist(residuals, bins=50, color='#10b981', edgecolor='none', alpha=0.8)
    axes[1].axvline(0, color='red', linestyle='--', linewidth=1.5)
    axes[1].set_title('Residual Distribution')
    axes[1].set_xlabel('Residual (₹)')

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.suptitle(f'Model Performance — {best_model}', fontsize=13, fontweight='bold', color='white')
    plt.tight_layout()
    plt.savefig(f'{VISUALS}/03_actual_vs_predicted.png', dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print("  ✔ 03_actual_vs_predicted.png")


# ─── MODEL COMPARISON BAR ─────────────────────────────────────
def plot_model_comparison(results):
    names = list(results.keys())
    r2s   = [results[n]['r2'] for n in names]
    maes  = [results[n]['mae'] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar(names, r2s, color=PALETTE[:len(names)], edgecolor='none')
    axes[0].set_title('R² Score Comparison')
    axes[0].set_ylabel('R²')
    axes[0].set_ylim(0, 1.05)
    for i, v in enumerate(r2s):
        axes[0].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

    axes[1].bar(names, maes, color=PALETTE[:len(names)], edgecolor='none')
    axes[1].set_title('Mean Absolute Error Comparison')
    axes[1].set_ylabel('MAE (₹)')
    for i, v in enumerate(maes):
        axes[1].text(i, v + 50, f'₹{v:,.0f}', ha='center', fontsize=9)

    for ax in axes:
        ax.tick_params(axis='x', rotation=15)
        ax.grid(axis='y', alpha=0.4)

    plt.tight_layout()
    plt.savefig(f'{VISUALS}/04_model_comparison.png', dpi=150, bbox_inches='tight', facecolor='#0f1117')
    plt.close()
    print("  ✔ 04_model_comparison.png")


# ─── SAVE MODEL ───────────────────────────────────────────────
def save_model(model, le_dict, feature_cols):
    artifact = {'model': model, 'label_encoders': le_dict, 'feature_cols': feature_cols}
    with open(f'{MODELS}/flight_price_model.pkl', 'wb') as f:
        pickle.dump(artifact, f)
    print(f"  ✔ Model saved → models/flight_price_model.pkl")


# ─── PREDICTION PIPELINE ──────────────────────────────────────
def predict_price(input_dict: dict) -> float:
    """
    Example usage:
        predict_price({
            'airline': 'IndiGo', 'source_city': 'Delhi',
            'destination_city': 'Mumbai', 'departure_time': 'Morning',
            'stops': '1 stop', 'class': 'Economy',
            'days_before_travel': 10, 'total_duration_mins': 120,
            'travel_month': 6, 'travel_weekday': 4,
            'is_weekend': 1, 'booking_month': 5
        })
    """
    with open(f'{MODELS}/flight_price_model.pkl', 'rb') as f:
        artifact = pickle.load(f)
    model = artifact['model']
    le_dict = artifact['label_encoders']
    feat_cols = artifact['feature_cols']
    row = {}
    for col in feat_cols:
        val = input_dict[col]
        if col in le_dict:
            val = le_dict[col].transform([val])[0]
        row[col] = val
    X_input = pd.DataFrame([row])
    return float(model.predict(X_input)[0])


# ─── MAIN ─────────────────────────────────────────────────────
def main():
    DATA = os.path.join(BASE_DIR, 'data', 'flight_prices.csv')
    print("=" * 60)
    print("  FLIGHT PRICE PREDICTION — Harshita Rawal")
    print("=" * 60)

    df = load_and_clean(DATA)
    print("\n🔍 Running EDA...")
    eda(df)

    X, y, le_dict = feature_engineering(df)
    results, best_model_name, X_test, y_test = train_models(X, y)

    print("\n🎨 Generating plots...")
    best_rf = results.get('Random Forest', results[best_model_name])['model']
    plot_feature_importance(best_rf, X.columns.tolist())
    plot_actual_vs_predicted(results, best_model_name)
    plot_model_comparison(results)

    save_model(best_rf, le_dict, X.columns.tolist())
    print("\n✅  Complete. All outputs in /reports/ and /models/")

    # Quick prediction demo
    sample = {
        'airline': 'IndiGo', 'source_city': 'Delhi', 'destination_city': 'Mumbai',
        'departure_time': 'Morning', 'stops': 'non-stop', 'class': 'Economy',
        'days_before_travel': 14, 'total_duration_mins': 120,
        'travel_month': 7, 'travel_weekday': 2, 'is_weekend': 0, 'booking_month': 6
    }
    pred = predict_price(sample)
    print(f"\n💡 Sample Prediction → IndiGo DEL→BOM, non-stop, 14 days ahead: ₹{pred:,.0f}")


if __name__ == '__main__':
    main()
