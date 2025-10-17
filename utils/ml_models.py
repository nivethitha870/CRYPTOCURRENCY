import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
from .data_collection import fetch_historical_df
import os

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

def train_models_for_coin(coin_id, coin_name, days=90):
    hist = fetch_historical_df(coin_id, days=days)
    if hist is None or len(hist) < 30:
        return None

    hist = hist.sort_values('date').reset_index(drop=True)
    hist['day'] = (hist['date'] - hist['date'].min()).dt.days
    hist['ma7'] = hist['price'].rolling(7, min_periods=1).mean()
    hist['ma14'] = hist['price'].rolling(14, min_periods=1).mean()
    hist['std7'] = hist['price'].rolling(7, min_periods=1).std().fillna(0)
    hist['pct_change'] = hist['price'].pct_change().fillna(0)
    hist['volatility'] = hist['pct_change'].rolling(7, min_periods=1).std().fillna(0)

    features = ['day', 'ma7', 'ma14', 'std7', 'volatility']
    X = hist[features].fillna(0)
    y = hist['price']

    if len(X) < 10:
        return None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        'Linear': LinearRegression(),
        'RF': RandomForestRegressor(n_estimators=100, random_state=42),
        'GB': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }

    results = {}
    for k, m in models.items():
        m.fit(X_train, y_train)
        pred = m.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        r2 = r2_score(y_test, pred)
        results[k] = {'model': m, 'mse': mse, 'r2': r2}

    best_model_key = max(results.keys(), key=lambda k: results[k]['r2'])
    best_model = results[best_model_key]['model']

    # Create future features for 30 days prediction
    last_day = hist['day'].max()
    future_days = np.arange(last_day + 1, last_day + 31)
    last_ma7 = hist['ma7'].iloc[-1]
    last_ma14 = hist['ma14'].iloc[-1]
    last_std7 = hist['std7'].iloc[-1]
    last_vol = hist['volatility'].iloc[-1]
    future_X = pd.DataFrame({
        'day': future_days,
        'ma7': [last_ma7]*30,
        'ma14': [last_ma14]*30,
        'std7': [last_std7]*30,
        'volatility': [last_vol]*30
    })
    preds = best_model.predict(future_X)
    predicted_change_pct = ((preds[-1] - hist['price'].iloc[-1]) / hist['price'].iloc[-1]) * 100

    out = {
        'coin_id': coin_id,
        'coin_name': coin_name,
        'best_model': best_model_key,
        'r2_best': results[best_model_key]['r2'],
        'predictions_30d': preds,
        'predicted_change_pct': float(predicted_change_pct),
        'models_meta': {k: {'r2': results[k]['r2'], 'mse': results[k]['mse']} for k in results}
    }
    # Optionally persist best model
    joblib.dump(best_model, os.path.join(MODELS_DIR, f"{coin_id}_{best_model_key}.pkl"))
    return out

def save_models_if_needed():
    # placeholder if you want to bundle or compress models after training
    return
