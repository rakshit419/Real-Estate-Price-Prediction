import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ─── 1. Generate realistic synthetic dataset ──────────────────────────────────
n = 2000
locations = ['Bandra', 'Andheri', 'Juhu', 'Powai', 'Borivali',
             'Thane', 'Navi Mumbai', 'Malad', 'Goregaon', 'Kandivali']
location_multiplier = {
    'Bandra': 2.5, 'Juhu': 2.3, 'Andheri': 1.8, 'Powai': 1.7,
    'Goregaon': 1.4, 'Malad': 1.3, 'Borivali': 1.2, 'Kandivali': 1.1,
    'Thane': 1.0, 'Navi Mumbai': 0.9
}

location_col     = np.random.choice(locations, n)
area_sqft        = np.random.randint(400, 3000, n)
bedrooms         = np.random.choice([1, 2, 3, 4, 5], n, p=[0.20, 0.35, 0.28, 0.12, 0.05])
bathrooms        = np.clip(bedrooms + np.random.choice([-1, 0, 1], n, p=[0.1, 0.7, 0.2]), 1, 6)
floors           = np.random.randint(1, 40, n)
age_years        = np.random.randint(0, 30, n)
parking          = np.random.choice([0, 1, 2], n, p=[0.2, 0.6, 0.2])
furnished        = np.random.choice(['Unfurnished', 'Semi-Furnished', 'Furnished'], n,
                                    p=[0.3, 0.4, 0.3])
furnished_mult   = {'Unfurnished': 1.0, 'Semi-Furnished': 1.08, 'Furnished': 1.18}
amenities_score  = np.random.randint(0, 10, n)          # gym, pool, security …

base_price = (
    area_sqft * 4500
    + bedrooms * 300_000
    + bathrooms * 150_000
    + floors * 10_000
    - age_years * 25_000
    + parking * 200_000
    + amenities_score * 50_000
)
noise = np.random.normal(0, 0.08, n)

price = (
    base_price
    * np.array([location_multiplier[l] for l in location_col])
    * np.array([furnished_mult[f] for f in furnished])
    * (1 + noise)
).astype(int)

df = pd.DataFrame({
    'location':        location_col,
    'area_sqft':       area_sqft,
    'bedrooms':        bedrooms,
    'bathrooms':       bathrooms,
    'floor':           floors,
    'age_years':       age_years,
    'parking':         parking,
    'furnished':       furnished,
    'amenities_score': amenities_score,
    'price':           price,
})
df.to_csv('data/real_estate_data.csv', index=False)
print(f"Dataset saved  →  {df.shape[0]} rows, {df.shape[1]} cols")

# ─── 2. Pre-processing ────────────────────────────────────────────────────────
le_loc  = LabelEncoder()
le_fur  = LabelEncoder()
df['location_enc']  = le_loc.fit_transform(df['location'])
df['furnished_enc'] = le_fur.fit_transform(df['furnished'])

features = ['area_sqft','bedrooms','bathrooms','floor','age_years',
            'parking','amenities_score','location_enc','furnished_enc']
X = df[features]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─── 3. Train models ──────────────────────────────────────────────────────────
def evaluate(name, model, Xtr, Xte, ytr, yte):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    mae  = mean_absolute_error(yte, pred)
    rmse = np.sqrt(mean_squared_error(yte, pred))
    r2   = r2_score(yte, pred)
    print(f"{name:<25}  MAE={mae:>12,.0f}  RMSE={rmse:>12,.0f}  R²={r2:.4f}")
    return r2, pred

print("\n── Model Results ─────────────────────────────────────────────────────")
lr   = LinearRegression()
dt   = DecisionTreeRegressor(max_depth=8, random_state=42)
rf   = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

r2_lr, _ = evaluate("Linear Regression",   lr, X_train_sc, X_test_sc, y_train, y_test)
r2_dt, _ = evaluate("Decision Tree",       dt, X_train,    X_test,    y_train, y_test)
r2_rf, _ = evaluate("Random Forest",       rf, X_train,    X_test,    y_train, y_test)

# ─── 4. GridSearchCV on Random Forest ────────────────────────────────────────
print("\n── GridSearchCV (Random Forest) ──────────────────────────────────────")
param_grid = {
    'n_estimators': [100, 200],
    'max_depth':    [None, 10, 20],
    'min_samples_split': [2, 5],
}
grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=0
)
grid_search.fit(X_train, y_train)
best_rf = grid_search.best_estimator_
print(f"Best params : {grid_search.best_params_}")
r2_best, preds_best = evaluate("RF (GridSearchCV)", best_rf, X_train, X_test, y_train, y_test)

# ─── 5. Save artefacts ────────────────────────────────────────────────────────
os.makedirs('models', exist_ok=True)
joblib.dump(best_rf, 'models/best_model.pkl')
joblib.dump(scaler,  'models/scaler.pkl')
joblib.dump(le_loc,  'models/le_location.pkl')
joblib.dump(le_fur,  'models/le_furnished.pkl')

meta = {
    'features':   features,
    'locations':  list(le_loc.classes_),
    'furnished':  list(le_fur.classes_),
    'model_r2':   round(r2_best, 4),
    'model_name': 'Random Forest (GridSearchCV)',
    'results': {
        'Linear Regression': round(r2_lr, 4),
        'Decision Tree':     round(r2_dt, 4),
        'Random Forest':     round(r2_rf, 4),
        'RF GridSearchCV':   round(r2_best, 4),
    }
}
with open('models/meta.json', 'w') as f:
    json.dump(meta, f, indent=2)

print("\nAll models & artefacts saved to /models/")
print(f"\nFinal best model R² = {r2_best:.4f}")
