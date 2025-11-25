import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib

def train_model(input_path, model_out_path):
    df = pd.read_csv(input_path)

    # Feature columns from satellite
    feature_cols = [
        'NDVI', 'NDWI', 'EVI', 'SBI',
        'B2', 'B3', 'B4', 'B5','B6','B7','B8','B8A','B9','B10','B11','B12'
    ]

    target_cols = ['N (kg/ha)_x', 'P (kg/ha)_x', 'K (kg/ha)_x']

    df = df.dropna(subset=feature_cols + target_cols)

    X = df[feature_cols]
    y = df[target_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        random_state=42
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print("R² Score:", r2_score(y_test, preds))

    joblib.dump(model, model_out_path)
    print("Model saved at:", model_out_path)
