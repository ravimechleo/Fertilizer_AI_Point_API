from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import uvicorn

from src.fertilizer_engine import recommend_from_model

app = FastAPI(
    title="Fertilizer AI API",
    description="AI-based Fertilizer Recommendation System (PoC)",
    version="1.0"
)

MODEL_PATH = "models/nutrient_model.pkl"
DATASET_PATH = "data/final_ml_dataset.csv"

df_global = pd.read_csv(DATASET_PATH)
model_global = joblib.load(MODEL_PATH)

class RecommendRequest(BaseModel):
    index: int
    crop: str

@app.get("/health")
def health():
    return {"status": "OK", "message": "Fertilizer AI API running"}

@app.post("/predict")
def predict(request: RecommendRequest):
    try:
        row = df_global.iloc[request.index]
    except:
        return {"error": "Index out of range"}

    feature_cols = [
        'NDVI','NDWI','EVI','SBI',
        'B2','B3','B4','B5','B6','B7','B8','B8A',
        'B9','B10','B11','B12'
    ]

    pred = model_global.predict(row[feature_cols].values.reshape(1, -1))[0]

    return {
        "N_pred": float(pred[0]),
        "P_pred": float(pred[1]),
        "K_pred": float(pred[2])
    }

@app.post("/recommend")
def recommend(request: RecommendRequest):
    try:
        result = recommend_from_model(
            MODEL_PATH,
            DATASET_PATH,
            request.index,
            request.crop
        )
    except Exception as e:
        return {"error": str(e)}

    return result


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
