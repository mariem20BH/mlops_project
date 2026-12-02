import joblib
from fastapi import FastAPI, HTTPException
from model_pipeline import load_model, predict_features

model = load_model("model.joblib")
prep = joblib.load("preprocessing.joblib")

app = FastAPI()


@app.post("/predict")
def predict(features: dict):
    try:
        return predict_features(model, prep, features)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
