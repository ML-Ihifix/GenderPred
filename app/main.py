import numpy as np
import torch
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.model import load_artifacts

app = FastAPI(title="Gender Predictor API")
templates = Jinja2Templates(directory="app/templates")

model, scaler, label_encoder = load_artifacts()

FEATURE_ORDER = [
    "long_hair", "forehead_width_cm", "forehead_height_cm",
    "nose_wide", "nose_long", "lips_thin", "distance_nose_to_lip_long"
]


class PredictRequest(BaseModel):
    long_hair: int
    forehead_width_cm: float
    forehead_height_cm: float
    nose_wide: int
    nose_long: int
    lips_thin: int
    distance_nose_to_lip_long: int


def predict(features: dict):
    x = np.array([[features[f] for f in FEATURE_ORDER]])
    x_scaled = scaler.transform(x)
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)

    with torch.no_grad():
        logit = model(x_tensor)
        prob = torch.sigmoid(logit).item()

    pred_class = label_encoder.inverse_transform([int(prob >= 0.5)])[0]
    return pred_class, prob


# --- JSON API endpoint ---
@app.post("/predict")
def predict_api(payload: PredictRequest):
    pred_class, prob = predict(payload.dict())
    return {"prediction": pred_class, "probability": round(prob, 4)}


# --- Simple web interface ---
@app.get("/", response_class=HTMLResponse)
def form_get(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "result": None})


@app.post("/", response_class=HTMLResponse)
def form_post(
    request: Request,
    long_hair: int = Form(...),
    forehead_width_cm: float = Form(...),
    forehead_height_cm: float = Form(...),
    nose_wide: int = Form(...),
    nose_long: int = Form(...),
    lips_thin: int = Form(...),
    distance_nose_to_lip_long: int = Form(...),
):
    features = {
        "long_hair": long_hair,
        "forehead_width_cm": forehead_width_cm,
        "forehead_height_cm": forehead_height_cm,
        "nose_wide": nose_wide,
        "nose_long": nose_long,
        "lips_thin": lips_thin,
        "distance_nose_to_lip_long": distance_nose_to_lip_long,
    }
    pred_class, prob = predict(features)
    result = {"prediction": pred_class, "probability": f"{prob:.4f}"}
    return templates.TemplateResponse("index.html", {"request": request, "result": result})


@app.get("/health")
def health():
    return {"status": "ok"}
