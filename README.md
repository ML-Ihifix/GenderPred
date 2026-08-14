# Gender Predictor

A PyTorch neural network classifier served with FastAPI, wrapped in Docker.

## Features used
- long_hair (0/1)
- forehead_width_cm
- forehead_height_cm
- nose_wide (0/1)
- nose_long (0/1)
- lips_thin (0/1)
- distance_nose_to_lip_long (0/1)

## Run locally
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Visit http://localhost:8000

## Run with Docker
```bash
docker build -t gender-predictor .
docker run -p 8000:8000 gender-predictor
```
Visit http://localhost:8000

## API
POST /predict
```json
{
  "long_hair": 1,
  "forehead_width_cm": 13.5,
  "forehead_height_cm": 6.0,
  "nose_wide": 1,
  "nose_long": 1,
  "lips_thin": 0,
  "distance_nose_to_lip_long": 1
}
```
