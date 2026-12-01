# Mobile Money Fraud Detection API Documentation

FastAPI service powered by a pre-trained `LinearSVC` model (`fraud_model.joblib`) built on the Kaggle PaySim1 dataset. All endpoints support **both `GET` and `POST`** methods, and the trained model + scaler + label encoder are loaded into memory once on startup for low-latency inference.

---

## Deployment on Render.com

1. Push the repository files (`main.py`, `train_model.py`, `fraud_model.joblib`, `requirements.txt`) to GitHub/GitLab.
2. Create a new **Web Service** on [Render.com](https://render.com) with:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`

Local run:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Interactive Swagger UI is available at `/docs` once running.

---

## Endpoints Overview

| Endpoint | Methods | Purpose |
| --- | --- | --- |
| `/` | `GET`, `POST` | Service overview and endpoint directory |
| `/health` | `GET`, `POST` | Health check and in-memory model status |
| `/model-info` | `GET`, `POST` | Model type, feature list, and test metrics |
| `/predict` | `GET`, `POST` | Predict whether a transaction is `FRAUD` or `LEGITIMATE` |

---

## 1. Root & Health & Model Info

### `GET` / `POST` `/`
```bash
curl -X GET "http://127.0.0.1:8000/"
curl -X POST "http://127.0.0.1:8000/"
```

### `GET` / `POST` `/health`
```bash
curl -X GET "http://127.0.0.1:8000/health"
curl -X POST "http://127.0.0.1:8000/health"
```

### `GET` / `POST` `/model-info`
```bash
curl -X GET "http://127.0.0.1:8000/model-info"
curl -X POST "http://127.0.0.1:8000/model-info"
```

---

## 2. Fraud Prediction (`/predict`)

### Request Fields

| Field | Type | Required | Constraints | Description |
| --- | --- | --- | --- | --- |
| `step` | integer | No (default `1`) | `>= 1` | Simulation hour step |
| `type` | string | Yes | `TRANSFER`, `CASH_OUT`, `PAYMENT`, `CASH_IN`, `DEBIT` | Transaction type (case-insensitive) |
| `amount` | float | Yes | `>= 0` | Transaction amount |
| `oldbalanceOrg` | float | Yes | `>= 0` | Origin account balance before transaction |
| `newbalanceOrig` | float | Yes | `>= 0` | Origin account balance after transaction |
| `oldbalanceDest` | float | Yes | `>= 0` | Destination account balance before transaction |
| `newbalanceDest` | float | Yes | `>= 0` | Destination account balance after transaction |

> **Note:** In PaySim1, fraud only occurs in `TRANSFER` and `CASH_OUT` transactions. Other valid types (`PAYMENT`, `CASH_IN`, `DEBIT`) automatically return `LEGITIMATE` (`predicted_class: 0`).

---

### Example A: Fraud Transaction (`GET` & `POST`)

#### cURL (`GET` with Query Parameters)
```bash
curl -G "http://127.0.0.1:8000/predict" \
  --data-urlencode "step=409" \
  --data-urlencode "type=TRANSFER" \
  --data-urlencode "amount=175972.28" \
  --data-urlencode "oldbalanceOrg=175972.28" \
  --data-urlencode "newbalanceOrig=0.0" \
  --data-urlencode "oldbalanceDest=0.0" \
  --data-urlencode "newbalanceDest=0.0"
```

#### cURL (`POST` with JSON Body)
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "step": 409,
    "type": "TRANSFER",
    "amount": 175972.28,
    "oldbalanceOrg": 175972.28,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0
  }'
```

#### Sample Fraud Response
```json
{
  "step": 409,
  "type": "TRANSFER",
  "amount": 175972.28,
  "predicted_class": 1,
  "is_fraud": true,
  "verdict": "FRAUD",
  "decision_score": 2.785928,
  "fraud_probability": 0.941911,
  "fraud_probability_percent": 94.19,
  "engineered_features": {
    "is_account_drained": 1,
    "is_dest_zero_anomaly": 1,
    "amount_to_balance_ratio": 0.999994
  },
  "note": null
}
```

---

### Example B: Legitimate Transaction (`GET` & `POST`)

#### cURL (`GET` with Query Parameters)
```bash
curl -G "http://127.0.0.1:8000/predict" \
  --data-urlencode "step=393" \
  --data-urlencode "type=CASH_OUT" \
  --data-urlencode "amount=226595.71" \
  --data-urlencode "oldbalanceOrg=0.0" \
  --data-urlencode "newbalanceOrig=0.0" \
  --data-urlencode "oldbalanceDest=471074.03" \
  --data-urlencode "newbalanceDest=697669.74"
```

#### cURL (`POST` with JSON Body)
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "step": 393,
    "type": "CASH_OUT",
    "amount": 226595.71,
    "oldbalanceOrg": 0.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 471074.03,
    "newbalanceDest": 697669.74
  }'
```

---

### Python (`requests`) Quick Snippet

See [api_examples.py](api_examples.py) for a complete runnable script covering all `GET` and `POST` calls:

```bash
python api_examples.py
```

For a deployed Render.com URL:
```bash
API_BASE_URL="https://your-service.onrender.com" python api_examples.py
```
