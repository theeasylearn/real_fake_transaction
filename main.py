"""FastAPI service for Mobile Money Fraud Detection (PaySim1 LinearSVC)."""

from contextlib import asynccontextmanager
import math
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import joblib
import numpy as np
from pydantic import BaseModel, BeforeValidator, Field, ValidationError
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fraud_model.joblib"
UI_PATH = BASE_DIR / "index.html"
MODEL_TYPES = ("CASH_OUT", "TRANSFER")
ALL_VALID_TYPES = ("TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT")

# In-memory model store populated once at startup for fast inference.
MODEL_CACHE: dict[str, Any] = {}


def normalize_tx_type(value: Any) -> Any:
    """Normalize transaction type strings to uppercase."""
    if isinstance(value, str):
        return value.strip().upper()
    return value


TransactionType = Annotated[
    Literal["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"],
    BeforeValidator(normalize_tx_type),
]


class TransactionRequest(BaseModel):
    """Input payload for transaction fraud prediction."""

    step: int = Field(default=1, ge=1, description="Simulation hour step (>= 1)")
    type: TransactionType = Field(
        ...,
        description="Transaction type: TRANSFER, CASH_OUT, PAYMENT, CASH_IN, or DEBIT",
    )
    amount: float = Field(..., ge=0.0, description="Transaction amount")
    oldbalanceOrg: float = Field(
        ..., ge=0.0, description="Origin account balance before transaction"
    )
    newbalanceOrig: float = Field(
        ..., ge=0.0, description="Origin account balance after transaction"
    )
    oldbalanceDest: float = Field(
        ..., ge=0.0, description="Destination account balance before transaction"
    )
    newbalanceDest: float = Field(
        ..., ge=0.0, description="Destination account balance after transaction"
    )


class EngineeredFeatures(BaseModel):
    """Non-linear indicator features computed from raw transaction inputs."""

    is_account_drained: int
    is_dest_zero_anomaly: int
    amount_to_balance_ratio: float


class PredictionResponse(BaseModel):
    """Response returned by the fraud prediction endpoint."""

    step: int
    type: str
    amount: float
    predicted_class: int
    is_fraud: bool
    verdict: str
    decision_score: float
    fraud_probability: float
    fraud_probability_percent: float
    engineered_features: EngineeredFeatures
    note: str | None = None


def load_model_into_memory() -> dict[str, Any]:
    """Load the pre-trained model bundle into memory (training only if missing)."""
    if MODEL_CACHE:
        return MODEL_CACHE

    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
    else:
        from train_model import train_and_save

        bundle = train_and_save(MODEL_PATH)

    MODEL_CACHE.update(bundle)
    return MODEL_CACHE


def _compute_engineered_features(tx: TransactionRequest) -> tuple[int, int, float]:
    """Compute the three non-linear fraud indicators used by LinearSVC."""
    is_account_drained = int(
        tx.amount == tx.oldbalanceOrg and tx.newbalanceOrig == 0 and tx.amount > 0
    )
    is_dest_zero_anomaly = int(
        tx.oldbalanceDest == 0 and tx.newbalanceDest == 0 and tx.amount > 0
    )
    amount_to_balance_ratio = float(
        np.clip(tx.amount / (tx.oldbalanceOrg + 1.0), 0.0, 10.0)
    )
    return is_account_drained, is_dest_zero_anomaly, amount_to_balance_ratio


def _sigmoid(score: float) -> float:
    """Convert raw LinearSVC decision score into a bounded 0-1 confidence value."""
    clipped = max(-60.0, min(60.0, score))
    return 1.0 / (1.0 + math.exp(-clipped))


def run_prediction(tx: TransactionRequest) -> PredictionResponse:
    """Run fraud inference using the in-memory model bundle."""
    bundle = load_model_into_memory()

    is_account_drained, is_dest_zero_anomaly, ratio = _compute_engineered_features(tx)
    engineered = EngineeredFeatures(
        is_account_drained=is_account_drained,
        is_dest_zero_anomaly=is_dest_zero_anomaly,
        amount_to_balance_ratio=round(ratio, 6),
    )

    if tx.type not in MODEL_TYPES:
        return PredictionResponse(
            step=tx.step,
            type=tx.type,
            amount=tx.amount,
            predicted_class=0,
            is_fraud=False,
            verdict="LEGITIMATE",
            decision_score=-10.0,
            fraud_probability=0.0,
            fraud_probability_percent=0.0,
            engineered_features=engineered,
            note=(
                f"Transaction type '{tx.type}' is outside the PaySim1 fraud-eligible "
                "types (TRANSFER, CASH_OUT) and is classified as legitimate."
            ),
        )

    encoder = bundle["encoder"]
    scaler = bundle["scaler"]
    model = bundle["model"]

    type_encoded = int(encoder.transform([tx.type])[0])
    # Must match the exact column order used during training:
    # step, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest,
    # type_encoded, is_account_drained, is_dest_zero_anomaly, amount_to_balance_ratio
    features = np.array(
        [
            [
                tx.step,
                tx.amount,
                tx.oldbalanceOrg,
                tx.newbalanceOrig,
                tx.oldbalanceDest,
                tx.newbalanceDest,
                type_encoded,
                is_account_drained,
                is_dest_zero_anomaly,
                ratio,
            ]
        ],
        dtype=np.float64,
    )

    scaled_features = scaler.transform(features)
    predicted_class = int(model.predict(scaled_features)[0])
    decision_score = float(model.decision_function(scaled_features)[0])
    prob = _sigmoid(decision_score)

    return PredictionResponse(
        step=tx.step,
        type=tx.type,
        amount=tx.amount,
        predicted_class=predicted_class,
        is_fraud=bool(predicted_class == 1),
        verdict="FRAUD" if predicted_class == 1 else "LEGITIMATE",
        decision_score=round(decision_score, 6),
        fraud_probability=round(prob, 6),
        fraud_probability_percent=round(prob * 100.0, 2),
        engineered_features=engineered,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained model into memory on startup and release on shutdown."""
    load_model_into_memory()
    yield
    MODEL_CACHE.clear()


app = FastAPI(
    title="Mobile Money Fraud Detection API",
    description=(
        "FastAPI service powered by a LinearSVC model trained on the Kaggle PaySim1 "
        "dataset. All endpoints support both GET and POST requests."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.api_route("/", methods=["GET", "POST"], summary="API root overview")
async def root() -> dict[str, Any]:
    """Return service overview and available endpoints."""
    bundle = load_model_into_memory()
    return {
        "service": "Mobile Money Fraud Detection API",
        "status": "running",
        "model_loaded_in_memory": bool(bundle),
        "supported_methods": ["GET", "POST"],
        "endpoints": {
            "root": "/",
            "health": "/health",
            "model_info": "/model-info",
            "predict": "/predict",
            "ui": "/ui",
            "docs": "/docs",
        },
    }


@app.api_route("/ui", methods=["GET", "POST"], summary="Bootstrap 5 Web UI")
async def web_ui() -> FileResponse:
    """Serve the Bootstrap 5 frontend page for testing the fraud API."""
    if not UI_PATH.exists():
        raise HTTPException(status_code=404, detail="UI file index.html not found.")
    return FileResponse(UI_PATH, media_type="text/html")


@app.api_route("/health", methods=["GET", "POST"], summary="Health check")
async def health() -> dict[str, Any]:
    """Check service health and verify the model is cached in memory."""
    bundle = load_model_into_memory()
    return {
        "status": "healthy",
        "model_loaded": "model" in bundle and "scaler" in bundle and "encoder" in bundle,
    }


@app.api_route("/model-info", methods=["GET", "POST"], summary="Model metadata and metrics")
async def model_info() -> dict[str, Any]:
    """Return in-memory model details, features, and evaluation metrics."""
    bundle = load_model_into_memory()
    return {
        "model_type": type(bundle["model"]).__name__,
        "supported_model_types": bundle.get("supported_model_types", list(MODEL_TYPES)),
        "all_accepted_transaction_types": list(ALL_VALID_TYPES),
        "feature_names": bundle["feature_names"],
        "metrics": bundle["metrics"],
    }


@app.get("/predict", response_model=PredictionResponse, summary="Predict fraud (GET)")
async def predict_get(
    step: int = Query(1, ge=1, description="Simulation hour step (>= 1)"),
    type: str = Query(
        ...,
        description="Transaction type: TRANSFER, CASH_OUT, PAYMENT, CASH_IN, or DEBIT",
    ),
    amount: float = Query(..., ge=0.0, description="Transaction amount"),
    oldbalanceOrg: float = Query(
        ..., ge=0.0, description="Origin account balance before transaction"
    ),
    newbalanceOrig: float = Query(
        ..., ge=0.0, description="Origin account balance after transaction"
    ),
    oldbalanceDest: float = Query(
        ..., ge=0.0, description="Destination account balance before transaction"
    ),
    newbalanceDest: float = Query(
        ..., ge=0.0, description="Destination account balance after transaction"
    ),
) -> PredictionResponse:
    """Predict whether a transaction is fraudulent using GET query parameters."""
    try:
        tx = TransactionRequest(
            step=step,
            type=type,
            amount=amount,
            oldbalanceOrg=oldbalanceOrg,
            newbalanceOrig=newbalanceOrig,
            oldbalanceDest=oldbalanceDest,
            newbalanceDest=newbalanceDest,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

    return run_prediction(tx)


@app.post("/predict", response_model=PredictionResponse, summary="Predict fraud (POST)")
async def predict_post(transaction: TransactionRequest) -> PredictionResponse:
    """Predict whether a transaction is fraudulent using a POST JSON payload."""
    return run_prediction(transaction)


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
