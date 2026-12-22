
import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from backend.app.api.scans import router as scans_router

from backend.app.schemas.transaction import (
    TransactionInput,
    PredictionResponse
)
from backend.app.schemas.anomaly import (
    AnomalyInput,
    AnomalyResponse
)
from backend.app.schemas.network import NetworkResponse

from backend.app.services.prediction_service import predict_transaction
from backend.app.services.explanation_service import explain_transaction
from backend.app.services.anomaly_service import detect_anomaly
from backend.app.services.network_service import (
    NetworkDatabaseUnavailable,
    DB_PATH,
    get_account_network,
)

from backend.app.services.prediction_service import (
    METADATA_PATH,
    MODEL_PATH,
    PREPROCESSOR_PATH,
)
from backend.app.services.anomaly_service import (
    METADATA_PATH as ANOMALY_METADATA_PATH,
    MODEL_PATH as ANOMALY_MODEL_PATH,
    SCALER_PATH as ANOMALY_SCALER_PATH,
)


app = FastAPI(
    title="FraudShield API",
    description="AI-Based Financial Fraud Detection System",
    version="1.0.0"
)

app.include_router(scans_router)


cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://127.0.0.1:8501,http://localhost:8501",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Welcome to FraudShield API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/ready")
def readiness():
    components = {
        "prediction_model": (
            MODEL_PATH.exists()
            and PREPROCESSOR_PATH.exists()
            and METADATA_PATH.exists()
        ),
        "anomaly_model": (
            ANOMALY_MODEL_PATH.exists()
            and ANOMALY_SCALER_PATH.exists()
            and ANOMALY_METADATA_PATH.exists()
        ),
        "network_database": DB_PATH.exists(),
    }
    ready = all(components.values())
    response = {
        "status": "ready" if ready else "not_ready",
        "components": components,
    }
    if not ready:
        raise HTTPException(status_code=503, detail=response)
    return response


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionInput):
    try:
        return predict_transaction(transaction.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from exc


@app.post("/explain")
def explain(transaction: TransactionInput):
    try:
        return explain_transaction(transaction.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Explanation failed.",
        ) from exc


@app.post("/anomaly", response_model=AnomalyResponse)
def anomaly(transaction: AnomalyInput):
    try:
        return detect_anomaly(transaction.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Anomaly detection failed.",
        ) from exc


@app.get("/network/{account_id}", response_model=NetworkResponse)
def account_network(
    account_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0)
):
    try:
        result = get_account_network(
            account_id,
            limit=limit,
            offset=offset
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NetworkDatabaseUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="Network database is unavailable",
        ) from exc

    if result["total_transactions"] == 0:
        raise HTTPException(
            status_code=404,
            detail="No transactions found for this account"
        )

    return result
