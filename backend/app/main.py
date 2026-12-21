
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
from backend.app.services.network_service import get_account_network


app = FastAPI(
    title="FraudShield API",
    description="AI-Based Financial Fraud Detection System",
    version="1.0.0"
)

app.include_router(scans_router)


# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Development only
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
    return {
        "status": "healthy"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionInput):
    return predict_transaction(transaction.model_dump())


@app.post("/explain")
def explain(transaction: TransactionInput):
    return explain_transaction(transaction.model_dump())


@app.post("/anomaly", response_model=AnomalyResponse)
def anomaly(transaction: AnomalyInput):
    return detect_anomaly(transaction.model_dump())


@app.get("/network/{account_id}", response_model=NetworkResponse)
def account_network(
    account_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0)
):
    result = get_account_network(
        account_id,
        limit=limit,
        offset=offset
    )

    if result["total_transactions"] == 0:
        raise HTTPException(
            status_code=404,
            detail="No transactions found for this account"
        )

    return result
