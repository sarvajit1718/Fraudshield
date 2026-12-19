
from typing import Literal
from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    step: int = Field(ge=1)
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)


class PredictionResponse(BaseModel):
    fraud_probability: float
    prediction: str
    threshold: float
