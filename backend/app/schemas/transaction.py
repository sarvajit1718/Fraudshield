
from typing import Literal
from pydantic import BaseModel, Field, field_validator


class TransactionInput(BaseModel):
    step: int = Field(ge=1)
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(ge=0, allow_inf_nan=False)
    oldbalanceOrg: float = Field(ge=0, allow_inf_nan=False)
    oldbalanceDest: float = Field(ge=0, allow_inf_nan=False)

    @field_validator("type", mode="before")
    @classmethod
    def normalize_transaction_type(cls, value):
        return value.strip().upper() if isinstance(value, str) else value


class PredictionResponse(BaseModel):
    fraud_probability: float
    prediction: str
    threshold: float
