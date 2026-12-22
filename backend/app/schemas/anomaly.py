
from pydantic import BaseModel, Field


class AnomalyInput(BaseModel):
    step: int = Field(ge=1)
    amount: float = Field(ge=0, allow_inf_nan=False)
    oldbalanceOrg: float = Field(ge=0, allow_inf_nan=False)
    oldbalanceDest: float = Field(ge=0, allow_inf_nan=False)

    mad_score: float = Field(ge=0, allow_inf_nan=False)
    amount_mad_flag: int = Field(ge=0, le=1)
    receiver_in_degree: int = Field(ge=0)

class AnomalyResponse(BaseModel):
    anomaly_score: float
    threshold: float
    is_anomaly: bool
    status: str
    signal_type: str = "experimental_isolation_forest"
