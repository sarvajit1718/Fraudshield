
from pydantic import BaseModel

class NetworkTransaction(BaseModel):
    connected_account: str
    direction: str
    amount: float
    step: int
    transaction_type: str
    is_fraud: bool

class NetworkResponse(BaseModel):
    account_id: str

    # Overall account statistics
    total_transactions: int
    incoming_transactions: int
    outgoing_transactions: int
    fraud_transactions: int
    legitimate_transactions: int

    # Pagination information
    limit: int
    offset: int
    returned_transactions: int

    # Transactions in the current page
    connections: list[NetworkTransaction]