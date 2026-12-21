from pydantic import BaseModel


class NetworkTransaction(BaseModel):
    connected_account: str
    direction: str
    amount: float
    step: int
    transaction_type: str
    is_fraud: bool


class GraphNode(BaseModel):
    id: str
    type: str


class GraphEdge(BaseModel):
    source: str
    target: str
    amount: float
    direction: str
    transaction_type: str
    is_fraud: bool


class NetworkGraph(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class NetworkResponse(BaseModel):
    account_id: str

    total_transactions: int
    incoming_transactions: int
    outgoing_transactions: int
    fraud_transactions: int
    legitimate_transactions: int

    limit: int
    offset: int
    returned_transactions: int

    connections: list[NetworkTransaction]
    graph: NetworkGraph