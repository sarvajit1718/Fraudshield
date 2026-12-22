from pydantic import BaseModel, Field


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
    transaction_count: int = 1
    fraud_count: int = 0
    direction: str
    transaction_type: str
    is_fraud: bool
    transaction_types: list[str] = Field(default_factory=list)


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
    next_offset: int | None = None
    previous_offset: int | None = None
    has_previous: bool = False
    has_next: bool = False
    graph_is_complete: bool = False
    graph_representation: str = "partial paginated account network"
    signal_context: dict[str, str] = Field(
        default_factory=lambda: {
            "ground_truth": "Dataset isFraud labels",
            "random_forest": "Not included in network data",
            "isolation_forest": "Not included in network data",
        }
    )

    connections: list[NetworkTransaction]
    graph: NetworkGraph