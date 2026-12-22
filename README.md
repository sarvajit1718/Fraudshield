# FraudShield
### AI-Based Financial Fraud Detection Using Machine Learning and Explainable AI

<p align="center">
  <strong>An intelligent transaction-monitoring system combining supervised learning, anomaly detection, explainable AI, and transaction network analysis.</strong>
</p>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Objectives](#2-project-objectives)
3. [System Architecture](#3-system-architecture)
4. [Technology Stack](#4-technology-stack)
5. [Repository Structure](#5-repository-structure)
6. [Machine Learning Pipeline](#6-machine-learning-pipeline)
7. [Installation and Setup](#7-installation-and-setup)
8. [Running FraudShield](#8-running-fraudshield)
9. [API Documentation](#9-api-documentation)
10. [Transaction Network Database](#10-transaction-network-database)
11. [Frontend Integration](#11-frontend-integration)
12. [Software Engineering Practices](#12-software-engineering-practices)
13. [Limitations and Security Considerations](#13-limitations-and-security-considerations)
14. [Troubleshooting](#14-troubleshooting)
15. [Future Improvements](#15-future-improvements)

---

## 1. Project Overview

FraudShield is an AI-based financial fraud detection system designed to identify potentially fraudulent financial transactions using machine learning techniques.

Traditional rule-based fraud detection systems rely on predefined conditions. FraudShield explores a data-driven approach by learning transaction patterns and combining multiple analytical techniques.

The system consists of four major analytical capabilities:

- **Supervised fraud detection:** A Random Forest classifier predicts the probability that a transaction is fraudulent.
- **Explainable AI:** SHAP explains which transaction features contributed to a prediction.
- **Anomaly detection:** Isolation Forest identifies unusual transaction patterns.
- **Transaction network analysis:** NetworkX-based analysis explores relationships between sender and receiver accounts.

A FastAPI backend exposes these capabilities through REST APIs. A Streamlit frontend can consume these APIs to provide an interactive user interface.

### Core design principle

Each analytical component has a distinct responsibility. The supervised classifier is the primary fraud prediction mechanism, while anomaly detection and network analysis provide supplementary investigative information.

---

## 2. Project Objectives

- Analyse financial transaction patterns using a large synthetic transaction dataset.
- Develop and evaluate machine learning models for fraud classification.
- Address severe class imbalance in financial fraud data.
- Engineer transaction-level and historical behavioural features.
- Explain model predictions using SHAP.
- Investigate unusual transaction behaviour using Isolation Forest.
- Explore relationships between financial accounts using graph analysis.
- Expose analytical functionality through modular REST APIs.
- Separate the frontend from the backend to support independent development.

---

## 3. System Architecture

FraudShield follows a modular, layered architecture. The API layer handles incoming requests, service modules contain the application logic, and persisted model artifacts provide the trained intelligence.

### 3.1 High-level architecture

```mermaid
flowchart TB
    U["User"] --> FE["Streamlit Frontend"]
    FE --> API["FastAPI REST API"]

    API --> PS["Prediction Service"]
    API --> ES["Explanation Service"]
    API --> AS["Anomaly Detection Service"]
    API --> NS["Network Analysis Service"]

    PS --> RF["Random Forest Model"]
    ES --> SHAP["SHAP Explainer"]
    SHAP --> RF

    AS --> IF["Isolation Forest Model"]
    NS --> DB[("SQLite Transaction Database")]

    RF --> MA["Saved Model Artifacts"]
    IF --> MA

    style API fill:#dbeafe,stroke:#2563eb,color:#111827
    style FE fill:#dcfce7,stroke:#16a34a,color:#111827
    style DB fill:#fef3c7,stroke:#d97706,color:#111827
```

### 3.2 Architectural layers

| Layer | Responsibility |
|---|---|
| Presentation | Streamlit interface and user interaction |
| API | HTTP endpoints, request validation and response formatting |
| Service | Prediction, explanation, anomaly detection and network operations |
| Model | Trained Random Forest and Isolation Forest artifacts |
| Data | SQLite transaction database and model metadata |

### 3.3 Request lifecycle

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant API as FastAPI
    participant Schema as Pydantic Schema
    participant Service as Backend Service
    participant Model as ML Model / Database

    User->>UI: Submit transaction or account ID
    UI->>API: Send HTTP request
    API->>Schema: Validate input
    Schema-->>API: Validated request
    API->>Service: Invoke relevant service
    Service->>Model: Run inference or database query
    Model-->>Service: Return analytical result
    Service-->>API: Structured result
    API-->>UI: JSON response
    UI-->>User: Display result
```

### 3.4 Design decisions

**Separation of concerns**

Each service handles a specific analytical responsibility. API routes do not directly implement model inference or database queries.

**Single responsibility**

Prediction, explainability, anomaly detection and network analysis are maintained in separate modules.

**Model artifact persistence**

Models and preprocessing objects are trained offline and saved. The backend loads the artifacts when the application starts rather than retraining models for each request.

**Input validation**

Pydantic schemas validate incoming requests before they reach the service layer.

**Pagination**

Network queries support `limit` and `offset` to avoid returning an entire account transaction history in one response.

---

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Explainable AI | SHAP |
| Graph Analysis | NetworkX, PyVis |
| Backend | FastAPI |
| API Server | Uvicorn |
| Database | SQLite |
| Model Persistence | Joblib |
| Experimentation | Jupyter Notebook |
| Frontend | Streamlit (separate frontend implementation) |
| Version Control | Git and GitHub |

---

## 5. Repository Structure

```text
FraudShield/
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   │
│   │   ├── api/
│   │   │   └── __init__.py
│   │   │
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   ├── transaction.py
│   │   │   ├── anomaly.py
│   │   │   └── network.py
│   │   │
│   │   └── services/
│   │       ├── __init__.py
│   │       ├── prediction_service.py
│   │       ├── explanation_service.py
│   │       ├── anomaly_service.py
│   │       └── network_service.py
│   │
│   ├── build_network_db.py
│   ├── verify_artifacts.py
│   └── requirements.txt
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── transactions_with_engineered_features.csv
│       └── transactions.db
│
├── models/
│   ├── random_forest_model.pkl
│   ├── preprocessor.pkl
│   ├── model_metadata.json
│   ├── isolation_forest_model.pkl
│   ├── isolation_forest_scaler.pkl
│   └── isolation_forest_metadata.json
│
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_temporal_analysis.ipynb
│   ├── 03_preprocessing_and_model_training.ipynb
│   ├── 04_engineered_features_and_model_comparison.ipynb
│   ├── 05_isolation_forest_anomaly_detection.ipynb
│   └── 06_transaction_network_analysis.ipynb
│
├── reports/
│   ├── fraud_transaction_network.png
│   ├── transaction_network.html
│   └── network_analysis_summary.csv
│
├── .gitignore
└── README.md
```

**Note:** The CSV datasets and SQLite database are intentionally excluded from Git because of their size. They must be generated or obtained locally before using the network-analysis endpoint.

---

## 6. Machine Learning Pipeline

### 6.1 Dataset

FraudShield uses the PaySim synthetic financial transaction dataset.

Dataset characteristics:

| Property | Value |
|---|---:|
| Total transactions | 6,362,620 |
| Fraudulent transactions | 8,213 |
| Legitimate transactions | 6,354,407 |
| Original features | 11 |
| Fraud prevalence | Approximately 0.129% |

The dataset contains transaction types, amounts, account balances, sender and receiver identifiers, and fraud labels.

### 6.2 Data preprocessing

The supervised model uses the following input features:

- `step`
- `type`
- `amount`
- `oldbalanceOrg`
- `oldbalanceDest`

Preprocessing includes:

- StandardScaler for numerical features.
- OneHotEncoder for transaction type.
- ColumnTransformer to apply transformations consistently.
- Class-weight handling to address class imbalance.

The target label and post-transaction balance fields are excluded from model input to avoid target leakage.

### 6.3 Primary model: Random Forest

Random Forest is the primary supervised fraud classification model.

The model produces a fraud probability, which is compared against a threshold selected using validation data.

The prediction logic is:

\[
Prediction =
\begin{cases}
FRAUD, & P(fraud) \geq threshold \\
LEGITIMATE, & P(fraud) < threshold
\end{cases}
\]

The selected validation threshold is approximately `0.897308`.

**Important:** The threshold is not automatically 0.5. It was selected through validation-based threshold tuning.

### 6.4 Model evaluation

The baseline Random Forest achieved the following results on the held-out synthetic test split:

| Metric | Result |
|---|---:|
| Average Precision | 0.8669 |
| ROC-AUC | 0.9980 |
| Precision | 0.9529 |
| Recall | 0.6912 |
| F1-score | 0.8012 |

These metrics describe performance on the selected synthetic test data. They should not be interpreted as guaranteed performance on real financial transactions.

### 6.5 Feature engineering

Additional behavioural features were explored:

- `mad_score`
- `amount_mad_flag`
- `receiver_in_degree`

Historical features were calculated using information from previous simulation steps.

Feature engineering was evaluated against the baseline model. The original five-feature Random Forest performed better on the validation and test comparisons, so the engineered features were not added to the primary supervised model.

### 6.6 Explainable AI

SHAP (SHapley Additive exPlanations) is used to interpret the Random Forest predictions.

The explanation service:

1. Receives a transaction.
2. Applies the saved preprocessing pipeline.
3. Calculates SHAP values.
4. Associates values with transformed feature names.
5. Sorts contributions by absolute magnitude.
6. Returns the contributions through the API.

Positive contributions push the model output towards the fraud class; negative contributions push it away.

SHAP contributions are not percentage-point changes in fraud probability.

### 6.7 Anomaly detection

Isolation Forest is implemented as an experimental anomaly detection component.

It uses:

- Transaction amount
- Sender balance
- Receiver balance
- Simulation step
- Engineered behavioural features

The anomaly detector provides a supplementary signal. It is not the primary fraud classifier and should not be treated as a reliable standalone fraud decision system.

### 6.8 Transaction network analysis

Network analysis explores relationships between accounts.

- Accounts are represented as graph nodes.
- Transactions are represented as directed edges.
- Sender and receiver relationships are examined.
- Degree and connected-component statistics are calculated.
- PyVis provides interactive network visualisation.

Graph relationships and high-degree accounts are investigative signals, not proof of fraudulent activity.

---

## 7. Installation and Setup

### 7.1 Prerequisites

Install:

- Python 3.11
- Git
- Conda or Python virtual environment
- pip

### 7.2 Clone the repository

```bash
git clone https://github.com/sarvajit1718/Fraudshield.git
cd Fraudshield
```

### 7.3 Create an environment

Using Conda:

```bash
conda create -n fraudshield python=3.11 -y
conda activate fraudshield
```

Alternatively, using Python:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 7.4 Install backend dependencies

```bash
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

### 7.5 Verify model artifacts

Run:

```bash
python backend/verify_artifacts.py
```

The verification script checks the presence and loadability of the Random Forest model, preprocessing object and metadata.

The Isolation Forest artifacts are also required for the anomaly endpoint.

---

## 8. Running FraudShield

### 8.1 Start the backend

From the project root:

```bash
python -m uvicorn backend.app.main:app --reload
```

Expected local address:

```text
http://127.0.0.1:8000
```

### 8.2 Check application health

Open:

```text
http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "healthy"
}
```

### 8.3 Open interactive API documentation

FastAPI automatically generates Swagger UI.

Open:

```text
http://127.0.0.1:8000/docs
```

Use Swagger UI to inspect endpoints, submit requests and view JSON responses.

---

## 9. API Documentation

Base URL for local development:

```text
http://127.0.0.1:8000
```

### Endpoint summary

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Health check |
| GET | `/ready` | Artifact and database readiness check |
| POST | `/predict` | Predict transaction fraud |
| POST | `/explain` | Explain prediction using SHAP |
| POST | `/anomaly` | Detect unusual transaction behaviour |
| POST | `/scan` | Upload and predict a transaction CSV |
| GET | `/network/{account_id}` | Retrieve account transaction connections |

### 9.1 Fraud prediction

**Endpoint**

```http
POST /predict
```

**Request**

```json
{
  "step": 500,
  "type": "TRANSFER",
  "amount": 150000,
  "oldbalanceOrg": 200000,
  "oldbalanceDest": 50000
}
```

**Example response**

```json
{
  "fraud_probability": 0.02066864766444024,
  "prediction": "LEGITIMATE",
  "threshold": 0.8973080733152606
}
```

The response contains:

- `fraud_probability`: predicted probability of the fraud class.
- `prediction`: threshold-based classification.
- `threshold`: decision threshold loaded from model metadata.

### 9.2 SHAP explanation

**Endpoint**

```http
POST /explain
```

**Request**

Uses the same transaction input schema as `/predict`.

**Example response structure**

```json
{
  "explanation": [
    {
      "feature": "num__oldbalanceDest",
      "contribution": -0.3318997
    },
    {
      "feature": "num__amount",
      "contribution": -0.0892541
    }
  ]
}
```

The complete response contains contributions for the transformed model features, sorted by absolute contribution.

### 9.3 Anomaly detection

**Endpoint**

```http
POST /anomaly
```

**Request**

```json
{
  "step": 500,
  "amount": 150000,
  "oldbalanceOrg": 200000,
  "oldbalanceDest": 50000,
  "mad_score": 1.5,
  "amount_mad_flag": 0,
  "receiver_in_degree": 5
}
```

**Example response**

```json
{
  "anomaly_score": -0.2255303145695831,
  "threshold": 0.08916033146246971,
  "is_anomaly": false,
  "status": "NORMAL"
}
```

The anomaly endpoint expects the engineered features as inputs. In a production workflow, these should be calculated from appropriate transaction history rather than manually entered by users.

### 9.4 Account network lookup

**Endpoint**

```http
GET /network/{account_id}
```

**Query parameters**

| Parameter | Default | Constraint | Purpose |
|---|---:|---|---|
| `limit` | 50 | 1–200 | Maximum records returned |
| `offset` | 0 | 0 or greater | Pagination starting position |

**Example**

```http
GET /network/C803116137?limit=10&offset=0
```

The response includes:

- Total transactions.
- Incoming and outgoing transaction counts.
- Fraudulent and legitimate transaction counts.
- Pagination metadata.
- Connected accounts and transaction details.

**Error handling**

An unknown account returns HTTP `404`:

```json
{
  "detail": "No transactions found for this account"
}
```

Invalid query parameters or request bodies are validated by FastAPI and return HTTP `422`.

---

## 10. Transaction Network Database

The SQLite database is generated locally from the engineered transaction CSV.

### Required source file

```text
data/processed/transactions_with_engineered_features.csv
```

Generate this file using the feature-engineering workflow in Notebook 04.

### Build the database

From the project root:

```bash
python backend/build_network_db.py
```

This script:

1. Reads the engineered CSV in chunks.
2. Imports the required transaction columns.
3. Creates the SQLite `transactions` table.
4. Builds sender and receiver indexes.
5. Stores the database at:

```text
data/processed/transactions.db
```

The network service uses this database for account lookups.

**Important:** The database and processed CSV are excluded from Git. Each developer who needs the network endpoint must generate or obtain the required CSV and build the database locally.

The prediction, explanation and anomaly endpoints do not depend on this SQLite database.

---

## 11. Frontend Integration

The frontend and backend are separate components.

The Streamlit frontend communicates with FastAPI through HTTP requests.

### Example Python integration

```python
import requests

API_BASE_URL = "http://127.0.0.1:8000"

transaction = {
    "step": 500,
    "type": "TRANSFER",
    "amount": 150000,
    "oldbalanceOrg": 200000,
    "oldbalanceDest": 50000
}

response = requests.post(
    f"{API_BASE_URL}/predict",
    json=transaction,
    timeout=30
)

response.raise_for_status()

result = response.json()

print(result)
```

### Integration guidelines

- Keep the API base URL in configuration rather than hardcoding it throughout the frontend.
- Send JSON request bodies using the exact field names defined by the backend schemas.
- Handle HTTP `404`, `422` and `5xx` responses.
- Display fraud probability separately from the final classification.
- Do not interpret a legitimate prediction as a guarantee that a transaction is safe.
- Display anomaly detection as a supplementary signal.
- Use pagination for account network results.

### Remote development

`127.0.0.1` refers to the computer making the request. It will not connect your friend's laptop to your backend.

For collaboration across different locations, deploy the backend to a reachable host or use a secure temporary development tunnel. Configure the frontend with that host's API URL.

Do not expose the development server publicly without restricting CORS and implementing appropriate access controls.

---

## 12. Software Engineering Practices

FraudShield is organised around maintainability, modularity and reproducibility.

### 12.1 Separation of concerns

The application separates:

- HTTP routing and application configuration.
- Request and response schemas.
- Business and analytical services.
- Model artifacts.
- Data preparation and experimentation.

This reduces coupling and makes individual components easier to test and maintain.

### 12.2 Reproducibility

- Persist trained models and preprocessing objects.
- Store decision thresholds and feature metadata.
- Keep experimentation notebooks separate from runtime services.
- Maintain consistent feature ordering between training and inference.

### 12.3 Data management

Large datasets and generated databases are excluded from version control.

The `.gitignore` file prevents large local data files and environment secrets from being committed.

### 12.4 Input validation

Pydantic schemas enforce constraints on transaction fields, including non-negative amounts and balances, valid transaction types and positive simulation steps.

### 12.5 API design

The backend uses HTTP methods according to operation type, JSON request and response bodies, meaningful status codes, and pagination for network results.

### 12.6 Suggested development workflow

1. Create a separate Git branch for a new feature.
2. Make changes within the relevant module.
3. Test the affected service and endpoint.
4. Review the changes before committing.
5. Use descriptive commit messages.
6. Merge tested changes into the main branch.

Example:

```bash
git checkout -b feature/frontend-integration
```

---

## 13. Limitations and Security Considerations

### Model limitations

- PaySim is a synthetic dataset and does not represent every real-world banking environment.
- Severe class imbalance affects model evaluation and threshold selection.
- Model performance can change when transaction distributions change.
- Isolation Forest showed weak standalone fraud-detection performance in validation.
- Network connections indicate relationships, not confirmed criminal behaviour.

### API security

The current backend is intended for development and demonstration.

Before production deployment:

- Restrict CORS to trusted frontend origins.
- Add authentication and authorization.
- Use HTTPS.
- Validate and limit incoming requests.
- Add rate limiting and monitoring.
- Avoid exposing sensitive account identifiers and transaction data in logs.
- Secure model and database files.
- Pin and regularly review dependency versions.

The backend now restricts CORS to origins configured by the `CORS_ORIGINS` environment variable. The default allows only local Streamlit origins (`http://127.0.0.1:8501` and `http://localhost:8501`). Set the variable explicitly for deployed frontend origins.

### Operational considerations

The model artifacts use Python serialization through Joblib. Load only trusted artifacts, and maintain compatible Python and library versions between training and inference.

---

## 14. Troubleshooting

| Problem | Possible cause | Resolution |
|---|---|---|
| Model file not found | Missing model artifact | Verify the `models/` directory |
| Database not found | SQLite database not generated | Run `backend/build_network_db.py` |
| Module import error | Wrong working directory | Run Uvicorn from the project root |
| Missing Python package | Dependencies not installed | Install `backend/requirements.txt` |
| HTTP 422 | Invalid request fields or values | Check the endpoint schema |
| HTTP 404 on network lookup | Account does not exist | Verify the account ID |
| Frontend cannot connect | Incorrect API URL or network access | Check backend host and port |
| Model loading error | Incompatible dependency versions | Restore compatible training/runtime versions |

---

## 15. Future Improvements

Potential extensions include:

- Authentication and role-based access control.
- Integration of network-based risk signals into transaction investigation.
- Model monitoring and drift detection.
- Automated retraining and model versioning.
- Persistent audit logs.
- Automated unit, integration and API tests.
- Containerisation using Docker.
- Cloud deployment and CI/CD automation.
- Real-time transaction streaming.

---

## Project Status

| Component | Status |
|---|---|
| Dataset inspection and analysis | Completed |
| Supervised model training | Completed |
| Feature engineering experiments | Completed |
| Isolation Forest experiment | Completed |
| SHAP explainability | Completed |
| Transaction network analysis | Completed |
| FastAPI backend | Implemented |
| Core API validation | Tested |
| Streamlit frontend integration | Completed |
| Production deployment | Pending |

---

## Authors and Contributions

FraudShield is an academic software project focused on machine learning-based financial fraud detection and explainability.

Contributors: Add the project team's names and individual contributions here.

---

**FraudShield — Making financial transaction analysis more intelligent, interpretable, and accessible.**
