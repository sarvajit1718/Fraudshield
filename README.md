# FraudShield
### AI-Powered Financial Fraud Detection & Investigation System

FraudShield is an intelligent financial transaction monitoring and investigation platform designed to identify potentially fraudulent transactions, detect unusual behaviour, explain machine learning predictions, and investigate relationships between financial accounts.

The platform combines machine learning, explainable AI, anomaly detection, and transaction network analysis in one unified application.

Rather than simply classifying a transaction as fraudulent or legitimate, FraudShield provides additional analytical information to help users understand suspicious activity.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [System Architecture](#system-architecture)
4. [How FraudShield Works](#how-fraudshield-works)
5. [Application Navigation](#application-navigation)
6. [Technology Stack](#technology-stack)
7. [Project Structure](#project-structure)
8. [Machine Learning Architecture](#machine-learning-architecture)
9. [Backend Architecture](#backend-architecture)
10. [Database and Network Intelligence](#database-and-network-intelligence)
11. [Installation and Setup](#installation-and-setup)
12. [Running the Application](#running-the-application)
13. [API Overview](#api-overview)
14. [Testing](#testing)
15. [Configuration](#configuration)
16. [Limitations](#limitations)
17. [Future Improvements](#future-improvements)

---

## Project Overview

Financial fraud is a major challenge for modern digital payment systems. Large transaction volumes, evolving fraud patterns, and complex account relationships make manual investigation difficult.

FraudShield addresses this problem through multiple analytical components:

- **Fraud Prediction:** Uses a Random Forest classifier to estimate the probability of a transaction being fraudulent.
- **Explainable AI:** Uses SHAP to explain which transaction features contributed to a prediction.
- **Anomaly Detection:** Uses Isolation Forest to identify unusual transaction behaviour.
- **Network Investigation:** Examines relationships between accounts using transaction history and graph-based analysis.
- **Batch Scanning:** Processes multiple transactions from CSV files.
- **Centralized Dashboard:** Brings fraud monitoring and investigation features together in one interface.

### Project Objective

To build an integrated financial fraud detection and investigation system that combines predictive modelling with explainability and relationship analysis.

---

## Key Features

| Feature | Description |
|---|---|
| Fraud Prediction | Predicts the likelihood of transaction fraud |
| SHAP Explainability | Explains individual model predictions |
| Anomaly Detection | Identifies unusual transaction patterns |
| Batch Scanning | Analyses transactions from CSV files |
| Network Investigation | Explores relationships between accounts |
| Fraud Dashboard | Provides a centralized monitoring interface |
| API Integration | Connects the frontend with the backend |
| Historical Analysis | Uses transaction history for investigation |

---

## System Architecture

FraudShield follows a modular architecture with separate frontend, backend, machine learning, and data layers.

### High-Level Architecture

```mermaid
flowchart TB
    USER["User / Fraud Analyst"]

    subgraph FRONTEND["Presentation Layer"]
        UI["Streamlit Application"]
        DASH["Command Center"]
        FD["Fraud Detection"]
        BS["Batch Scanning"]
        EX["Explainability"]
        AD["Anomaly Detection"]
        NI["Network Investigation"]
    end

    subgraph BACKEND["Backend Layer"]
        API["FastAPI"]
        PRED["Prediction Service"]
        SHAP["Explanation Service"]
        ANOM["Anomaly Service"]
        NET["Network Service"]
    end

    subgraph ML["Machine Learning Layer"]
        RF["Random Forest Model"]
        IF["Isolation Forest Model"]
        SX["SHAP Explainer"]
        PRE["Preprocessing Artifacts"]
    end

    subgraph DATA["Data Layer"]
        DB[("SQLite Transaction Database")]
        CSV["PaySim Dataset / CSV Input"]
        ART["Saved Model Artifacts"]
    end

    USER --> UI
    UI --> DASH
    UI --> FD
    UI --> BS
    UI --> EX
    UI --> AD
    UI --> NI

    DASH --> API
    FD --> API
    BS --> API
    EX --> API
    AD --> API
    NI --> API

    API --> PRED
    API --> SHAP
    API --> ANOM
    API --> NET

    PRED --> RF
    PRED --> PRE
    SHAP --> SX
    SHAP --> RF
    ANOM --> IF
    NET --> DB

    CSV --> DB
    CSV --> ART
    ART --> RF
    ART --> IF
```

### Architecture Layers

**1. Presentation Layer**

The Streamlit frontend provides the interface through which users submit transactions, upload files, view predictions, and investigate suspicious accounts.

**2. Backend Layer**

FastAPI handles incoming requests, validates input, invokes the appropriate services, and returns structured responses.

**3. Machine Learning Layer**

Contains the trained fraud classification model, anomaly detection model, preprocessing components, and SHAP explainability functionality.

**4. Data Layer**

Stores transaction information and provides the historical data required for network investigation and analytical operations.

---

## How FraudShield Works

The system follows a straightforward processing workflow.

```mermaid
flowchart TD
    A["Transaction Input"] --> B{"Input Type"}
    B -->|"Single Transaction"| C["Transaction Validation"]
    B -->|"CSV Upload"| D["CSV Validation"]
    C --> E["Feature Preparation"]
    D --> E
    E --> F["Random Forest Prediction"]
    F --> G["Fraud Probability"]
    G --> H["Decision Threshold"]
    H --> I["Fraud / Legitimate Result"]
    I --> J["SHAP Explanation"]
    E --> K["Anomaly Detection"]
    E --> L["Historical Network Analysis"]
    J --> M["Investigation Dashboard"]
    K --> M
    L --> M
    I --> M
```

### Processing Explanation

1. The user enters transaction information or uploads a CSV file.
2. The backend validates the incoming data.
3. The transaction features are prepared in the required order.
4. The Random Forest model generates a fraud probability.
5. The probability is compared against the configured decision threshold.
6. SHAP can be used to explain the model's prediction.
7. Anomaly detection provides an additional signal about unusual behaviour.
8. Network investigation provides account relationship information.
9. Results are displayed in the Streamlit application.

The fraud classifier, anomaly detector, and network analysis are separate analytical components. Their outputs should not be interpreted as interchangeable predictions.

---

## Application Navigation

FraudShield contains six main application modules.

### 1. Command Center

The central dashboard provides an overview of the fraud detection application.

It brings important monitoring information and navigation to the different investigation modules.

### 2. Fraud Detection

Allows users to submit individual financial transactions.

The prediction service processes the input and returns the model's classification and probability.

### 3. Batch Scanning

Allows users to upload CSV files containing multiple financial transactions.

The system validates the uploaded file, processes the transactions, and presents the resulting predictions and analytical information.

### 4. Explainability

Uses SHAP (SHapley Additive exPlanations) to help explain individual machine learning predictions.

The feature contribution information helps users understand which transaction attributes influenced the model output.

### 5. Anomaly Detection

Uses Isolation Forest and additional transaction behaviour features to identify unusual activity.

An anomaly indicates unusual behaviour, not necessarily confirmed fraud.

### 6. Network Investigation

Examines relationships between accounts through transaction history.

The network analysis component aggregates relationships and provides information about connected accounts and fraud-labelled transactions.

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Backend API | FastAPI |
| API Server | Uvicorn |
| Primary ML Model | Random Forest |
| Anomaly Detection | Isolation Forest |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Network Analysis | NetworkX |
| Database | SQLite |
| Testing | Pytest |
| Version Control | Git and GitHub |

---

## Project Structure

The repository is organized into separate directories to keep the application modular and maintainable.

```text
Fraudshield/
│
├── backend/
│   │
│   ├── app/
│   │   ├── api/
│   │   │   └── scans.py
│   │   │
│   │   ├── schemas/
│   │   │   ├── anomaly.py
│   │   │   └── network.py
│   │   │
│   │   ├── services/
│   │   │   ├── anomaly_service.py
│   │   │   ├── explanation_service.py
│   │   │   └── network_service.py
│   │   │
│   │   └── main.py
│   │
│   ├── build_network_db.py
│   ├── migrate_network_db.py
│   └── requirements.txt
│
├── frontend/
│   │
│   ├── assets/
│   │   └── styles.css
│   │
│   ├── components/
│   │   ├── result_cards.py
│   │   ├── sidebar.py
│   │   └── transaction_form.py
│   │
│   ├── pages/
│   │   ├── dashboard.py
│   │   ├── fraud_detection.py
│   │   ├── batch_scanning.py
│   │   ├── explainability.py
│   │   ├── anomaly_detection.py
│   │   └── network_analysis.py
│   │
│   ├── services/
│   │   └── api_client.py
│   │
│   └── app.py
│
├── models/
│   └── Trained model artifacts
│
├── config/
│   └── Configuration files
│
├── notebooks/
│   └── Model development and experimentation
│
├── reports/
│   └── Evaluation and analysis reports
│
├── tests/
│   └── Automated test files
│
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

*Note: The structure above highlights the main application components. Model artifacts, configuration files, and experimental files may have additional files inside their respective directories.*

### Directory Explanation

| Directory / File | Responsibility |
|---|---|
| `backend/app/api/` | API endpoints and request handling |
| `backend/app/schemas/` | Data validation and response schemas |
| `backend/app/services/` | Business logic and analytical services |
| `backend/app/main.py` | FastAPI application entry point |
| `backend/build_network_db.py` | Builds the network transaction database |
| `backend/migrate_network_db.py` | Updates the network database schema |
| `frontend/app.py` | Streamlit application entry point |
| `frontend/pages/` | Individual application pages |
| `frontend/components/` | Reusable frontend components |
| `frontend/services/` | Frontend API communication |
| `frontend/assets/` | Styling and visual assets |
| `models/` | Trained model artifacts |
| `notebooks/` | Development and experimentation |
| `reports/` | Model evaluation and project reports |
| `tests/` | Automated tests |

---

## Machine Learning Architecture

FraudShield uses supervised learning for fraud prediction and unsupervised learning for additional anomaly detection.

### 1. Fraud Prediction — Random Forest

The primary prediction component uses a Random Forest classifier.

The model processes five transaction features:

| Feature | Description |
|---|---|
| `step` | Time step of the transaction |
| `type` | Transaction type |
| `amount` | Transaction amount |
| `oldbalanceOrg` | Origin account balance before transaction |
| `oldbalanceDest` | Destination account balance before transaction |

The model produces class probabilities, and the fraud probability is compared with a configured decision threshold.

The configured threshold is approximately:

```text
0.8973080733152606
```

The threshold is used to convert model probabilities into a final classification.

### 2. Explainable AI — SHAP

SHAP helps interpret the output of the Random Forest model.

It calculates feature contributions that explain how individual input features influence a prediction.

The explanation component helps answer questions such as:

- Which features influenced the prediction?
- Did the transaction amount contribute to the result?
- Did account balance changes influence the prediction?
- Which features pushed the prediction towards or away from fraud?

SHAP contributions are explanations of the model output, not independent fraud probabilities.

### 3. Anomaly Detection — Isolation Forest

Isolation Forest identifies observations that differ from the expected data distribution.

FraudShield uses transaction behaviour features to provide an additional anomaly signal.

The anomaly detector is supplementary to the main fraud classifier.

An anomaly flag does not automatically mean that a transaction is fraudulent.

### Machine Learning Workflow

```mermaid
flowchart TD
    A["PaySim Dataset"] --> B["Data Preprocessing"]
    B --> C["Feature Engineering"]
    C --> D["Training and Evaluation"]
    D --> E["Random Forest"]
    D --> F["Isolation Forest"]
    E --> G["Saved Prediction Artifact"]
    F --> H["Saved Anomaly Artifact"]
    G --> I["Inference Services"]
    H --> I
    I --> J["Prediction and Anomaly Results"]
```

---

## Backend Architecture

The backend is built using FastAPI and follows a service-oriented structure.

The API layer handles requests, while the service layer contains the main application logic.

```mermaid
flowchart TD
    A["HTTP Request"] --> B["FastAPI Application"]
    B --> C["Request Validation"]
    C --> D{"Requested Operation"}
    D --> E["Prediction Service"]
    D --> F["Explanation Service"]
    D --> G["Anomaly Service"]
    D --> H["Network Service"]
    E --> I["Prediction Response"]
    F --> J["Explanation Response"]
    G --> K["Anomaly Response"]
    H --> L["Network Response"]
    I --> M["HTTP Response"]
    J --> M
    K --> M
    L --> M
```

### Backend Responsibilities

**API Layer**

- Receives HTTP requests.
- Validates incoming data.
- Calls the appropriate service.
- Returns structured responses.

**Schema Layer**

- Defines request and response structures.
- Validates data types and constraints.
- Helps maintain consistent API contracts.

**Service Layer**

- Handles prediction and analytical operations.
- Communicates with model artifacts and the database.
- Separates business logic from HTTP request handling.

---

## Database and Network Intelligence

The network investigation module uses historical transaction information stored in SQLite.

Accounts are represented as nodes, while transactions between accounts form relationships.

### Network Representation

```mermaid
flowchart LR
    A["Account A"] -->|"Transaction"| B["Account B"]
    B -->|"Transaction"| C["Account C"]
    A -->|"Transaction"| D["Account D"]
    D -->|"Transaction"| C
```

### Network Investigation Process

1. A user submits an account identifier.
2. The backend retrieves related transaction records.
3. The network service aggregates account relationships.
4. The graph is constructed using account and transaction information.
5. The application displays connected accounts and relationship details.

### Relationship Colour Semantics

| Colour | Meaning |
|---|---|
| Blue | No fraud-labelled transactions in the relationship |
| Amber | Mixed relationship containing fraud-labelled and non-fraud-labelled transactions |
| Red | All transactions in the relationship are fraud-labelled |

Graph completeness depends on the transaction records retrieved and the selected pagination parameters.

A displayed graph should not automatically be interpreted as a complete financial network.

---

## Installation and Setup

### Prerequisites

Install the following before starting:

- Python 3.10 or a compatible version supported by the project dependencies.
- Conda or Python virtual environments.
- Git.
- A code editor such as Visual Studio Code.

### Step 1: Clone the Repository

```bash
git clone https://github.com/sarvajit1718/Fraudshield.git
cd Fraudshield
```

### Step 2: Create the Environment

Using Conda:

```bash
conda create -n fraudshield python=3.10 -y
conda activate fraudshield
```

### Step 3: Install Backend Dependencies

```bash
pip install -r backend/requirements.txt
```

### Step 4: Install Frontend Dependencies

Check the frontend requirements and install any dependencies not already included in the backend environment.

For Streamlit, if required:

```bash
pip install streamlit
```

### Step 5: Configure Environment Variables

Copy the example environment configuration:

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

Review the configuration before running the application.

Example:

```env
CORS_ORIGINS=http://127.0.0.1:8501,http://localhost:8501
BACKEND_URL=http://127.0.0.1:8000
```

Do not commit local secrets or private environment files.

### Step 6: Verify Model Artifacts

Ensure the trained model and required preprocessing artifacts are available in the locations expected by the backend.

The application requires its model artifacts to be present for prediction and anomaly functionality.

---

## Running the Application

FraudShield has two main processes:

1. FastAPI backend.
2. Streamlit frontend.

Run them in separate terminals.

### Terminal 1 — Start the Backend

Activate your environment and execute:

```bash
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Backend URL:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Terminal 2 — Start the Frontend

```bash
streamlit run frontend/app.py
```

Frontend URL:

```text
http://localhost:8501
```

### Application Startup Flow

```mermaid
sequenceDiagram
    participant U as User
    participant F as Streamlit
    participant A as FastAPI
    participant S as Backend Services
    participant D as Database / Models

    U->>F: Open FraudShield
    F->>A: Check backend availability
    A->>S: Process API request
    S->>D: Access model or transaction data
    D-->>S: Return required information
    S-->>A: Return analytical result
    A-->>F: JSON response
    F-->>U: Display result
```

---

## API Overview

The FastAPI backend exposes endpoints for application health and analytical operations.

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Basic backend health check |
| `/ready` | GET | Model and database readiness |
| `/predict` | POST | Transaction fraud prediction |
| `/explain` | POST | Prediction explanation |
| `/anomaly` | POST | Anomaly detection |
| `/network` | GET | Account network investigation |
| `/scan` | POST | CSV batch scanning |

The exact request and response schemas are defined in the backend API and schema modules.

### Example Health Check

```bash
curl http://127.0.0.1:8000/health
```

### Interactive API Documentation

FastAPI provides an interactive documentation interface:

```text
http://127.0.0.1:8000/docs
```

Use this interface to inspect available endpoints and test requests.

---

## Testing

FraudShield includes automated tests for its main analytical services and API integration.

The tests cover areas such as:

- Fraud prediction behaviour.
- SHAP explanation handling.
- Anomaly detection.
- Network relationship analysis.
- API request validation.
- Error handling and integration behaviour.

### Run Tests

From the project root:

```bash
pytest -v
```

### Previously Reported Test Results

```text
108 passed
4 warnings
```

These are the previously reported project test results; run the suite again after making changes to verify the current state.

---

## Configuration

FraudShield supports configuration through environment variables.

| Variable | Purpose |
|---|---|
| `BACKEND_URL` | Backend URL used by the frontend |
| `CORS_ORIGINS` | Allowed frontend origins |

Example:

```env
BACKEND_URL=http://127.0.0.1:8000
CORS_ORIGINS=http://127.0.0.1:8501,http://localhost:8501
```

---

## Limitations

FraudShield is an academic and demonstration-oriented fraud detection project.

The following limitations should be considered:

- The model is trained using the PaySim synthetic financial transaction dataset.
- Model performance on synthetic data does not guarantee equivalent performance on real financial transactions.
- Anomaly detection identifies unusual behaviour, not confirmed fraud.
- Network investigation depends on available transaction history and graph completeness.
- The system is not a replacement for human financial investigation.
- Authentication, authorization, and production-grade deployment capabilities are not currently established as complete features.

---

## Future Improvements

Potential improvements include:

- More advanced fraud detection models.
- Improved model evaluation and threshold analysis.
- Enhanced historical transaction intelligence.
- Investigation case management.
- Analyst notes and investigation history.
- More advanced network visualizations.
- Model monitoring and drift analysis.
- Improved deployment and reproducibility.

---

## Project Information

**Project:** FraudShield

**Category:** Artificial Intelligence / Machine Learning / Financial Fraud Detection

**Frontend:** Streamlit

**Backend:** FastAPI

**Primary Model:** Random Forest

**Anomaly Detection:** Isolation Forest

**Explainability:** SHAP

**Database:** SQLite
