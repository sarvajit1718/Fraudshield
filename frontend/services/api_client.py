import os
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 15
SCAN_TIMEOUT = 120


class APIError(Exception):
    """Raised when the API request fails."""


def _request(method: str, endpoint: str, **kwargs: Any) -> Any:
    url = f"{BASE_URL}{endpoint}"
    request_timeout = kwargs.pop("timeout", TIMEOUT)

    try:
        response = requests.request(
            method=method,
            url=url,
            timeout=request_timeout,
            **kwargs,
        )
        response.raise_for_status()

    except requests.exceptions.Timeout as exc:
        raise APIError("Backend request timed out.") from exc
    except requests.exceptions.ConnectionError as exc:
        raise APIError(
            "Cannot connect to FraudShield API. Check whether the backend is running."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        try:
            detail = response.json().get("detail", response.text)
        except (ValueError, AttributeError):
            detail = response.text or "Unknown backend error"

        raise APIError(f"API error ({response.status_code}): {detail}") from exc
    except requests.exceptions.RequestException as exc:
        raise APIError(f"Request failed: {exc}") from exc

    try:
        return response.json()
    except ValueError as exc:
        raise APIError("Backend returned an invalid JSON response.") from exc


def check_health() -> bool:
    try:
        result = _request("GET", "/health")
        return result.get("status") == "healthy"
    except APIError:
        return False


def predict_fraud(transaction: dict) -> dict:
    return _request("POST", "/predict", json=transaction)


def scan_csv(uploaded_file) -> dict:
    return _request(
        "POST",
        "/scan",
        files={
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                "text/csv",
            )
        },
        timeout=SCAN_TIMEOUT,
    )
def scan_anomalies(uploaded_file) -> dict:
    return scan_csv(uploaded_file)


def explain_transaction(transaction: dict) -> dict:
    return _request("POST", "/explain", json=transaction)


def detect_anomaly(transaction: dict) -> dict:
    return _request("POST", "/anomaly", json=transaction)


def get_network(account_id: str, limit: int = 50, offset: int = 0) -> dict:
    return _request(
        "GET",
        f"/network/{account_id}",
        params={"limit": limit, "offset": offset},
    )
