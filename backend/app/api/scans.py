import csv
import io
import logging

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.app.services.prediction_service import predict_batch
from backend.app.services.anomaly_service import (
    detect_anomaly_batch,
    generate_historical_anomaly_features,
)


router = APIRouter(tags=["Batch Scanning"])

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
MAX_ROWS = 50_000
MAX_COLUMNS = 100

logger = logging.getLogger(__name__)


@router.post("/scan")
async def scan_csv(file: UploadFile = File(...)):
    """Upload a CSV and run batch fraud detection."""

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 20 MB upload limit."
        )

    try:
        # Inspect the original header before Pandas can rename duplicates.
        text_stream = io.StringIO(content.decode("utf-8-sig"))
        reader = csv.reader(text_stream)
        headers = next((row for row in reader if row and any(cell.strip() for cell in row)), None)

        if not headers:
            raise HTTPException(
                status_code=400,
                detail="CSV does not contain a header row."
            )

        headers = [header.strip() for header in headers]

        if len(headers) != len(set(headers)):
            raise HTTPException(
                status_code=400,
                detail="CSV contains duplicate column names."
            )
        if len(headers) > MAX_COLUMNS:
            raise HTTPException(
                status_code=400,
                detail=f"CSV exceeds the {MAX_COLUMNS}-column limit.",
            )

        # Read one extra row to detect files exceeding the limit.
        transactions = pd.read_csv(
            io.BytesIO(content),
            encoding="utf-8-sig",
            nrows=MAX_ROWS + 1
        )
        transactions.columns = [
            str(column).strip() for column in transactions.columns
        ]

    except HTTPException:
        raise
    except (UnicodeDecodeError, csv.Error):
        raise HTTPException(
            status_code=400,
            detail="Could not read the CSV. Please use a valid UTF-8 CSV file."
        )
    except pd.errors.EmptyDataError:
        raise HTTPException(
            status_code=400,
            detail="CSV does not contain transaction data."
        )
    except pd.errors.ParserError:
        raise HTTPException(
            status_code=400,
            detail="CSV format is invalid. Check the rows and delimiters."
        )
    except Exception as exc:
        logger.warning("Could not process uploaded CSV", exc_info=True)
        raise HTTPException(
            status_code=400,
            detail="Could not process CSV.",
        )

    if transactions.empty:
        raise HTTPException(
            status_code=400,
            detail="CSV does not contain any transaction rows."
        )

    if len(transactions) > MAX_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"CSV exceeds the {MAX_ROWS:,}-transaction limit."
        )

    try:
        results = predict_batch(transactions)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Batch fraud prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Fraud prediction failed. Check the backend logs."
        )

    fraud_count = int((results["prediction"] == "FRAUD").sum())
    total_count = len(results)

    if "nameDest" in transactions.columns:
        try:
            anomaly_rows = generate_historical_anomaly_features(transactions)
            anomaly_rows = detect_anomaly_batch(anomaly_rows)
            anomaly_rows = anomaly_rows.sort_values(
                "_inference_row_order",
                kind="stable",
            )
            anomaly_fields = [
                "anomaly_score",
                "is_anomaly",
                "anomaly_status",
                "anomaly_signal_type",
                "anomaly_threshold",
            ]
            for field in anomaly_fields:
                results[field] = anomaly_rows[field].to_numpy()
        except ValueError as exc:
            logger.warning("Batch anomaly features could not be generated")

    # Convert missing CSV values to JSON-compatible nulls.
    records = (
        results.astype(object)
        .where(pd.notna(results), None)
        .to_dict(orient="records")
    )

    return {
        "status": "completed",
        "filename": file.filename,
        "total_transactions": total_count,
        "fraud_count": fraud_count,
        "legitimate_count": total_count - fraud_count,
        "fraud_percentage": round(
            fraud_count / total_count * 100, 2
        ),
        "average_fraud_probability": round(
            float(results["fraud_probability"].mean()), 6
        ),
        "threshold": float(results["threshold"].iloc[0]),
        "results": records
    }

