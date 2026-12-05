"""
BANKING CAMPAIGN PREDICTION - FASTAPI + MYSQL BACKEND

The existing trained ML pipeline is loaded from models/best_model.pkl.
Bulk prediction batches and customer prediction results are stored in normalized MySQL tables
with SHA-256 customer deduplication, PR-curve optimal threshold (0.48), and full CRUD operations.
"""

from pathlib import Path
from typing import List, Optional, Union
from uuid import uuid4
import hashlib
import os
import joblib
import mysql.connector
import pandas as pd
from dotenv import load_dotenv
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ============================================================
# 1. PATHS, ENVIRONMENT VARIABLES & ML MODEL
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"

print("Looking for model at:", MODEL_PATH)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

print("Loading saved model pipeline...")
artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
model_name = artifact["model_name"]
feature_columns = artifact["feature_columns"]
OPTIMAL_THRESHOLD = round(float(artifact.get("optimal_threshold", 0.48)), 2)

print("ML Model Loaded Successfully!")
print("Selected Model:", model_name)
print("Optimal Classification Threshold:", OPTIMAL_THRESHOLD)

VALID_CALL_STATUSES = ("Pending", "Contacted", "Converted", "Not Interested")


# ============================================================
# 2. MYSQL CONNECTION, NORMALIZED SCHEMA & MIGRATION
# ============================================================


def get_db_connection():
    """Create a MySQL connection using values from the .env file."""
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE", "bankpredict_db"),
        connection_timeout=5,
    )


CREATE_BATCHES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS prediction_batches (
    batch_id CHAR(36) NOT NULL,
    batch_name VARCHAR(150) NOT NULL,
    total_customers INT NOT NULL DEFAULT 0,
    model_used VARCHAR(150) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (batch_id),
    INDEX idx_batch_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""


CREATE_HISTORY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    batch_id CHAR(36) NULL,
    request_type VARCHAR(10) NOT NULL,
    customer_index INT NULL,
    customer_hash CHAR(64) NULL,
    age INT NOT NULL,
    job VARCHAR(50) NOT NULL,
    marital VARCHAR(20) NOT NULL,
    education VARCHAR(30) NOT NULL,
    customer_default VARCHAR(10) NOT NULL,
    balance DECIMAL(15, 2) NOT NULL,
    housing VARCHAR(10) NOT NULL,
    loan VARCHAR(10) NOT NULL,
    contact VARCHAR(30) NOT NULL,
    day INT NOT NULL,
    month VARCHAR(15) NOT NULL,
    campaign INT NOT NULL,
    pdays INT NOT NULL,
    previous INT NOT NULL,
    poutcome VARCHAR(30) NOT NULL,
    predicted_subscription VARCHAR(5) NOT NULL,
    subscription_probability_pct DECIMAL(5, 2) NOT NULL,
    priority VARCHAR(10) NOT NULL,
    call_status VARCHAR(20) NOT NULL DEFAULT 'Pending',
    model_used VARCHAR(150) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_prediction_customer_hash (customer_hash),
    INDEX idx_prediction_created_at (created_at),
    INDEX idx_prediction_batch_id (batch_id),
    INDEX idx_prediction_call_status (call_status),
    CONSTRAINT fk_prediction_batch
        FOREIGN KEY (batch_id) REFERENCES prediction_batches(batch_id)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""


def compute_customer_hash(customer_dict):
    """Compute a deterministic SHA-256 fingerprint across all 15 normalized customer features."""
    canonical = "|".join([
        str(int(customer_dict["age"])),
        str(customer_dict["job"]).strip().lower(),
        str(customer_dict["marital"]).strip().lower(),
        str(customer_dict["education"]).strip().lower(),
        str(customer_dict["default"]).strip().lower(),
        f"{float(customer_dict['balance']):.2f}",
        str(customer_dict["housing"]).strip().lower(),
        str(customer_dict["loan"]).strip().lower(),
        str(customer_dict["contact"]).strip().lower(),
        str(int(customer_dict["day"])),
        str(customer_dict["month"]).strip().lower(),
        str(int(customer_dict["campaign"])),
        str(int(customer_dict["pdays"])),
        str(int(customer_dict["previous"])),
        str(customer_dict["poutcome"]).strip().lower(),
    ])
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _ensure_column_exists(cursor, db_name, table_name, column_name, alter_sql):
    cursor.execute(
        """
        SELECT COUNT(*)
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND COLUMN_NAME = %s
        """,
        (db_name, table_name, column_name),
    )
    if cursor.fetchone()[0] == 0:
        cursor.execute(alter_sql)


def _index_exists(cursor, db_name, table_name, index_name):
    cursor.execute(
        """
        SELECT COUNT(*)
        FROM INFORMATION_SCHEMA.STATISTICS
        WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND INDEX_NAME = %s
        """,
        (db_name, table_name, index_name),
    )
    return cursor.fetchone()[0] > 0


def _ensure_index_exists(cursor, db_name, table_name, index_name, alter_sql):
    if not _index_exists(cursor, db_name, table_name, index_name):
        cursor.execute(alter_sql)


def _ensure_foreign_key_exists(cursor, db_name, table_name, constraint_name, alter_sql):
    cursor.execute(
        """
        SELECT COUNT(*)
        FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS
        WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND CONSTRAINT_NAME = %s AND CONSTRAINT_TYPE = 'FOREIGN KEY'
        """,
        (db_name, table_name, constraint_name),
    )
    if cursor.fetchone()[0] == 0:
        cursor.execute(alter_sql)


def initialize_database():
    """Verify MySQL connectivity, create normalized tables, and migrate existing rows safely."""
    db_name = os.getenv("MYSQL_DATABASE", "bankpredict_db")
    connection = get_db_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(CREATE_BATCHES_TABLE_SQL)
        cursor.execute(CREATE_HISTORY_TABLE_SQL)

        # Safely upgrade pre-existing prediction_history tables without losing data.
        _ensure_column_exists(
            cursor,
            db_name,
            "prediction_history",
            "call_status",
            "ALTER TABLE prediction_history ADD COLUMN call_status VARCHAR(20) NOT NULL DEFAULT 'Pending' AFTER priority",
        )
        _ensure_column_exists(
            cursor,
            db_name,
            "prediction_history",
            "customer_hash",
            "ALTER TABLE prediction_history ADD COLUMN customer_hash CHAR(64) NULL AFTER customer_index",
        )
        _ensure_index_exists(
            cursor,
            db_name,
            "prediction_history",
            "idx_prediction_call_status",
            "ALTER TABLE prediction_history ADD INDEX idx_prediction_call_status (call_status)",
        )

        # Backfill SHA-256 customer_hash only if any existing rows have NULL hash.
        cursor.execute("SELECT COUNT(*) FROM prediction_history WHERE customer_hash IS NULL")
        if cursor.fetchone()[0] > 0:
            cursor.execute(
                """
                UPDATE prediction_history
                SET customer_hash = SHA2(
                    CONCAT_WS('|',
                        age,
                        LOWER(TRIM(job)),
                        LOWER(TRIM(marital)),
                        LOWER(TRIM(education)),
                        LOWER(TRIM(customer_default)),
                        CAST(balance AS DECIMAL(15, 2)),
                        LOWER(TRIM(housing)),
                        LOWER(TRIM(loan)),
                        LOWER(TRIM(contact)),
                        day,
                        LOWER(TRIM(month)),
                        campaign,
                        pdays,
                        previous,
                        LOWER(TRIM(poutcome))
                    ),
                    256
                )
                WHERE customer_hash IS NULL
                """
            )

        # Before enforcing UNIQUE constraint, remove older duplicate hashes quickly by Primary Key.
        if not _index_exists(cursor, db_name, "prediction_history", "uq_prediction_customer_hash"):
            cursor.execute("SELECT id, customer_hash FROM prediction_history ORDER BY id DESC")
            seen_hashes = set()
            duplicate_ids = []
            for row_id, c_hash in cursor.fetchall():
                if c_hash in seen_hashes:
                    duplicate_ids.append(row_id)
                else:
                    seen_hashes.add(c_hash)

            for idx in range(0, len(duplicate_ids), 500):
                chunk = duplicate_ids[idx:idx + 500]
                placeholders = ", ".join(["%s"] * len(chunk))
                cursor.execute(
                    f"DELETE FROM prediction_history WHERE id IN ({placeholders})",
                    tuple(chunk),
                )

            cursor.execute(
                "ALTER TABLE prediction_history ADD UNIQUE KEY uq_prediction_customer_hash (customer_hash)"
            )

        # Backfill parent rows in prediction_batches for any existing batch_id values.
        cursor.execute(
            """
            INSERT IGNORE INTO prediction_batches (batch_id, batch_name, total_customers, model_used, created_at)
            SELECT
                batch_id,
                CONCAT('Batch ', LEFT(batch_id, 8)),
                COUNT(*),
                MAX(model_used),
                MIN(created_at)
            FROM prediction_history
            WHERE batch_id IS NOT NULL
            GROUP BY batch_id
            """
        )

        _ensure_foreign_key_exists(
            cursor,
            db_name,
            "prediction_history",
            "fk_prediction_batch",
            "ALTER TABLE prediction_history ADD CONSTRAINT fk_prediction_batch FOREIGN KEY (batch_id) REFERENCES prediction_batches(batch_id) ON DELETE CASCADE",
        )

        connection.commit()
        cursor.close()
    finally:
        connection.close()


INSERT_BATCH_SQL = """
INSERT INTO prediction_batches (batch_id, batch_name, total_customers, model_used)
VALUES (%s, %s, %s, %s)
"""


INSERT_PREDICTION_SQL = """
INSERT INTO prediction_history (
    batch_id, request_type, customer_index, customer_hash,
    age, job, marital, education, customer_default, balance,
    housing, loan, contact, day, month, campaign, pdays,
    previous, poutcome,
    predicted_subscription, subscription_probability_pct,
    priority, call_status, model_used
) VALUES (
    %s, %s, %s, %s,
    %s, %s, %s, %s, %s, %s,
    %s, %s, %s, %s, %s, %s, %s,
    %s, %s,
    %s, %s,
    %s, %s, %s
)
"""


def _fetch_existing_hashes(cursor, hashes):
    """Fetch any customer_hash values already stored in prediction_history."""
    existing = set()
    chunk_size = 500
    for idx in range(0, len(hashes), chunk_size):
        chunk = hashes[idx:idx + chunk_size]
        placeholders = ", ".join(["%s"] * len(chunk))
        cursor.execute(
            f"SELECT customer_hash FROM prediction_history WHERE customer_hash IN ({placeholders})",
            tuple(chunk),
        )
        for row in cursor.fetchall():
            existing.add(row[0])
    return existing


def save_batch_predictions(batch_id, batch_name, records):
    """Save non-duplicate prediction rows and parent batch in one atomic MySQL transaction."""
    if not records:
        return 0, 0

    deduped_records = []
    seen_in_batch = set()
    in_batch_duplicates = 0

    for record in records:
        c_hash = record["customer_hash"]
        if c_hash in seen_in_batch:
            in_batch_duplicates += 1
            continue
        seen_in_batch.add(c_hash)
        deduped_records.append(record)

    connection = get_db_connection()
    try:
        cursor = connection.cursor()
        existing_hashes = _fetch_existing_hashes(cursor, list(seen_in_batch))

        new_records = [r for r in deduped_records if r["customer_hash"] not in existing_hashes]
        db_duplicates = len(deduped_records) - len(new_records)
        skipped_duplicates = in_batch_duplicates + db_duplicates

        if not new_records:
            connection.commit()
            return 0, skipped_duplicates

        values = []
        for record in new_records:
            customer = record["customer"]
            result = record["result"]
            values.append((
                batch_id,
                record["request_type"],
                record.get("customer_index"),
                record["customer_hash"],
                customer["age"],
                customer["job"],
                customer["marital"],
                customer["education"],
                customer["default"],
                customer["balance"],
                customer["housing"],
                customer["loan"],
                customer["contact"],
                customer["day"],
                customer["month"],
                customer["campaign"],
                customer["pdays"],
                customer["previous"],
                customer["poutcome"],
                result["predicted_subscription"],
                result["subscription_probability_pct"],
                result["priority"],
                result["call_status"],
                result["model_used"],
            ))

        cursor.execute(INSERT_BATCH_SQL, (batch_id, batch_name, len(new_records), model_name))
        cursor.executemany(INSERT_PREDICTION_SQL, values)
        connection.commit()
        return cursor.rowcount, skipped_duplicates
    except mysql.connector.Error:
        connection.rollback()
        raise
    finally:
        try:
            cursor.close()
        except (UnboundLocalError, mysql.connector.Error):
            pass
        connection.close()


# ============================================================
# 3. INITIALIZE FASTAPI APP & CORS
# ============================================================

app = FastAPI(
    title="Banking Campaign Response Prediction API",
    description="Predict term-deposit subscription and manage normalized prediction batches in MySQL.",
    version="3.1.0",
)

app.add_middleware(
    CORSMiddleware,
        allow_origins=[
        "https://bankpredict-1.onrender.com",
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    """Stop startup with a clear message if MySQL is not configured/reachable."""
    try:
        initialize_database()
        print("MySQL connected. prediction_batches and prediction_history tables are ready.")
    except mysql.connector.Error as exc:
        raise RuntimeError(
            "Could not connect to MySQL. Check that MySQL Server is running, "
            "the bankpredict_db database exists, and the .env credentials are correct. "
            f"MySQL error: {exc}"
        ) from exc


# ============================================================
# 4. INPUT & CRUD SCHEMAS
# ============================================================

class CustomerData(BaseModel):
    age: int = Field(..., example=35)
    job: str = Field(..., example="technician")
    marital: str = Field(..., example="married")
    education: str = Field(..., example="tertiary")
    default: str = Field(..., example="no")
    balance: float = Field(..., example=1350.0)
    housing: str = Field(..., example="yes")
    loan: str = Field(..., example="no")
    contact: str = Field(..., example="cellular")
    day: int = Field(..., example=15)
    month: str = Field(..., example="may")
    campaign: int = Field(..., example=1)
    pdays: int = Field(..., example=-1)
    previous: int = Field(..., example=0)
    poutcome: str = Field(..., example="unknown")


class BatchPredictionRequest(BaseModel):
    batch_name: Optional[str] = Field(default=None, max_length=150, example="november_campaign.csv")
    threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95, example=0.48)
    customers: List[CustomerData]


class CallStatusUpdate(BaseModel):
    call_status: str = Field(..., example="Contacted")


def model_to_dict(item: BaseModel):
    """Support both Pydantic v2 and v1."""
    if hasattr(item, "model_dump"):
        return item.model_dump()
    return item.dict()


# ============================================================
# 5. COMMON PREDICTION FUNCTION
# ============================================================

def calculate_prediction(probability, threshold=OPTIMAL_THRESHOLD):
    prob = float(probability)
    probability_pct = round(prob * 100, 2)
    prediction = "Yes" if prob >= threshold else "No"

    if prob >= threshold:
        priority = "High"
    elif probability_pct >= 25:
        priority = "Medium"
    else:
        priority = "Low"

    return {
        "predicted_subscription": prediction,
        "subscription_probability_pct": probability_pct,
        "priority": priority,
        "call_status": "Pending",
        "model_used": model_name,
    }


# ============================================================
# 6. HEALTH CHECK ENDPOINTS
# ============================================================

@app.get("/")
def home():
    return {
        "status": "online",
        "model_loaded": model_name,
        "optimal_threshold": OPTIMAL_THRESHOLD,
        "database": "MySQL",
        "message": "Banking Campaign Prediction API is running!",
        "documentation": "/docs",
        "prediction_history": "/predictions",
        "prediction_summary": "/predictions/summary",
        "batches": "/batches",
    }


@app.get("/db-health")
def database_health():
    connection = None
    try:
        connection = get_db_connection()
        connection.ping(reconnect=False, attempts=1, delay=0)
        return {"database": "MySQL", "status": "connected"}
    except mysql.connector.Error as exc:
        raise HTTPException(status_code=503, detail=f"MySQL connection failed: {exc}")
    finally:
        if connection is not None and connection.is_connected():
            connection.close()


# ============================================================
# 7. CREATE - BULK CUSTOMER PREDICTION + MYSQL SAVE
# ============================================================

@app.post("/predict-batch")
def predict_batch(
    payload: Union[BatchPredictionRequest, List[CustomerData]] = Body(...),
    batch_name: Optional[str] = Query(default=None, max_length=150),
    threshold: Optional[float] = Query(default=None, ge=0.05, le=0.95),
):
    query_batch_name = batch_name if isinstance(batch_name, str) else None
    query_threshold = threshold if isinstance(threshold, (int, float)) else None

    if isinstance(payload, list):
        customers = payload
        resolved_batch_name = (query_batch_name or "").strip()
        resolved_threshold = OPTIMAL_THRESHOLD if query_threshold is None else round(float(query_threshold), 2)
    else:
        customers = payload.customers
        resolved_batch_name = (payload.batch_name or query_batch_name or "").strip()
        raw_t = payload.threshold if payload.threshold is not None else query_threshold
        resolved_threshold = OPTIMAL_THRESHOLD if raw_t is None else round(float(raw_t), 2)

    if not customers:
        raise HTTPException(status_code=400, detail="No customer records provided.")

    batch_id = str(uuid4())
    if not resolved_batch_name:
        resolved_batch_name = f"Batch {batch_id[:8]}"
    resolved_batch_name = resolved_batch_name[:150]

    try:
        data_list = [model_to_dict(customer) for customer in customers]
        input_df = pd.DataFrame(data_list)
        input_df = input_df[feature_columns]
        probabilities = model.predict_proba(input_df)[:, 1]

        ranked_customers = []
        records_to_save = []

        for index, (customer_dict, probability) in enumerate(zip(data_list, probabilities), start=1):
            result = calculate_prediction(probability, threshold=resolved_threshold)
            c_hash = compute_customer_hash(customer_dict)
            ranked_customers.append({
                "customer_index": index,
                **result,
            })
            records_to_save.append({
                "customer": customer_dict,
                "customer_hash": c_hash,
                "result": result,
                "request_type": "batch",
                "customer_index": index,
            })

        # Save only non-duplicate customer rows and parent batch in one atomic transaction.
        saved_records, skipped_duplicates = save_batch_predictions(
            batch_id, resolved_batch_name, records_to_save
        )

        # Rank customers by predicted subscription probability.
        ranked_customers.sort(
            key=lambda item: item["subscription_probability_pct"],
            reverse=True,
        )

        if saved_records == 0 and skipped_duplicates > 0:
            msg = f"All {skipped_duplicates} customer record(s) already exist in MySQL; duplicates were prevented."
        elif skipped_duplicates > 0:
            msg = f"Saved {saved_records} new record(s) to MySQL and skipped {skipped_duplicates} duplicate record(s)."
        else:
            msg = "Bulk prediction completed and all records were saved to MySQL successfully."

        return {
            "batch_id": batch_id if saved_records > 0 else None,
            "batch_name": resolved_batch_name,
            "threshold_used": resolved_threshold,
            "optimal_threshold": OPTIMAL_THRESHOLD,
            "total_customers": len(ranked_customers),
            "saved_to_database": True,
            "saved_records": saved_records,
            "skipped_duplicates": skipped_duplicates,
            "ranked_customers": ranked_customers,
            "message": msg,
        }

    except mysql.connector.Error as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Bulk predictions were calculated, but MySQL could not save them: {exc}",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {exc}")


# ============================================================
# 8. READ - SUMMARY, HISTORY & BATCHES
# ============================================================

@app.get("/predictions/summary")
def get_prediction_summary():
    """Return aggregate counts across all saved predictions and batches in MySQL."""
    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT
                COUNT(*) AS total_predictions,
                COALESCE(SUM(CASE WHEN predicted_subscription = 'Yes' THEN 1 ELSE 0 END), 0) AS predicted_yes,
                COALESCE(SUM(CASE WHEN predicted_subscription = 'No' THEN 1 ELSE 0 END), 0) AS predicted_no,
                COALESCE(SUM(CASE WHEN priority = 'High' THEN 1 ELSE 0 END), 0) AS high_priority_count,
                COALESCE(SUM(CASE WHEN call_status = 'Pending' THEN 1 ELSE 0 END), 0) AS pending_calls,
                COALESCE(SUM(CASE WHEN call_status = 'Contacted' THEN 1 ELSE 0 END), 0) AS contacted_calls,
                COALESCE(SUM(CASE WHEN call_status = 'Converted' THEN 1 ELSE 0 END), 0) AS converted_calls,
                COALESCE(SUM(CASE WHEN call_status = 'Not Interested' THEN 1 ELSE 0 END), 0) AS not_interested_calls,
                MAX(created_at) AS latest_created_at
            FROM prediction_history
            """
        )
        row = cursor.fetchone() or {}

        cursor.execute("SELECT COUNT(*) AS total_batches FROM prediction_batches")
        batch_row = cursor.fetchone() or {}

        return {
            "total_predictions": int(row.get("total_predictions") or 0),
            "predicted_yes": int(row.get("predicted_yes") or 0),
            "predicted_no": int(row.get("predicted_no") or 0),
            "high_priority": int(row.get("high_priority_count") or 0),
            "pending_calls": int(row.get("pending_calls") or 0),
            "contacted_calls": int(row.get("contacted_calls") or 0),
            "converted_calls": int(row.get("converted_calls") or 0),
            "not_interested_calls": int(row.get("not_interested_calls") or 0),
            "total_batches": int(batch_row.get("total_batches") or 0),
            "latest_created_at": row.get("latest_created_at"),
        }
    except mysql.connector.Error as exc:
        raise HTTPException(status_code=503, detail=f"Could not read MySQL summary: {exc}")
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


@app.get("/batches")
def get_batches():
    """List saved prediction batches with aggregated customer/outcome counts."""
    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT
                pb.batch_id,
                pb.batch_name,
                pb.total_customers,
                pb.model_used,
                pb.created_at,
                COUNT(ph.id) AS stored_records,
                COALESCE(SUM(CASE WHEN ph.predicted_subscription = 'Yes' THEN 1 ELSE 0 END), 0) AS predicted_yes,
                COALESCE(SUM(CASE WHEN ph.call_status = 'Converted' THEN 1 ELSE 0 END), 0) AS converted_calls
            FROM prediction_batches pb
            LEFT JOIN prediction_history ph ON pb.batch_id = ph.batch_id
            GROUP BY pb.batch_id, pb.batch_name, pb.total_customers, pb.model_used, pb.created_at
            ORDER BY pb.created_at DESC
            """
        )
        rows = cursor.fetchall()
        for row in rows:
            row["total_customers"] = int(row.get("total_customers") or 0)
            row["stored_records"] = int(row.get("stored_records") or 0)
            row["predicted_yes"] = int(row.get("predicted_yes") or 0)
            row["converted_calls"] = int(row.get("converted_calls") or 0)
        return {"count": len(rows), "batches": rows}
    except mysql.connector.Error as exc:
        raise HTTPException(status_code=503, detail=f"Could not read MySQL batches: {exc}")
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


@app.get("/predictions")
def get_prediction_history(
    limit: int = Query(default=50, ge=1, le=100000),
    offset: int = Query(default=0, ge=0),
    all: bool = Query(default=False),
    predicted_subscription: Optional[str] = Query(default=None),
    call_status: Optional[str] = Query(default=None),
    batch_id: Optional[str] = Query(default=None),
):
    """Return saved predictions joined with batch metadata; newest records appear first."""
    if predicted_subscription is not None and predicted_subscription not in ("Yes", "No"):
        raise HTTPException(
            status_code=400,
            detail="predicted_subscription must be 'Yes' or 'No'.",
        )
    if call_status is not None and call_status not in VALID_CALL_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"call_status must be one of: {', '.join(VALID_CALL_STATUSES)}.",
        )

    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)

        conditions = []
        params = []
        if predicted_subscription is not None:
            conditions.append("ph.predicted_subscription = %s")
            params.append(predicted_subscription)
        if call_status is not None:
            conditions.append("ph.call_status = %s")
            params.append(call_status)
        if batch_id:
            conditions.append("ph.batch_id = %s")
            params.append(batch_id)

        where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""

        cursor.execute(
            f"SELECT COUNT(*) AS total FROM prediction_history ph{where_clause}",
            tuple(params),
        )
        total = int((cursor.fetchone() or {}).get("total") or 0)

        base_select = (
            "SELECT ph.*, pb.batch_name "
            "FROM prediction_history ph "
            "LEFT JOIN prediction_batches pb ON ph.batch_id = pb.batch_id"
        )

        if all:
            cursor.execute(
                f"{base_select}{where_clause} ORDER BY ph.id DESC",
                tuple(params),
            )
            effective_limit = total
            effective_offset = 0
        else:
            cursor.execute(
                f"{base_select}{where_clause} ORDER BY ph.id DESC LIMIT %s OFFSET %s",
                (*params, limit, offset),
            )
            effective_limit = limit
            effective_offset = offset

        rows = cursor.fetchall()
        return {
            "limit": effective_limit,
            "offset": effective_offset,
            "total": total,
            "count": len(rows),
            "records": rows,
        }
    except mysql.connector.Error as exc:
        raise HTTPException(status_code=503, detail=f"Could not read MySQL history: {exc}")
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


# ============================================================
# 9. UPDATE - CALL OUTCOME STATUS
# ============================================================

@app.patch("/predictions/{prediction_id}")
def update_prediction_call_status(prediction_id: int, payload: CallStatusUpdate):
    """Update a customer's follow-up call status in MySQL."""
    status = payload.call_status.strip()
    if status not in VALID_CALL_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"call_status must be one of: {', '.join(VALID_CALL_STATUSES)}.",
        )

    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            "UPDATE prediction_history SET call_status = %s WHERE id = %s",
            (status, prediction_id),
        )
        if cursor.rowcount == 0:
            connection.rollback()
            raise HTTPException(status_code=404, detail=f"Prediction record {prediction_id} not found.")
        connection.commit()

        cursor.execute(
            """
            SELECT ph.*, pb.batch_name
            FROM prediction_history ph
            LEFT JOIN prediction_batches pb ON ph.batch_id = pb.batch_id
            WHERE ph.id = %s
            """,
            (prediction_id,),
        )
        updated_row = cursor.fetchone()
        return {
            "updated": True,
            "record": updated_row,
            "message": f"Record {prediction_id} call status updated to '{status}'.",
        }
    except mysql.connector.Error as exc:
        if connection is not None:
            connection.rollback()
        raise HTTPException(status_code=503, detail=f"Could not update record in MySQL: {exc}")
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


# ============================================================
# 10. DELETE - SINGLE PREDICTION OR ENTIRE BATCH
# ============================================================

@app.delete("/predictions/{prediction_id}")
def delete_prediction_record(prediction_id: int):
    """Delete a single prediction record and keep its parent batch count synced."""
    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            "SELECT id, batch_id FROM prediction_history WHERE id = %s",
            (prediction_id,),
        )
        existing = cursor.fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail=f"Prediction record {prediction_id} not found.")

        cursor.execute("DELETE FROM prediction_history WHERE id = %s", (prediction_id,))
        batch_id = existing.get("batch_id")
        if batch_id:
            cursor.execute(
                "SELECT COUNT(*) AS remaining FROM prediction_history WHERE batch_id = %s",
                (batch_id,),
            )
            remaining = int((cursor.fetchone() or {}).get("remaining") or 0)
            if remaining == 0:
                cursor.execute("DELETE FROM prediction_batches WHERE batch_id = %s", (batch_id,))
            else:
                cursor.execute(
                    "UPDATE prediction_batches SET total_customers = %s WHERE batch_id = %s",
                    (remaining, batch_id),
                )

        connection.commit()
        return {
            "deleted": True,
            "deleted_id": prediction_id,
            "message": f"Prediction record {prediction_id} deleted from MySQL.",
        }
    except mysql.connector.Error as exc:
        if connection is not None:
            connection.rollback()
        raise HTTPException(status_code=503, detail=f"Could not delete record from MySQL: {exc}")
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


@app.delete("/batches/{batch_id}")
def delete_prediction_batch(batch_id: str):
    """Delete a prediction batch; foreign key ON DELETE CASCADE removes child predictions."""
    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            "SELECT batch_id, batch_name FROM prediction_batches WHERE batch_id = %s",
            (batch_id,),
        )
        batch = cursor.fetchone()
        if not batch:
            raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")

        cursor.execute(
            "SELECT COUNT(*) AS child_count FROM prediction_history WHERE batch_id = %s",
            (batch_id,),
        )
        deleted_predictions = int((cursor.fetchone() or {}).get("child_count") or 0)

        cursor.execute("DELETE FROM prediction_batches WHERE batch_id = %s", (batch_id,))
        connection.commit()

        return {
            "deleted": True,
            "batch_id": batch_id,
            "batch_name": batch["batch_name"],
            "deleted_predictions": deleted_predictions,
            "message": f"Batch '{batch['batch_name']}' and {deleted_predictions} prediction(s) deleted.",
        }
    except mysql.connector.Error as exc:
        if connection is not None:
            connection.rollback()
        raise HTTPException(status_code=503, detail=f"Could not delete batch from MySQL: {exc}")
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()