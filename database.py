from contextlib import closing
import os
import sqlite3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "predictions.db")
DB_PATH = os.environ.get("DB_PATH", "").strip() or DEFAULT_DB_PATH


def _ensure_db_directory():
    """Ensure the parent directory for DB_PATH exists before opening SQLite."""
    db_dir = os.path.dirname(os.path.abspath(DB_PATH))
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)


def _get_connection(row_factory=None):
    """Open a SQLite connection to the resolved predictions database path."""
    _ensure_db_directory()
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    if row_factory is not None:
        conn.row_factory = row_factory
    return conn


def init_db():
    """Initialize the history table if it does not already exist."""
    with closing(_get_connection()) as conn:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT,
                    prediction TEXT,
                    confidence REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)


def save_prediction(filename, prediction, confidence):
    """Persist a prediction entry to the history table."""
    with closing(_get_connection()) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO history
                (filename, prediction, confidence)
                VALUES (?, ?, ?)
                """,
                (filename, prediction, confidence),
            )


def normalize_prediction_filter(prediction_filter):
    """Map UI or query prediction filter values to stored prediction labels."""
    value = (prediction_filter or "").strip().lower()
    mapping = {
        "legal": "Legal Document",
        "legal document": "Legal Document",
        "non-legal": "Non-Legal Document",
        "non-legal document": "Non-Legal Document",
    }
    return mapping.get(value)


def get_history(search_query=None, prediction_filter=None):
    """Fetch prediction records filtered by optional search text and prediction label."""
    conditions = []
    params = []

    query_text = (search_query or "").strip()
    if query_text:
        escaped_query = (
            query_text.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        like_pattern = f"%{escaped_query}%"
        conditions.append(
            "(filename LIKE ? ESCAPE '\\' "
            "OR prediction LIKE ? ESCAPE '\\' "
            "OR created_at LIKE ? ESCAPE '\\' "
            "OR CAST(id AS TEXT) LIKE ? ESCAPE '\\')"
        )
        params.extend([like_pattern, like_pattern, like_pattern, like_pattern])

    mapped_prediction = normalize_prediction_filter(prediction_filter)
    if mapped_prediction:
        conditions.append("prediction = ?")
        params.append(mapped_prediction)

    sql = "SELECT * FROM history"
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += " ORDER BY created_at DESC, id DESC"

    with closing(_get_connection(row_factory=sqlite3.Row)) as conn:
        cursor = conn.execute(sql, params)
        return cursor.fetchall()


def delete_prediction(prediction_id):
    """Delete a single prediction record by its ID."""
    with closing(_get_connection()) as conn:
        with conn:
            conn.execute(
                "DELETE FROM history WHERE id = ?",
                (prediction_id,),
            )


def clear_history():
    """Remove all prediction records from the history table."""
    with closing(_get_connection()) as conn:
        with conn:
            conn.execute("DELETE FROM history")


def get_prediction_stats():
    """Return total, legal, non-legal counts and percentages from history."""
    with closing(_get_connection()) as conn:
        row = conn.execute("""
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN prediction = 'Legal Document' THEN 1 ELSE 0 END), 0) AS legal,
                COALESCE(SUM(CASE WHEN prediction = 'Non-Legal Document' THEN 1 ELSE 0 END), 0) AS non_legal
            FROM history
        """).fetchone()

    total = row[0] if row else 0
    legal = row[1] if row else 0
    non_legal = row[2] if row else 0

    if total > 0:
        legal_pct = round((legal / total) * 100, 1)
        non_legal_pct = round((non_legal / total) * 100, 1)
    else:
        legal_pct = 0.0
        non_legal_pct = 0.0

    return {
        "total": total,
        "legal": legal,
        "non_legal": non_legal,
        "legal_pct": legal_pct,
        "non_legal_pct": non_legal_pct,
    }

