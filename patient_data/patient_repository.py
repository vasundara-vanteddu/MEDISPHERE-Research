import json
import os
import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).parent / "patients.db"


def _active_db_path() -> Path:
    env_path = os.getenv("MEDISPHERE_PATIENTS_DB", "").strip()
    return Path(env_path) if env_path else DB_PATH


def get_all_patients():
    db_path = _active_db_path()
    if not db_path.exists():
        return []

    conn = None
    try:
        conn = sqlite3.connect(db_path)
        rows = conn.execute(
            "SELECT id, age, conditions FROM patients ORDER BY id"
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        if conn is not None:
            conn.close()

    return [
        {
            "id": row[0],
            "age": row[1],
            "conditions": json.loads(row[2]),
        }
        for row in rows
    ]


def search_patients(query: str = ""):
    patients = get_all_patients()

    query = query.strip().lower()

    if not query:
        return patients

    return [
        patient
        for patient in patients
        if query in patient["id"].lower()
        or query in str(patient["age"])
        or any(
            query in condition.lower()
            for condition in patient["conditions"]
        )
    ]


def get_patient(patient_id: str):
    db_path = _active_db_path()
    if not db_path.exists():
        return None

    conn = None
    try:
        conn = sqlite3.connect(db_path)
        row = conn.execute(
            "SELECT id, age, conditions FROM patients WHERE id = ?",
            (patient_id,),
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    finally:
        if conn is not None:
            conn.close()

    if row is None:
        return None

    return {
        "id": row[0],
        "age": row[1],
        "conditions": json.loads(row[2]),
    }
