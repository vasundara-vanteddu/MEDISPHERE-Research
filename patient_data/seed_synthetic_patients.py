"""
Deterministic synthetic patient SQLite initializer for MEDISPHERE DEMO mode.

Generates a local SQLite database (`patient_data/patients.db`, gitignored) with
three fictional patient records matching the frontend mock contract.
"""

import argparse
import json
import os
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "patients.db"

SYNTHETIC_DEMO_PATIENTS: Tuple[Dict[str, object], ...] = (
    {
        "id": "MRG-1042",
        "age": 67,
        "conditions": [
            "Type 2 diabetes",
            "Hypertension",
            "Chronic kidney disease, stage 3a",
        ],
    },
    {
        "id": "MRG-2087",
        "age": 54,
        "conditions": [
            "Atrial fibrillation",
            "Hyperlipidemia",
        ],
    },
    {
        "id": "MRG-3119",
        "age": 72,
        "conditions": [
            "Heart failure with preserved ejection fraction",
            "Chronic kidney disease, stage 2",
        ],
    },
)


def resolve_patients_db_path(db_path: Optional[Path] = None) -> Path:
    """Resolve SQLite target path from explicit argument, env override, or default."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("MEDISPHERE_PATIENTS_DB", "").strip()
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


def seed_synthetic_patients(
    db_path: Optional[Path] = None,
    *,
    overwrite: bool = False,
) -> Path:
    """
    Create the local synthetic patient SQLite table and seed 3 deterministic records.

    Idempotent when `overwrite=False`; `overwrite=True` updates existing IDs back to
    the deterministic seed values.
    """
    target = resolve_patients_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    stmt = (
        "INSERT OR REPLACE INTO patients (id, age, conditions) VALUES (?, ?, ?)"
        if overwrite
        else "INSERT OR IGNORE INTO patients (id, age, conditions) VALUES (?, ?, ?)"
    )

    with sqlite3.connect(target) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS patients (
                id TEXT PRIMARY KEY,
                age INTEGER NOT NULL,
                conditions TEXT NOT NULL
            )
            """
        )
        for patient in SYNTHETIC_DEMO_PATIENTS:
            conn.execute(
                stmt,
                (
                    str(patient["id"]),
                    int(patient["age"]),  # type: ignore[arg-type]
                    json.dumps(list(patient["conditions"])),  # type: ignore[arg-type]
                ),
            )
        conn.commit()
    conn.close()
    return target


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed deterministic synthetic demo patients into local SQLite."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional SQLite output path (defaults to MEDISPHERE_PATIENTS_DB or patient_data/patients.db).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reset existing synthetic patient IDs to seed values.",
    )
    args = parser.parse_args(argv)
    seeded_path = seed_synthetic_patients(args.db, overwrite=args.overwrite)
    print(f"Seeded {len(SYNTHETIC_DEMO_PATIENTS)} synthetic demo patients into {seeded_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
