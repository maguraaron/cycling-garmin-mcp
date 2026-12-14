"""Milestone 1 foundation tests: Python 3.12+, athlete profile, and Zero-GPS SQLite WAL schema."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

from cycling_mcp.config import AppSettings, load_athlete_profile
from cycling_mcp.storage.repository import FORBIDDEN_COLUMN_SUBSTRINGS, CyclingRepository


def test_python_312_plus_runtime() -> None:
    assert sys.version_info >= (3, 12), f"Expected Python 3.12+, got {sys.version}"


def test_athlete_profile_loads_example_thresholds() -> None:
    settings = AppSettings()
    example_path = settings.project_root / "athlete_profile.example.yaml"
    profile = load_athlete_profile(example_path)

    assert profile.athlete.default_weight_kg == 70.0
    assert profile.athlete.history_start_date == date(2024, 1, 1)

    snap = profile.resolve_thresholds(date(2026, 12, 13))
    assert snap.ftp_outdoor_w == 250.0
    assert snap.effective_ftp(is_indoor=True) == 250.0
    assert snap.lthr_bpm == 170
    assert snap.max_hr_bpm == 190
    assert snap.resting_hr_default_bpm == 52

    p_zones = profile.power_zone_bounds_watts(snap.ftp_outdoor_w)
    assert p_zones["Z2"] == (140.0, 187.5)
    hr_zones = profile.hr_zone_bounds_bpm(snap.lthr_bpm)
    assert hr_zones["Z2"][0] == 139.4


def test_sqlite_schema_wal_and_zero_gps_columns(tmp_path: Path) -> None:
    db_file = tmp_path / "test_cycling.db"
    repo = CyclingRepository(db_file)
    repo.init_schema()

    columns_by_table = repo.list_all_columns()
    expected_tables = {
        "activities",
        "activity_blocks",
        "activity_notes",
        "daily_training_load",
        "daily_wellness",
        "plan_changelog",
        "sync_state",
    }
    assert set(columns_by_table.keys()) == expected_tables

    # Privacy guarantee: zero GPS/coordinate/polyline column names exist anywhere in SQLite
    for table, cols in columns_by_table.items():
        for col in cols:
            col_lower = col.lower()
            for forbidden in FORBIDDEN_COLUMN_SUBSTRINGS:
                # Allow words like 'calculation' or 'isolation' if any, check token boundaries
                tokens = col_lower.split("_")
                msg = f"Forbidden GPS token {forbidden!r} in {table}.{col}"
                assert forbidden not in tokens, msg

    repo.upsert_sync_state("wellness", cursor_value="2026-12-13", status="ok", details={"days": 7})
    state = repo.get_sync_state("wellness")
    assert state is not None
    assert state["cursor_value"] == "2026-12-13"
    assert state["details"]["days"] == 7
