"""SQLite connection manager, CRUD operations, and PMC persistence (WAL mode, Zero-GPS)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from ..config import AthleteProfile
from ..fit_parser.blocks import ActivityBlock
from ..fit_parser.classifier import ActivityCategory
from ..metrics.load_pmc import DailyPmcRow, compute_activity_load, compute_pmc_series
from ..metrics.power_hr import ComputedActivityMetrics

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

FORBIDDEN_COLUMN_SUBSTRINGS = (
    "lat",
    "lon",
    "lng",
    "polyline",
    "coord",
)


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class CyclingRepository:
    """Thread-safe local SQLite repository using WAL mode."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        ddl = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(ddl)

    def list_all_columns(self) -> dict[str, list[str]]:
        """Return `{table_name: [col1, col2, ...]}` for schema & privacy verification."""
        result: dict[str, list[str]] = {}
        with self.connect() as conn:
            tables = [
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            for table in sorted(tables):
                cols = [row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]
                result[table] = cols
        return result

    # --- Sync State ---

    def upsert_sync_state(
        self,
        domain: str,
        *,
        cursor_value: str | None,
        status: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO sync_state (domain, cursor_value, last_run_utc, status, details_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(domain) DO UPDATE SET
                    cursor_value = excluded.cursor_value,
                    last_run_utc = excluded.last_run_utc,
                    status = excluded.status,
                    details_json = excluded.details_json
                """,
                (
                    domain,
                    cursor_value,
                    utc_now_iso(),
                    status,
                    json.dumps(details, ensure_ascii=False) if details is not None else None,
                ),
            )

    def get_sync_state(self, domain: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM sync_state WHERE domain = ?",
                (domain,),
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            if data.get("details_json"):
                data["details"] = json.loads(data["details_json"])
            return data

    # --- Daily Wellness ---

    def upsert_daily_wellness_batch(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        now_str = utc_now_iso()
        with self.connect() as conn:
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO daily_wellness (
                        calendar_date, rhr_bpm,
                        hrv_last_night_avg, hrv_last_night_5min_high, hrv_weekly_avg,
                        hrv_status, hrv_base_low_upper, hrv_base_balanced_low, hrv_base_balanced_upper,
                        resp_sleep_avg_brpm, resp_sleep_low_brpm, resp_sleep_high_brpm,
                        stress_avg, stress_max, stress_qualifier, stress_rest_pct, stress_high_pct,
                        body_battery_wake, body_battery_max, body_battery_min,
                        weight_kg, updated_at_utc
                    ) VALUES (
                        :calendar_date, :rhr_bpm,
                        :hrv_last_night_avg, :hrv_last_night_5min_high, :hrv_weekly_avg,
                        :hrv_status, :hrv_base_low_upper, :hrv_base_balanced_low, :hrv_base_balanced_upper,
                        :resp_sleep_avg_brpm, :resp_sleep_low_brpm, :resp_sleep_high_brpm,
                        :stress_avg, :stress_max, :stress_qualifier, :stress_rest_pct, :stress_high_pct,
                        :body_battery_wake, :body_battery_max, :body_battery_min,
                        :weight_kg, :updated_at_utc
                    )
                    ON CONFLICT(calendar_date) DO UPDATE SET
                        rhr_bpm = COALESCE(excluded.rhr_bpm, daily_wellness.rhr_bpm),
                        hrv_last_night_avg = COALESCE(
                            excluded.hrv_last_night_avg, daily_wellness.hrv_last_night_avg
                        ),
                        hrv_last_night_5min_high = COALESCE(
                            excluded.hrv_last_night_5min_high, daily_wellness.hrv_last_night_5min_high
                        ),
                        hrv_weekly_avg = COALESCE(excluded.hrv_weekly_avg, daily_wellness.hrv_weekly_avg),
                        hrv_status = COALESCE(excluded.hrv_status, daily_wellness.hrv_status),
                        hrv_base_low_upper = COALESCE(
                            excluded.hrv_base_low_upper, daily_wellness.hrv_base_low_upper
                        ),
                        hrv_base_balanced_low = COALESCE(
                            excluded.hrv_base_balanced_low, daily_wellness.hrv_base_balanced_low
                        ),
                        hrv_base_balanced_upper = COALESCE(
                            excluded.hrv_base_balanced_upper, daily_wellness.hrv_base_balanced_upper
                        ),
                        resp_sleep_avg_brpm = COALESCE(
                            excluded.resp_sleep_avg_brpm, daily_wellness.resp_sleep_avg_brpm
                        ),
                        resp_sleep_low_brpm = COALESCE(
                            excluded.resp_sleep_low_brpm, daily_wellness.resp_sleep_low_brpm
                        ),
                        resp_sleep_high_brpm = COALESCE(
                            excluded.resp_sleep_high_brpm, daily_wellness.resp_sleep_high_brpm
                        ),
                        stress_avg = COALESCE(excluded.stress_avg, daily_wellness.stress_avg),
                        stress_max = COALESCE(excluded.stress_max, daily_wellness.stress_max),
                        stress_qualifier = COALESCE(excluded.stress_qualifier, daily_wellness.stress_qualifier),
                        stress_rest_pct = COALESCE(excluded.stress_rest_pct, daily_wellness.stress_rest_pct),
                        stress_high_pct = COALESCE(excluded.stress_high_pct, daily_wellness.stress_high_pct),
                        body_battery_wake = COALESCE(excluded.body_battery_wake, daily_wellness.body_battery_wake),
                        body_battery_max = COALESCE(excluded.body_battery_max, daily_wellness.body_battery_max),
                        body_battery_min = COALESCE(excluded.body_battery_min, daily_wellness.body_battery_min),
                        weight_kg = COALESCE(excluded.weight_kg, daily_wellness.weight_kg),
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    {
                        "calendar_date": r["calendar_date"],
                        "rhr_bpm": r.get("rhr_bpm"),
                        "hrv_last_night_avg": r.get("hrv_last_night_avg"),
                        "hrv_last_night_5min_high": r.get("hrv_last_night_5min_high"),
                        "hrv_weekly_avg": r.get("hrv_weekly_avg"),
                        "hrv_status": r.get("hrv_status"),
                        "hrv_base_low_upper": r.get("hrv_base_low_upper"),
                        "hrv_base_balanced_low": r.get("hrv_base_balanced_low"),
                        "hrv_base_balanced_upper": r.get("hrv_base_balanced_upper"),
                        "resp_sleep_avg_brpm": r.get("resp_sleep_avg_brpm"),
                        "resp_sleep_low_brpm": r.get("resp_sleep_low_brpm"),
                        "resp_sleep_high_brpm": r.get("resp_sleep_high_brpm"),
                        "stress_avg": r.get("stress_avg"),
                        "stress_max": r.get("stress_max"),
                        "stress_qualifier": r.get("stress_qualifier"),
                        "stress_rest_pct": r.get("stress_rest_pct"),
                        "stress_high_pct": r.get("stress_high_pct"),
                        "body_battery_wake": r.get("body_battery_wake"),
                        "body_battery_max": r.get("body_battery_max"),
                        "body_battery_min": r.get("body_battery_min"),
                        "weight_kg": r.get("weight_kg"),
                        "updated_at_utc": now_str,
                    },
                )
        return len(rows)

    def fetch_wellness_range(self, start_date: date, end_date: date) -> dict[date, dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM daily_wellness
                WHERE calendar_date >= ? AND calendar_date <= ?
                ORDER BY calendar_date ASC
                """,
                (start_date.isoformat(), end_date.isoformat()),
            ).fetchall()
        return {date.fromisoformat(r["calendar_date"]): dict(r) for r in rows}

    def get_rhr_and_weight_on_or_before(self, target_date: date) -> tuple[int | None, float | None]:
        with self.connect() as conn:
            rhr_row = conn.execute(
                "SELECT rhr_bpm FROM daily_wellness WHERE calendar_date = ? AND rhr_bpm IS NOT NULL",
                (target_date.isoformat(),),
            ).fetchone()
            wt_row = conn.execute(
                """
                SELECT weight_kg FROM daily_wellness
                WHERE calendar_date <= ? AND weight_kg IS NOT NULL
                ORDER BY calendar_date DESC LIMIT 1
                """,
                (target_date.isoformat(),),
            ).fetchone()
        rhr = int(rhr_row["rhr_bpm"]) if rhr_row else None
        wt = float(wt_row["weight_kg"]) if wt_row else None
        return rhr, wt

    # --- Activities & Blocks ---

    def get_existing_note_and_override(self, activity_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM activity_notes WHERE activity_id = ?",
                (activity_id,),
            ).fetchone()
        return dict(row) if row else None

    def activity_has_parsed_fit(self, activity_id: int) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT has_fit_parsed FROM activities WHERE activity_id = ?",
                (activity_id,),
            ).fetchone()
        return bool(row and row["has_fit_parsed"] == 1)

    def upsert_activity(
        self,
        *,
        activity_id: int,
        start_time_utc: str,
        start_time_local: str,
        local_date: date,
        title: str,
        sport: str,
        sub_sport: str | None,
        activity_category: ActivityCategory,
        category_source: str,
        is_cycling: bool,
        is_indoor: bool,
        recording_device: str | None,
        hr_sensor_source: str,
        has_fit_parsed: bool,
        metrics: ComputedActivityMetrics,
        load_tss: float,
        load_method: str,
        raw_banister_trimp: float | None,
        applied_weight_kg: float,
        applied_ftp_w: float,
        applied_lthr_bpm: int,
        applied_hrmax_bpm: int,
        applied_rhr_bpm: int,
    ) -> None:
        iso_cal = local_date.isocalendar()
        year_month = local_date.strftime("%Y-%m")

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO activities (
                    activity_id, start_time_utc, start_time_local, local_date,
                    iso_year, iso_week, year_month,
                    title, sport, sub_sport, activity_category, category_source,
                    is_cycling, is_indoor, recording_device,
                    has_power, has_hr, hr_sensor_source, hr_quality_reliable, has_fit_parsed,
                    elapsed_time_sec, moving_time_sec, stop_ratio_pct, stop_count,
                    distance_m, elevation_gain_m, elevation_loss_m, virtual_elev_gain_m,
                    vam_m_per_h, avg_speed_kmh, work_kj, kj_per_kg, avg_temp_c, max_temp_c,
                    avg_hr_bpm, max_hr_bpm, avg_cadence_rpm, max_cadence_rpm, low_cadence_grind_pct,
                    avg_power_w, max_power_w, normalized_power_w, w_per_kg_np,
                    intensity_factor, variability_index, avg_torque_nm,
                    mmp_5s_w, mmp_60s_w, mmp_300s_w, mmp_1200s_w, mmp_3600s_w, mmp_300s_after_15kj_kg_w,
                    ef_overall, ef_steady_z2, z2_steady_duration_sec,
                    aerobic_decoupling_pct, decoupling_valid, decoupling_note,
                    hrr_60s_bpm, hrr_120s_bpm, hrr_start_bpm, hrr_method,
                    hr_zones_sec_json, power_zones_sec_json, grade_dist_sec_json,
                    load_tss, load_method, raw_banister_trimp, garmin_ref_np_w, garmin_ref_tss,
                    applied_weight_kg, applied_ftp_w, applied_lthr_bpm, applied_hrmax_bpm, applied_rhr_bpm,
                    downsampled_profile_json, created_at_utc
                ) VALUES (
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?
                )
                ON CONFLICT(activity_id) DO UPDATE SET
                    start_time_utc = excluded.start_time_utc,
                    start_time_local = excluded.start_time_local,
                    local_date = excluded.local_date,
                    iso_year = excluded.iso_year,
                    iso_week = excluded.iso_week,
                    year_month = excluded.year_month,
                    title = excluded.title,
                    sport = excluded.sport,
                    sub_sport = excluded.sub_sport,
                    activity_category = excluded.activity_category,
                    category_source = excluded.category_source,
                    is_cycling = excluded.is_cycling,
                    is_indoor = excluded.is_indoor,
                    recording_device = excluded.recording_device,
                    has_power = excluded.has_power,
                    has_hr = excluded.has_hr,
                    hr_sensor_source = excluded.hr_sensor_source,
                    hr_quality_reliable = excluded.hr_quality_reliable,
                    has_fit_parsed = excluded.has_fit_parsed,
                    elapsed_time_sec = excluded.elapsed_time_sec,
                    moving_time_sec = excluded.moving_time_sec,
                    stop_ratio_pct = excluded.stop_ratio_pct,
                    stop_count = excluded.stop_count,
                    distance_m = excluded.distance_m,
                    elevation_gain_m = excluded.elevation_gain_m,
                    elevation_loss_m = excluded.elevation_loss_m,
                    virtual_elev_gain_m = excluded.virtual_elev_gain_m,
                    vam_m_per_h = excluded.vam_m_per_h,
                    avg_speed_kmh = excluded.avg_speed_kmh,
                    work_kj = excluded.work_kj,
                    kj_per_kg = excluded.kj_per_kg,
                    avg_temp_c = excluded.avg_temp_c,
                    max_temp_c = excluded.max_temp_c,
                    avg_hr_bpm = excluded.avg_hr_bpm,
                    max_hr_bpm = excluded.max_hr_bpm,
                    avg_cadence_rpm = excluded.avg_cadence_rpm,
                    max_cadence_rpm = excluded.max_cadence_rpm,
                    low_cadence_grind_pct = excluded.low_cadence_grind_pct,
                    avg_power_w = excluded.avg_power_w,
                    max_power_w = excluded.max_power_w,
                    normalized_power_w = excluded.normalized_power_w,
                    w_per_kg_np = excluded.w_per_kg_np,
                    intensity_factor = excluded.intensity_factor,
                    variability_index = excluded.variability_index,
                    avg_torque_nm = excluded.avg_torque_nm,
                    mmp_5s_w = excluded.mmp_5s_w,
                    mmp_60s_w = excluded.mmp_60s_w,
                    mmp_300s_w = excluded.mmp_300s_w,
                    mmp_1200s_w = excluded.mmp_1200s_w,
                    mmp_3600s_w = excluded.mmp_3600s_w,
                    mmp_300s_after_15kj_kg_w = excluded.mmp_300s_after_15kj_kg_w,
                    ef_overall = excluded.ef_overall,
                    ef_steady_z2 = excluded.ef_steady_z2,
                    z2_steady_duration_sec = excluded.z2_steady_duration_sec,
                    aerobic_decoupling_pct = excluded.aerobic_decoupling_pct,
                    decoupling_valid = excluded.decoupling_valid,
                    decoupling_note = excluded.decoupling_note,
                    hrr_60s_bpm = excluded.hrr_60s_bpm,
                    hrr_120s_bpm = excluded.hrr_120s_bpm,
                    hrr_start_bpm = excluded.hrr_start_bpm,
                    hrr_method = excluded.hrr_method,
                    hr_zones_sec_json = excluded.hr_zones_sec_json,
                    power_zones_sec_json = excluded.power_zones_sec_json,
                    grade_dist_sec_json = excluded.grade_dist_sec_json,
                    load_tss = excluded.load_tss,
                    load_method = excluded.load_method,
                    raw_banister_trimp = excluded.raw_banister_trimp,
                    garmin_ref_np_w = excluded.garmin_ref_np_w,
                    garmin_ref_tss = excluded.garmin_ref_tss,
                    applied_weight_kg = excluded.applied_weight_kg,
                    applied_ftp_w = excluded.applied_ftp_w,
                    applied_lthr_bpm = excluded.applied_lthr_bpm,
                    applied_hrmax_bpm = excluded.applied_hrmax_bpm,
                    applied_rhr_bpm = excluded.applied_rhr_bpm,
                    downsampled_profile_json = excluded.downsampled_profile_json
                """,
                (
                    activity_id,
                    start_time_utc,
                    start_time_local,
                    local_date.isoformat(),
                    int(iso_cal.year),
                    int(iso_cal.week),
                    year_month,
                    title,
                    sport,
                    sub_sport,
                    activity_category,
                    category_source,
                    1 if is_cycling else 0,
                    1 if is_indoor else 0,
                    recording_device,
                    1 if metrics.has_power else 0,
                    1 if metrics.has_hr else 0,
                    hr_sensor_source,
                    1 if metrics.hr_quality_reliable else 0,
                    1 if has_fit_parsed else 0,
                    metrics.elapsed_time_sec,
                    metrics.moving_time_sec,
                    metrics.stop_ratio_pct,
                    metrics.stop_count,
                    metrics.distance_m,
                    metrics.elevation_gain_m,
                    metrics.elevation_loss_m,
                    metrics.virtual_elev_gain_m,
                    metrics.vam_m_per_h,
                    metrics.avg_speed_kmh,
                    metrics.work_kj,
                    metrics.kj_per_kg,
                    metrics.avg_temp_c,
                    metrics.max_temp_c,
                    metrics.avg_hr_bpm,
                    metrics.max_hr_bpm,
                    metrics.avg_cadence_rpm,
                    metrics.max_cadence_rpm,
                    metrics.low_cadence_grind_pct,
                    metrics.avg_power_w,
                    metrics.max_power_w,
                    metrics.normalized_power_w,
                    metrics.w_per_kg_np,
                    metrics.intensity_factor,
                    metrics.variability_index,
                    metrics.avg_torque_nm,
                    metrics.mmp_5s_w,
                    metrics.mmp_60s_w,
                    metrics.mmp_300s_w,
                    metrics.mmp_1200s_w,
                    metrics.mmp_3600s_w,
                    metrics.mmp_300s_after_15kj_kg_w,
                    metrics.ef_overall,
                    metrics.ef_steady_z2,
                    metrics.z2_steady_duration_sec,
                    metrics.aerobic_decoupling_pct,
                    1 if metrics.decoupling_valid else 0,
                    metrics.decoupling_note,
                    metrics.hrr_60s_bpm,
                    metrics.hrr_120s_bpm,
                    metrics.hrr_start_bpm,
                    metrics.hrr_method,
                    json.dumps(metrics.hr_zones_sec) if metrics.hr_zones_sec is not None else None,
                    json.dumps(metrics.power_zones_sec) if metrics.power_zones_sec is not None else None,
                    json.dumps(metrics.grade_dist_sec) if metrics.grade_dist_sec is not None else None,
                    load_tss,
                    load_method,
                    raw_banister_trimp,
                    metrics.garmin_ref_np_w,
                    metrics.garmin_ref_tss,
                    applied_weight_kg,
                    applied_ftp_w,
                    applied_lthr_bpm,
                    applied_hrmax_bpm,
                    applied_rhr_bpm,
                    json.dumps(metrics.downsampled_profile) if metrics.downsampled_profile else None,
                    utc_now_iso(),
                ),
            )

            conn.execute("DELETE FROM activity_blocks WHERE activity_id = ?", (activity_id,))
            self._insert_blocks(conn, activity_id, metrics.blocks)

    @staticmethod
    def _insert_blocks(conn: sqlite3.Connection, activity_id: int, blocks: list[ActivityBlock]) -> None:
        for b in blocks:
            conn.execute(
                """
                INSERT INTO activity_blocks (
                    activity_id, block_index, block_source, block_label,
                    start_offset_sec, duration_sec, distance_m, elev_gain_m,
                    avg_grade_pct, vam_m_per_h, avg_power_w, np_w, w_per_kg,
                    avg_hr_bpm, max_hr_bpm, avg_cadence_rpm, ef, decoupling_pct,
                    end_hrr_60s_bpm, avg_temp_c
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    activity_id,
                    b.block_index,
                    b.block_source,
                    b.block_label,
                    b.start_offset_sec,
                    b.duration_sec,
                    b.distance_m,
                    b.elev_gain_m,
                    b.avg_grade_pct,
                    b.vam_m_per_h,
                    b.avg_power_w,
                    b.np_w,
                    b.w_per_kg,
                    b.avg_hr_bpm,
                    b.max_hr_bpm,
                    b.avg_cadence_rpm,
                    b.ef,
                    b.decoupling_pct,
                    b.end_hrr_60s_bpm,
                    b.avg_temp_c,
                ),
            )

    # --- PMC Materialization ---

    def recompute_and_store_pmc(
        self,
        *,
        history_start_date: date,
        as_of_date: date | None = None,
    ) -> int:
        end_d = as_of_date or date.today()
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    local_date,
                    SUM(CASE WHEN activity_category = 'workout' THEN load_tss ELSE 0.0 END) AS workout_tss,
                    SUM(CASE WHEN activity_category = 'commute' THEN load_tss ELSE 0.0 END) AS commute_tss,
                    SUM(CASE WHEN activity_category = 'other_sport' THEN load_tss ELSE 0.0 END) AS other_tss,
                    SUM(CASE WHEN activity_category = 'workout' THEN 1 ELSE 0 END) AS workout_count,
                    SUM(CASE WHEN activity_category = 'commute' THEN 1 ELSE 0 END) AS commute_count
                FROM activities
                WHERE local_date >= ?
                GROUP BY local_date
                ORDER BY local_date ASC
                """,
                (history_start_date.isoformat(),),
            ).fetchall()

            if not rows:
                conn.execute("DELETE FROM daily_training_load")
                return 0

            earliest = max(history_start_date, date.fromisoformat(rows[0]["local_date"]))
            latest = max(end_d, date.fromisoformat(rows[-1]["local_date"]))

            daily_map: dict[date, dict[str, float | int]] = {}
            for r in rows:
                daily_map[date.fromisoformat(r["local_date"])] = {
                    "workout_tss": float(r["workout_tss"] or 0.0),
                    "commute_tss": float(r["commute_tss"] or 0.0),
                    "other_tss": float(r["other_tss"] or 0.0),
                    "workout_count": int(r["workout_count"] or 0),
                    "commute_count": int(r["commute_count"] or 0),
                }

            pmc_series: list[DailyPmcRow] = compute_pmc_series(
                daily_map,
                start_date=earliest,
                end_date=latest,
            )

            conn.execute("DELETE FROM daily_training_load")
            conn.executemany(
                """
                INSERT INTO daily_training_load (
                    calendar_date, daily_tss_total, daily_tss_workout, daily_tss_commute, daily_tss_other,
                    workout_count, commute_count, ctl, atl, tsb_pre_activity, tsb_end_of_day,
                    ctl_cycling_workout, ramp_rate_7d, ramp_rate_28d, monotony_7d, strain_7d
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.calendar_date,
                        p.daily_tss_total,
                        p.daily_tss_workout,
                        p.daily_tss_commute,
                        p.daily_tss_other,
                        p.workout_count,
                        p.commute_count,
                        p.ctl,
                        p.atl,
                        p.tsb_pre_activity,
                        p.tsb_end_of_day,
                        p.ctl_cycling_workout,
                        p.ramp_rate_7d,
                        p.ramp_rate_28d,
                        p.monotony_7d,
                        p.strain_7d,
                    )
                    for p in pmc_series
                ],
            )
        return len(pmc_series)

    # --- Notes & Category Override ---

    def resolve_activity_id(self, activity_id_or_latest: int | str) -> int | None:
        if isinstance(activity_id_or_latest, int):
            return activity_id_or_latest
        if str(activity_id_or_latest).strip().lower() == "latest":
            with self.connect() as conn:
                row = conn.execute("SELECT activity_id FROM activities ORDER BY start_time_utc DESC LIMIT 1").fetchone()
            return int(row["activity_id"]) if row else None
        if str(activity_id_or_latest).strip().isdigit():
            return int(str(activity_id_or_latest).strip())
        return None

    def save_activity_note(
        self,
        *,
        activity_id: int,
        note_text: str,
        rpe: float | None,
        tags: list[str] | None,
        category_override: ActivityCategory | None,
        profile: AthleteProfile,
    ) -> dict[str, Any]:
        with self.connect() as conn:
            act = conn.execute(
                "SELECT * FROM activities WHERE activity_id = ?",
                (activity_id,),
            ).fetchone()
            if act is None:
                raise ValueError(f"Activity {activity_id} not found in local database.")

            conn.execute(
                """
                INSERT INTO activity_notes (activity_id, rpe, tags_json, note_text, category_override, updated_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(activity_id) DO UPDATE SET
                    rpe = COALESCE(excluded.rpe, activity_notes.rpe),
                    tags_json = COALESCE(excluded.tags_json, activity_notes.tags_json),
                    note_text = excluded.note_text,
                    category_override = COALESCE(excluded.category_override, activity_notes.category_override),
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    activity_id,
                    rpe,
                    json.dumps(tags, ensure_ascii=False) if tags is not None else None,
                    note_text.strip(),
                    category_override,
                    utc_now_iso(),
                ),
            )

            saved_note = conn.execute(
                "SELECT rpe, tags_json, note_text, category_override FROM activity_notes WHERE activity_id = ?",
                (activity_id,),
            ).fetchone()
            eff_rpe: float | None = float(saved_note["rpe"]) if (saved_note and saved_note["rpe"] is not None) else None
            eff_tags: list[str] = (
                json.loads(saved_note["tags_json"]) if (saved_note and saved_note["tags_json"]) else []
            )
            eff_override: ActivityCategory | None = (
                saved_note["category_override"] if (saved_note and saved_note["category_override"]) else None
            )

            eff_category: ActivityCategory = eff_override or act["activity_category"]
            eff_source = "manual_override" if eff_override else act["category_source"]

            act_date = date.fromisoformat(act["local_date"])
            thresholds = profile.resolve_thresholds(act_date)
            load_res = compute_activity_load(
                sport=act["sport"],
                activity_category=eff_category,
                is_indoor=bool(act["is_indoor"]),
                moving_time_sec=float(act["moving_time_sec"]),
                normalized_power_w=act["normalized_power_w"],
                hr_stream_moving=None,
                avg_hr_bpm=act["avg_hr_bpm"],
                rpe=eff_rpe,
                daily_rhr_bpm=act["applied_rhr_bpm"],
                profile=profile,
                thresholds=thresholds,
                precomputed_raw_trimp=act["raw_banister_trimp"],
            )

            conn.execute(
                """
                UPDATE activities
                SET activity_category = ?, category_source = ?, load_tss = ?, load_method = ?
                WHERE activity_id = ?
                """,
                (eff_category, eff_source, load_res.load_tss, load_res.load_method, activity_id),
            )

        self.recompute_and_store_pmc(history_start_date=profile.athlete.history_start_date)
        return {
            "activity_id": activity_id,
            "activity_category": eff_category,
            "load_tss": load_res.load_tss,
            "load_method": load_res.load_method,
            "rpe": eff_rpe,
            "tags": eff_tags,
            "note_text": note_text.strip(),
        }

    # --- Queries for MCP Tools ---

    def query_recent_activities(
        self,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        limit: int = 15,
        sport: str = "all",
        environment: str = "all",
        include_commutes: bool = False,
        only_commutes: bool = False,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if start_date is not None:
            clauses.append("a.local_date >= ?")
            params.append(start_date.isoformat())
        if end_date is not None:
            clauses.append("a.local_date <= ?")
            params.append(end_date.isoformat())
        if sport != "all":
            clauses.append("a.sport = ?")
            params.append(sport)
        if environment == "indoor":
            clauses.append("a.is_indoor = 1")
        elif environment == "outdoor":
            clauses.append("a.is_indoor = 0")

        if only_commutes:
            clauses.append("a.activity_category = 'commute'")
        elif not include_commutes:
            clauses.append("a.activity_category != 'commute'")

        params.append(limit)
        sql = f"""
            SELECT a.*, (CASE WHEN n.activity_id IS NOT NULL THEN 1 ELSE 0 END) AS has_note
            FROM activities a
            LEFT JOIN activity_notes n ON n.activity_id = a.activity_id
            WHERE {" AND ".join(clauses)}
            ORDER BY a.start_time_utc DESC
            LIMIT ?
        """
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def query_activity_full_detail(self, activity_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            act = conn.execute(
                "SELECT * FROM activities WHERE activity_id = ?",
                (activity_id,),
            ).fetchone()
            if act is None:
                return None

            blocks = conn.execute(
                """
                SELECT * FROM activity_blocks
                WHERE activity_id = ?
                ORDER BY block_source ASC, block_index ASC
                """,
                (activity_id,),
            ).fetchall()

            note = conn.execute(
                "SELECT * FROM activity_notes WHERE activity_id = ?",
                (activity_id,),
            ).fetchone()

            act_date = act["local_date"]
            wellness_today = conn.execute(
                "SELECT * FROM daily_wellness WHERE calendar_date = ?",
                (act_date,),
            ).fetchone()

            d28_start = (date.fromisoformat(act_date) - timedelta(days=28)).isoformat()
            b28 = conn.execute(
                """
                SELECT AVG(hrv_last_night_avg) AS hrv_28d, AVG(rhr_bpm) AS rhr_28d
                FROM daily_wellness
                WHERE calendar_date >= ? AND calendar_date < ?
                """,
                (d28_start, act_date),
            ).fetchone()
            if b28 is None or (b28["hrv_28d"] is None and b28["rhr_28d"] is None):
                b28 = conn.execute(
                    """
                    SELECT AVG(hrv_last_night_avg) AS hrv_28d, AVG(rhr_bpm) AS rhr_28d
                    FROM daily_wellness
                    WHERE calendar_date >= ? AND calendar_date <= ?
                    """,
                    (d28_start, act_date),
                ).fetchone()

            pmc_today = conn.execute(
                "SELECT * FROM daily_training_load WHERE calendar_date = ?",
                (act_date,),
            ).fetchone()

        return {
            "activity": dict(act),
            "blocks": [dict(b) for b in blocks],
            "note": dict(note) if note else None,
            "wellness_today": dict(wellness_today) if wellness_today else None,
            "wellness_28d_means": dict(b28) if b28 else None,
            "pmc_today": dict(pmc_today) if pmc_today else None,
        }

    def query_pmc_range(self, *, days: int = 42, resolution: str = "weekly") -> dict[str, Any]:
        with self.connect() as conn:
            latest_row = conn.execute(
                "SELECT * FROM daily_training_load ORDER BY calendar_date DESC LIMIT 1"
            ).fetchone()
            if latest_row is None:
                return {"current": None, "series": []}

            latest = dict(latest_row)
            end_d = date.fromisoformat(latest["calendar_date"])
            start_d = end_d - timedelta(days=max(days - 1, 0))

            power_share_row = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN load_method = 'power_tss' THEN load_tss ELSE 0.0 END) AS p_tss,
                    SUM(load_tss) AS tot_tss
                FROM activities
                WHERE local_date >= ? AND local_date <= ? AND activity_category = 'workout'
                """,
                ((end_d - timedelta(days=27)).isoformat(), end_d.isoformat()),
            ).fetchone()

            rows = conn.execute(
                """
                SELECT * FROM daily_training_load
                WHERE calendar_date >= ? AND calendar_date <= ?
                ORDER BY calendar_date ASC
                """,
                (start_d.isoformat(), end_d.isoformat()),
            ).fetchall()

        power_share_pct: float | None = None
        if power_share_row and power_share_row["tot_tss"] and float(power_share_row["tot_tss"]) > 0:
            power_share_pct = round(
                (float(power_share_row["p_tss"] or 0.0) / float(power_share_row["tot_tss"])) * 100.0,
                1,
            )

        tsb_ref = float(latest["tsb_pre_activity"])
        if tsb_ref < -25.0:
            form_zone = "high_accumulated_fatigue"
        elif tsb_ref < -10.0:
            form_zone = "productive_loading"
        elif tsb_ref <= 5.0:
            form_zone = "neutral_maintenance"
        elif tsb_ref <= 20.0:
            form_zone = "fresh_positive_tsb"
        else:
            form_zone = "extended_rest_or_transition"

        current_summary = {
            "date": latest["calendar_date"],
            "ctl": latest["ctl"],
            "ctl_cycling_workout": latest["ctl_cycling_workout"],
            "atl": latest["atl"],
            "tsb_pre_activity": latest["tsb_pre_activity"],
            "tsb_end_of_day": latest["tsb_end_of_day"],
            "ramp_rate_7d": latest["ramp_rate_7d"],
            "ramp_rate_28d_weekly_avg": latest["ramp_rate_28d"],
            "monotony_7d": latest["monotony_7d"],
            "strain_7d": latest["strain_7d"],
            "power_tss_share_28d_pct": power_share_pct,
            "form_zone": form_zone,
        }

        daily_dicts = [dict(r) for r in rows]
        if resolution == "daily":
            series = [
                {
                    "date": r["calendar_date"],
                    "tss_total": r["daily_tss_total"],
                    "tss_workout": r["daily_tss_workout"],
                    "tss_commute": r["daily_tss_commute"],
                    "ctl": r["ctl"],
                    "atl": r["atl"],
                    "tsb": r["tsb_end_of_day"],
                }
                for r in daily_dicts
            ]
        else:
            # Group into ISO weeks for 7x smaller token footprint
            by_week: dict[str, list[dict[str, Any]]] = {}
            for r in daily_dicts:
                d_obj = date.fromisoformat(r["calendar_date"])
                iso = d_obj.isocalendar()
                w_key = f"{iso.year}-W{iso.week:02d}"
                by_week.setdefault(w_key, []).append(r)
            series = []
            for w_key, w_rows in by_week.items():
                last_r = w_rows[-1]
                series.append(
                    {
                        "week": w_key,
                        "tss_total": round(sum(float(x["daily_tss_total"]) for x in w_rows), 1),
                        "tss_workout": round(sum(float(x["daily_tss_workout"]) for x in w_rows), 1),
                        "tss_commute": round(sum(float(x["daily_tss_commute"]) for x in w_rows), 1),
                        "tss_other": round(sum(float(x["daily_tss_other"]) for x in w_rows), 1),
                        "workouts": sum(int(x["workout_count"]) for x in w_rows),
                        "commutes": sum(int(x["commute_count"]) for x in w_rows),
                        "end_ctl": last_r["ctl"],
                        "end_atl": last_r["atl"],
                        "end_tsb": last_r["tsb_end_of_day"],
                        "ramp_7d": last_r["ramp_rate_7d"],
                    }
                )

        return {"current": current_summary, "series": series}

    def record_plan_change(
        self,
        *,
        backup_filename: str,
        prev_sha256: str,
        new_sha256: str,
        reason_summary: str,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO plan_changelog (changed_at_utc, backup_filename, prev_sha256, new_sha256, reason_summary)
                VALUES (?, ?, ?, ?, ?)
                """,
                (utc_now_iso(), backup_filename, prev_sha256, new_sha256, reason_summary),
            )
