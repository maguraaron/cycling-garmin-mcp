"""SQL-powered multi-season, monthly, and weekly macro aggregation without raw row dumps."""

from __future__ import annotations

import json
import statistics
from datetime import date, timedelta
from typing import Any

from .repository import CyclingRepository


def compare_periods_macro(
    repo: CyclingRepository,
    *,
    mode: str = "timeline_buckets",
    bucket_size: str = "month",
    start_date: date | None = None,
    end_date: date | None = None,
    periods: list[dict[str, str]] | None = None,
    cycling_only: bool = True,
) -> dict[str, Any]:
    """Aggregate physiological progression & volume across weeks, months, or custom seasons."""
    if mode == "named_periods":
        if not periods:
            raise ValueError("`periods` list is required when mode='named_periods'.")
        results = [
            _aggregate_period(
                repo,
                label=p["label"],
                start_d=date.fromisoformat(p["start_date"]),
                end_d=date.fromisoformat(p["end_date"]),
                cycling_only=cycling_only,
            )
            for p in periods
        ]
        return {
            "mode": "named_periods",
            "cycling_only": cycling_only,
            "comparison": results,
        }

    # timeline_buckets mode ('week' | 'month')
    end_d = end_date or date.today()
    start_d = end_d - timedelta(days=84 if bucket_size == "week" else 365) if start_date is None else start_date

    buckets = _generate_buckets(start_d, end_d, bucket_size=bucket_size)
    series = [
        _aggregate_period(repo, label=lbl, start_d=b_lo, end_d=b_hi, cycling_only=cycling_only)
        for (lbl, b_lo, b_hi) in buckets
    ]
    # Trim only empty leading/trailing buckets while preserving internal empty periods (e.g. injury/off-season)
    active_indices = [idx for idx, b in enumerate(series) if b["workouts"] > 0 or b["commute_summary"]["rides"] > 0]
    non_empty = series[active_indices[0] : active_indices[-1] + 1] if active_indices else []
    return {
        "mode": "timeline_buckets",
        "bucket_size": bucket_size,
        "cycling_only": cycling_only,
        "range": {"from": start_d.isoformat(), "to": end_d.isoformat()},
        "buckets": non_empty,
    }


def _generate_buckets(start_d: date, end_d: date, *, bucket_size: str) -> list[tuple[str, date, date]]:
    out: list[tuple[str, date, date]] = []
    if bucket_size == "week":
        # Align to Monday of start_d's ISO week
        cur = start_d - timedelta(days=start_d.weekday())
        while cur <= end_d:
            w_end = min(end_d, cur + timedelta(days=6))
            w_start = max(start_d, cur)
            iso = cur.isocalendar()
            out.append((f"{iso.year}-W{iso.week:02d}", w_start, w_end))
            cur += timedelta(days=7)
    else:
        # Monthly buckets
        cur = date(start_d.year, start_d.month, 1)
        while cur <= end_d:
            next_m = date(cur.year + 1, 1, 1) if cur.month == 12 else date(cur.year, cur.month + 1, 1)
            m_start = max(start_d, cur)
            m_end = min(end_d, next_m - timedelta(days=1))
            out.append((cur.strftime("%Y-%m"), m_start, m_end))
            cur = next_m
    return out


def _aggregate_period(
    repo: CyclingRepository,
    *,
    label: str,
    start_d: date,
    end_d: date,
    cycling_only: bool,
) -> dict[str, Any]:
    sport_filter = "AND is_cycling = 1" if cycling_only else ""
    days_span = max((end_d - start_d).days + 1, 1)
    weeks_span = days_span / 7.0

    with repo.connect() as conn:
        agg = conn.execute(
            f"""
            SELECT
                COUNT(*) AS workouts,
                SUM(CASE WHEN is_indoor = 1 THEN 1 ELSE 0 END) AS indoor_cnt,
                SUM(moving_time_sec) AS moving_sec,
                SUM(COALESCE(distance_m, 0.0)) AS dist_m,
                SUM(elevation_gain_m) AS outdoor_elev_m,
                SUM(COALESCE(work_kj, 0.0)) AS work_kj,
                SUM(load_tss) AS total_tss,
                MAX(mmp_60s_w) AS best_1m_w,
                MAX(mmp_300s_w) AS best_5m_w,
                MAX(mmp_1200s_w) AS best_20m_w,
                MAX(mmp_3600s_w) AS best_60m_w,
                MAX(mmp_300s_after_15kj_kg_w) AS best_durability_5m_w,
                AVG(applied_weight_kg) AS avg_weight_kg
            FROM activities
            WHERE local_date >= ? AND local_date <= ?
              AND activity_category != 'commute'
              {sport_filter}
            """,
            (start_d.isoformat(), end_d.isoformat()),
        ).fetchone()

        detail_rows = conn.execute(
            f"""
            SELECT ef_steady_z2, ef_overall, aerobic_decoupling_pct, decoupling_valid,
                   power_zones_sec_json, hr_zones_sec_json
            FROM activities
            WHERE local_date >= ? AND local_date <= ?
              AND activity_category = 'workout'
              {sport_filter}
            """,
            (start_d.isoformat(), end_d.isoformat()),
        ).fetchall()

        commute_agg = conn.execute(
            """
            SELECT
                COUNT(*) AS rides,
                SUM(moving_time_sec) AS moving_sec,
                SUM(COALESCE(distance_m, 0.0)) AS dist_m,
                SUM(elevation_gain_m) AS elev_m,
                SUM(load_tss) AS est_tss
            FROM activities
            WHERE local_date >= ? AND local_date <= ?
              AND activity_category = 'commute'
            """,
            (start_d.isoformat(), end_d.isoformat()),
        ).fetchone()

        well_agg = conn.execute(
            """
            SELECT AVG(hrv_last_night_avg) AS hrv_avg, AVG(rhr_bpm) AS rhr_avg,
                   AVG(resp_sleep_avg_brpm) AS resp_avg
            FROM daily_wellness
            WHERE calendar_date >= ? AND calendar_date <= ?
            """,
            (start_d.isoformat(), end_d.isoformat()),
        ).fetchone()

    workouts = int(agg["workouts"] or 0)
    indoor_cnt = int(agg["indoor_cnt"] or 0)
    moving_hours = round(float(agg["moving_sec"] or 0.0) / 3600.0, 2)
    weight = float(agg["avg_weight_kg"] or 70.0)

    ef_z2_vals = [float(r["ef_steady_z2"]) for r in detail_rows if r["ef_steady_z2"] is not None]
    ef_all_vals = [float(r["ef_overall"]) for r in detail_rows if r["ef_overall"] is not None]
    valid_dec_vals = [
        float(r["aerobic_decoupling_pct"])
        for r in detail_rows
        if r["decoupling_valid"] == 1 and r["aerobic_decoupling_pct"] is not None
    ]

    # Aggregate 3-zone polarized/pyramidal distribution % (Low Z1-Z2 / Mid Z3-Z4 / High Z5+)
    pz_totals = {"Z1_Z2": 0, "Z3_Z4": 0, "Z5_plus": 0}
    hz_totals = {"Z1_Z2": 0, "Z3_Z4": 0, "Z5": 0}
    for r in detail_rows:
        if r["power_zones_sec_json"]:
            pz = json.loads(r["power_zones_sec_json"])
            pz_totals["Z1_Z2"] += int(pz.get("Z1", 0)) + int(pz.get("Z2", 0))
            pz_totals["Z3_Z4"] += int(pz.get("Z3", 0)) + int(pz.get("Z4", 0))
            pz_totals["Z5_plus"] += int(pz.get("Z5", 0)) + int(pz.get("Z6", 0)) + int(pz.get("Z7", 0))
        if r["hr_zones_sec_json"]:
            hz = json.loads(r["hr_zones_sec_json"])
            hz_totals["Z1_Z2"] += int(hz.get("Z1", 0)) + int(hz.get("Z2", 0))
            hz_totals["Z3_Z4"] += int(hz.get("Z3", 0)) + int(hz.get("Z4", 0))
            hz_totals["Z5"] += int(hz.get("Z5", 0))

    def pct_map(totals: dict[str, int]) -> dict[str, float] | None:
        s = sum(totals.values())
        if s <= 0:
            return None
        return {k: round((v / s) * 100.0, 1) for k, v in totals.items()}

    def mmp_entry(val: Any) -> dict[str, float] | None:
        if val is None:
            return None
        w = round(float(val), 1)
        return {"w": w, "w_kg": round(w / weight, 2)}

    best_mmp = {
        k: v
        for k, v in {
            "1m": mmp_entry(agg["best_1m_w"]),
            "5m": mmp_entry(agg["best_5m_w"]),
            "20m": mmp_entry(agg["best_20m_w"]),
            "60m": mmp_entry(agg["best_60m_w"]),
            "5m_after_15kj_kg": mmp_entry(agg["best_durability_5m_w"]),
        }.items()
        if v is not None
    }

    res: dict[str, Any] = {
        "label": label,
        "days": days_span,
        "workouts": workouts,
        "indoor_workouts_pct": round((indoor_cnt / workouts) * 100.0, 1) if workouts > 0 else 0.0,
        "moving_hours": moving_hours,
        "weekly_avg_hours": round(moving_hours / weeks_span, 2),
        "distance_km": round(float(agg["dist_m"] or 0.0) / 1000.0, 1),
        "outdoor_elev_gain_m": round(float(agg["outdoor_elev_m"] or 0.0), 0),
        "work_kj": round(float(agg["work_kj"] or 0.0), 0),
        "workout_tss": round(float(agg["total_tss"] or 0.0), 1),
    }

    if ef_z2_vals:
        res["ef_steady_z2_median"] = round(statistics.median(ef_z2_vals), 3)
        res["ef_steady_z2_max"] = round(max(ef_z2_vals), 3)
    elif ef_all_vals:
        res["ef_overall_median"] = round(statistics.median(ef_all_vals), 3)

    if valid_dec_vals:
        res["valid_decoupling_median_pct"] = round(statistics.median(valid_dec_vals), 2)

    if best_mmp:
        res["best_mmp"] = best_mmp

    if (p_dist := pct_map(pz_totals)) is not None:
        res["power_zone_share_pct"] = p_dist
    if (h_dist := pct_map(hz_totals)) is not None:
        res["hr_zone_share_pct"] = h_dist

    res["commute_summary"] = {
        "rides": int(commute_agg["rides"] or 0),
        "hours": round(float(commute_agg["moving_sec"] or 0.0) / 3600.0, 2),
        "distance_km": round(float(commute_agg["dist_m"] or 0.0) / 1000.0, 1),
        "elev_gain_m": round(float(commute_agg["elev_m"] or 0.0), 0),
        "est_tss": round(float(commute_agg["est_tss"] or 0.0), 1),
    }

    if well_agg and (well_agg["hrv_avg"] is not None or well_agg["rhr_avg"] is not None):
        wm: dict[str, float] = {}
        if well_agg["hrv_avg"] is not None:
            wm["hrv_ms"] = round(float(well_agg["hrv_avg"]), 1)
        if well_agg["rhr_avg"] is not None:
            wm["rhr_bpm"] = round(float(well_agg["rhr_avg"]), 1)
        if well_agg["resp_avg"] is not None:
            wm["resp_brpm"] = round(float(well_agg["resp_avg"]), 2)
        res["wellness_means"] = wm

    return res
