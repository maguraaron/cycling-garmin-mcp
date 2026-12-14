"""Rolling 7d / 14d / 28d wellness baselines, raw & ln(rMSSD) HRV CV%, and readiness flags."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np


def compute_wellness_trends_payload(
    rows_by_date: dict[date, dict[str, Any]],
    *,
    as_of_date: date,
    daily_history_days: int = 14,
    include_body_battery: bool = False,
) -> dict[str, Any]:
    """Build compact, sleep-stage-free wellness trend summary with 7/14/28d baselines."""
    if not rows_by_date:
        return {
            "as_of_date": as_of_date.isoformat(),
            "latest": None,
            "rolling_baselines": {},
            "readiness_signals": {"flags": ["no_wellness_data_synced"]},
            "daily_series": [],
        }

    # Find latest available row on or before as_of_date
    candidates = [d for d in rows_by_date if d <= as_of_date]
    ref_date = max(candidates) if candidates else max(rows_by_date.keys())
    latest_row = rows_by_date[ref_date]

    def window_rows(days: int) -> list[dict[str, Any]]:
        lo = ref_date - timedelta(days=days - 1)
        return [rows_by_date[d] for d in sorted(rows_by_date) if lo <= d <= ref_date]

    def summarize_rows(w: list[dict[str, Any]], *, include_sd: bool = False) -> dict[str, Any]:
        hrvs = [float(r["hrv_last_night_avg"]) for r in w if r.get("hrv_last_night_avg") is not None]
        rhrs = [float(r["rhr_bpm"]) for r in w if r.get("rhr_bpm") is not None]
        resps = [float(r["resp_sleep_avg_brpm"]) for r in w if r.get("resp_sleep_avg_brpm") is not None]
        stresses = [float(r["stress_avg"]) for r in w if r.get("stress_avg") is not None]

        out: dict[str, Any] = {"days_with_data": len(w)}
        if hrvs:
            mean_h = float(np.mean(hrvs))
            sd_h = float(np.std(hrvs, ddof=1)) if len(hrvs) >= 3 else 0.0
            out["hrv_mean_ms"] = round(mean_h, 1)
            if len(hrvs) >= 3 and mean_h > 0:
                out["hrv_cv_pct"] = round((sd_h / mean_h) * 100.0, 1)
            pos_hrvs = [h for h in hrvs if h > 0.0]
            if len(pos_hrvs) >= 3:
                ln_vals = np.log(np.array(pos_hrvs, dtype=np.float64))
                ln_mean = float(np.mean(ln_vals))
                ln_sd = float(np.std(ln_vals, ddof=1))
                out["hrv_ln_mean"] = round(ln_mean, 3)
                out["hrv_ln_sd"] = round(ln_sd, 3)
                if ln_mean > 0.0:
                    out["hrv_ln_cv_pct"] = round((ln_sd / ln_mean) * 100.0, 2)
            if include_sd and len(hrvs) >= 3:
                out["hrv_sd_ms"] = round(sd_h, 2)
        if rhrs:
            out["rhr_mean_bpm"] = round(float(np.mean(rhrs)), 1)
        if resps:
            out["resp_mean_brpm"] = round(float(np.mean(resps)), 2)
        if stresses:
            out["stress_mean"] = round(float(np.mean(stresses)), 1)
        return out

    def summarize_window(days: int, *, include_sd: bool = False) -> dict[str, Any]:
        return summarize_rows(window_rows(days), include_sd=include_sd)

    b7 = summarize_window(7)
    b14 = summarize_window(14)
    b28 = summarize_window(28, include_sd=True)

    # Prior-28d baseline strictly excluding ref_date so today's outlier doesn't contaminate its own reference
    prior_lo = ref_date - timedelta(days=28)
    prior_28_rows = [rows_by_date[d] for d in sorted(rows_by_date) if prior_lo <= d < ref_date]
    baseline_28 = summarize_rows(prior_28_rows, include_sd=True) if prior_28_rows else b28

    # Compute physiological readiness signals comparing latest & 7d vs prior-28d individual baseline
    signals: dict[str, Any] = {}
    flags: list[str] = []

    latest_hrv = latest_row.get("hrv_last_night_avg")
    latest_rhr = latest_row.get("rhr_bpm")
    latest_resp = latest_row.get("resp_sleep_avg_brpm")

    if latest_hrv is not None and "hrv_mean_ms" in baseline_28:
        delta_hrv = float(latest_hrv) - float(baseline_28["hrv_mean_ms"])
        signals["hrv_vs_28d_delta_ms"] = round(delta_hrv, 1)
        sd28 = baseline_28.get("hrv_sd_ms")
        if sd28 and sd28 >= 1.0:
            signals["hrv_vs_28d_zscore"] = round(delta_hrv / float(sd28), 2)

    if latest_rhr is not None and "rhr_mean_bpm" in baseline_28:
        signals["rhr_vs_28d_delta_bpm"] = round(float(latest_rhr) - float(baseline_28["rhr_mean_bpm"]), 1)

    if latest_resp is not None and "resp_mean_brpm" in baseline_28:
        signals["resp_vs_28d_delta_brpm"] = round(float(latest_resp) - float(baseline_28["resp_mean_brpm"]), 2)

    z = signals.get("hrv_vs_28d_zscore")
    rhr_d = signals.get("rhr_vs_28d_delta_bpm", 0.0)
    resp_d = signals.get("resp_vs_28d_delta_brpm", 0.0)
    cv7 = b7.get("hrv_cv_pct")

    if (z is not None and z <= -1.2 and rhr_d >= 2.5) or latest_row.get("hrv_status") in ("LOW", "POOR"):
        flags.append("autonomic_fatigue_consider_easy_or_rest")
    if resp_d >= 1.2 and rhr_d >= 3.0:
        flags.append("elevated_rhr_and_respiration_illness_watch")
    if cv7 is not None and cv7 >= 12.0:
        flags.append("high_7d_hrv_variability_cv")
    if (
        not flags
        and "hrv_mean_ms" in b7
        and "hrv_mean_ms" in baseline_28
        and b7["hrv_mean_ms"] >= baseline_28["hrv_mean_ms"]
        and rhr_d <= 0.5
    ):
        flags.append("positive_or_stable_readiness")
    if not flags:
        flags.append("within_normal_variation")
    signals["flags"] = flags

    def format_day(r: dict[str, Any], *, full: bool = False) -> dict[str, Any]:
        item: dict[str, Any] = {"date": r["calendar_date"]}
        if r.get("hrv_last_night_avg") is not None:
            item["hrv_night_ms"] = r["hrv_last_night_avg"]
        if full and r.get("hrv_status"):
            item["hrv_status"] = r["hrv_status"]
        if full and r.get("hrv_base_balanced_low") and r.get("hrv_base_balanced_upper"):
            item["hrv_garmin_balanced_band_ms"] = [
                r["hrv_base_balanced_low"],
                r["hrv_base_balanced_upper"],
            ]
        if r.get("rhr_bpm") is not None:
            item["rhr_bpm"] = r["rhr_bpm"]
        if r.get("resp_sleep_avg_brpm") is not None:
            item["resp_sleep_avg_brpm"] = round(float(r["resp_sleep_avg_brpm"]), 2)
        if r.get("stress_avg") is not None:
            item["stress_avg"] = r["stress_avg"]
        if include_body_battery:
            if r.get("body_battery_wake") is not None:
                item["bb_wake"] = r["body_battery_wake"]
            if r.get("body_battery_max") is not None:
                item["bb_max"] = r["body_battery_max"]
            if r.get("body_battery_min") is not None:
                item["bb_min"] = r["body_battery_min"]
        return item

    hist_start = ref_date - timedelta(days=max(daily_history_days - 1, 0))
    daily_series = [
        format_day(rows_by_date[d]) for d in sorted(rows_by_date, reverse=True) if hist_start <= d <= ref_date
    ]

    return {
        "as_of_date": ref_date.isoformat(),
        "latest": format_day(latest_row, full=True),
        "rolling_baselines": {"7d": b7, "14d": b14, "28d": b28},
        "readiness_signals": signals,
        "daily_series": daily_series,
    }
