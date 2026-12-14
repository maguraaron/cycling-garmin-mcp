"""Unified training load (Power TSS + LTHR-normalized Banister hrTSS + Commute) & PMC engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..config import AthleteProfile, ThresholdSnapshot
from ..fit_parser.classifier import ActivityCategory


@dataclass(frozen=True, slots=True)
class ActivityLoadResult:
    load_tss: float
    load_method: Literal["power_tss", "hr_trimp_tss", "commute_duration_est", "srpe_fallback", "duration_default"]
    raw_banister_trimp: float | None


@dataclass(frozen=True, slots=True)
class DailyPmcRow:
    calendar_date: str
    daily_tss_total: float
    daily_tss_workout: float
    daily_tss_commute: float
    daily_tss_other: float
    workout_count: int
    commute_count: int
    ctl: float
    atl: float
    tsb_pre_activity: float
    tsb_end_of_day: float
    ctl_cycling_workout: float
    ramp_rate_7d: float | None
    ramp_rate_28d: float | None
    monotony_7d: float | None
    strain_7d: float | None


def _banister_coeffs(sex: Literal["male", "female"]) -> tuple[float, float]:
    return (0.64, 1.92) if sex == "male" else (0.86, 1.67)


def hrtss_from_raw_trimp(
    raw_trimp: float,
    *,
    rhr_bpm: int,
    hrmax_bpm: int,
    lthr_bpm: int,
    sex: Literal["male", "female"] = "male",
) -> float:
    """Convert raw Banister TRIMP into LTHR-normalized hrTSS (1h @ LTHR = 100 hrTSS)."""
    a, b = _banister_coeffs(sex)
    hr_span = max(float(hrmax_bpm - rhr_bpm), 20.0)
    lthr_frac = min(max((float(lthr_bpm) - float(rhr_bpm)) / hr_span, 0.3), 1.05)
    trimp_1h_at_lthr = 60.0 * lthr_frac * a * math.exp(b * lthr_frac)
    return round((raw_trimp / trimp_1h_at_lthr) * 100.0, 1) if trimp_1h_at_lthr > 0 else 0.0


def compute_banister_trimp_and_hrtss(
    hr_series_or_avg: NDArray[np.float64] | float,
    *,
    duration_sec: float,
    rhr_bpm: int,
    hrmax_bpm: int,
    lthr_bpm: int,
    sex: Literal["male", "female"] = "male",
) -> tuple[float, float]:
    """Compute raw Banister (1991) TRIMP and LTHR-normalized hrTSS (1h @ LTHR = 100 hrTSS)."""
    a, b = _banister_coeffs(sex)
    hr_span = max(float(hrmax_bpm - rhr_bpm), 20.0)

    if isinstance(hr_series_or_avg, np.ndarray):
        valid = hr_series_or_avg[np.isfinite(hr_series_or_avg) & (hr_series_or_avg > 35.0)]
        if len(valid) == 0:
            return 0.0, 0.0
        hrr_frac = np.clip((valid - float(rhr_bpm)) / hr_span, 0.0, 1.2)
        # Scale smoothly for minor HR dropouts, capped at 2.0s/sample to prevent inflation
        dt_sec = min(duration_sec / max(len(valid), 1), 2.0)
        dt_min = dt_sec / 60.0
        raw_trimp = float(np.sum(dt_min * hrr_frac * a * np.exp(b * hrr_frac)))
    else:
        hrr_f = min(max((float(hr_series_or_avg) - float(rhr_bpm)) / hr_span, 0.0), 1.2)
        raw_trimp = (duration_sec / 60.0) * hrr_f * a * math.exp(b * hrr_f)

    hrtss = hrtss_from_raw_trimp(
        raw_trimp,
        rhr_bpm=rhr_bpm,
        hrmax_bpm=hrmax_bpm,
        lthr_bpm=lthr_bpm,
        sex=sex,
    )
    return round(raw_trimp, 2), hrtss


def compute_activity_load(
    *,
    sport: str,
    activity_category: ActivityCategory,
    is_indoor: bool,
    moving_time_sec: float,
    normalized_power_w: float | None,
    hr_stream_moving: NDArray[np.float64] | None,
    avg_hr_bpm: float | None,
    rpe: float | None,
    daily_rhr_bpm: int | None,
    profile: AthleteProfile,
    thresholds: ThresholdSnapshot,
    precomputed_raw_trimp: float | None = None,
) -> ActivityLoadResult:
    """Compute unified TSS-equivalent load seamlessly bridging power, HR-only, and commutes."""
    hours = max(moving_time_sec, 0.0) / 3600.0
    default_mult = 1.0 if sport == "cycling" else profile.cross_training_load_multipliers.get("other", 0.75)
    sport_mult = profile.cross_training_load_multipliers.get(sport, default_mult)

    # 1. Commute protection: bypass noisy wrist optical HR when no power meter is present
    if activity_category == "commute" and not normalized_power_w:
        est = round(hours * profile.commute_handling.conservative_tss_per_hour, 1)
        return ActivityLoadResult(
            load_tss=est,
            load_method="commute_duration_est",
            raw_banister_trimp=None,
        )

    # 2. Power TSS (gold standard whenever power is available)
    ftp_w = thresholds.effective_ftp(is_indoor=is_indoor)
    if normalized_power_w and normalized_power_w > 0 and ftp_w > 0:
        if_val = normalized_power_w / ftp_w
        raw_tss = ((moving_time_sec * normalized_power_w * if_val) / (ftp_w * 3600.0)) * 100.0
        scaled_tss = raw_tss * (1.0 if sport == "cycling" else sport_mult)
        raw_trimp: float | None = None
        if hr_stream_moving is None and precomputed_raw_trimp is not None:
            raw_trimp = round(float(precomputed_raw_trimp), 2)
        elif hr_stream_moving is not None or avg_hr_bpm:
            rhr = daily_rhr_bpm or thresholds.resting_hr_default_bpm
            hr_in: NDArray[np.float64] | float = (
                hr_stream_moving if hr_stream_moving is not None else float(avg_hr_bpm or 0.0)
            )
            raw_trimp, _ = compute_banister_trimp_and_hrtss(
                hr_in,
                duration_sec=moving_time_sec,
                rhr_bpm=rhr,
                hrmax_bpm=thresholds.max_hr_bpm,
                lthr_bpm=thresholds.lthr_bpm,
                sex=profile.athlete.biological_sex,
            )
        return ActivityLoadResult(
            load_tss=round(scaled_tss, 1),
            load_method="power_tss",
            raw_banister_trimp=raw_trimp,
        )

    # 3. HR-only fallback: LTHR-normalized Banister TRIMP (hrTSS)
    if (
        (hr_stream_moving is None and precomputed_raw_trimp is not None and precomputed_raw_trimp > 0)
        or (hr_stream_moving is not None and np.any(np.isfinite(hr_stream_moving)))
        or (avg_hr_bpm and avg_hr_bpm > 40.0)
    ):
        rhr = daily_rhr_bpm or thresholds.resting_hr_default_bpm
        if hr_stream_moving is None and precomputed_raw_trimp is not None and precomputed_raw_trimp > 0:
            raw_trimp = round(float(precomputed_raw_trimp), 2)
            hrtss = hrtss_from_raw_trimp(
                raw_trimp,
                rhr_bpm=rhr,
                hrmax_bpm=thresholds.max_hr_bpm,
                lthr_bpm=thresholds.lthr_bpm,
                sex=profile.athlete.biological_sex,
            )
        else:
            hr_input: NDArray[np.float64] | float = (
                hr_stream_moving if hr_stream_moving is not None else float(avg_hr_bpm or 0.0)
            )
            raw_trimp, hrtss = compute_banister_trimp_and_hrtss(
                hr_input,
                duration_sec=moving_time_sec,
                rhr_bpm=rhr,
                hrmax_bpm=thresholds.max_hr_bpm,
                lthr_bpm=thresholds.lthr_bpm,
                sex=profile.athlete.biological_sex,
            )
        return ActivityLoadResult(
            load_tss=round(hrtss * sport_mult, 1),
            load_method="hr_trimp_tss",
            raw_banister_trimp=raw_trimp,
        )

    # 4. Session RPE fallback (when an explicit RPE note was saved)
    if rpe is not None and 1.0 <= rpe <= 10.0:
        approx_if = 0.35 + (rpe / 10.0) * 0.70  # RPE 5 -> IF 0.70 (~49 TSS/h), RPE 8 -> IF 0.91 (~83 TSS/h)
        srpe_tss = hours * (approx_if**2) * 100.0 * sport_mult
        return ActivityLoadResult(
            load_tss=round(srpe_tss, 1),
            load_method="srpe_fallback",
            raw_banister_trimp=None,
        )

    # 5. Conservative duration default (missing HR, power, and RPE)
    return ActivityLoadResult(
        load_tss=round(hours * 35.0 * sport_mult, 1),
        load_method="duration_default",
        raw_banister_trimp=None,
    )


def compute_pmc_series(
    daily_aggregates: dict[date, dict[str, float | int]],
    *,
    start_date: date,
    end_date: date,
    ctl_days: float = 42.0,
    atl_days: float = 7.0,
) -> list[DailyPmcRow]:
    """Compute continuous daily CTL, ATL, TSB, Ramp Rate, and Foster Monotony/Strain."""
    if end_date < start_date:
        return []

    rows: list[DailyPmcRow] = []
    ctl = 0.0
    atl = 0.0
    ctl_workout = 0.0
    ctl_history: list[float] = []
    tss_history: list[float] = []

    num_days = (end_date - start_date).days + 1
    for offset in range(num_days):
        cur_date = start_date + timedelta(days=offset)
        agg = daily_aggregates.get(cur_date)
        tss_workout = float(agg["workout_tss"]) if agg else 0.0
        tss_commute = float(agg["commute_tss"]) if agg else 0.0
        tss_other = float(agg["other_tss"]) if agg else 0.0
        tss_total = tss_workout + tss_commute + tss_other
        w_cnt = int(agg["workout_count"]) if agg else 0
        c_cnt = int(agg["commute_count"]) if agg else 0

        tsb_pre = ctl - atl
        ctl = ctl + (tss_total - ctl) / ctl_days
        atl = atl + (tss_total - atl) / atl_days
        ctl_workout = ctl_workout + (tss_workout - ctl_workout) / ctl_days
        tsb_eod = ctl - atl

        ctl_history.append(ctl)
        tss_history.append(tss_total)

        ramp_7d = round(ctl - ctl_history[-8], 2) if len(ctl_history) >= 8 else None
        ramp_28d = round((ctl - ctl_history[-29]) / 4.0, 2) if len(ctl_history) >= 29 else None

        monotony_7d: float | None = None
        strain_7d: float | None = None
        if len(tss_history) >= 7:
            w7 = np.array(tss_history[-7:], dtype=np.float64)
            sum7 = float(np.sum(w7))
            if sum7 > 0.0:
                mean7 = float(np.mean(w7))
                sd7 = float(np.std(w7, ddof=0))
                if sd7 > 1.0:
                    monotony_7d = round(min(mean7 / sd7, 10.0), 2)
                    strain_7d = round(sum7 * monotony_7d, 0)

        rows.append(
            DailyPmcRow(
                calendar_date=cur_date.isoformat(),
                daily_tss_total=round(tss_total, 1),
                daily_tss_workout=round(tss_workout, 1),
                daily_tss_commute=round(tss_commute, 1),
                daily_tss_other=round(tss_other, 1),
                workout_count=w_cnt,
                commute_count=c_cnt,
                ctl=round(ctl, 2),
                atl=round(atl, 2),
                tsb_pre_activity=round(tsb_pre, 2),
                tsb_end_of_day=round(tsb_eod, 2),
                ctl_cycling_workout=round(ctl_workout, 2),
                ramp_rate_7d=ramp_7d,
                ramp_rate_28d=ramp_28d,
                monotony_7d=monotony_7d,
                strain_7d=strain_7d,
            )
        )

    return rows
