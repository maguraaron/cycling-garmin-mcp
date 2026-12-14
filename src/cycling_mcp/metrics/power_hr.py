"""Power, heart rate, efficiency, decoupling, HRR, zones, and climber durability metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..config import AthleteProfile, ThresholdSnapshot
from ..fit_parser.blocks import ActivityBlock, extract_activity_blocks
from ..fit_parser.classifier import ActivityCategory
from ..fit_parser.stream import FitStream1Hz, ParsedFitActivity


@dataclass(slots=True)
class ComputedActivityMetrics:
    """All precomputed GPS-free physiological metrics for a single activity."""

    elapsed_time_sec: float
    moving_time_sec: float
    stop_ratio_pct: float
    stop_count: int
    distance_m: float | None
    elevation_gain_m: float  # Outdoor real elevation only (0.0 for indoor)
    elevation_loss_m: float | None
    virtual_elev_gain_m: float | None
    vam_m_per_h: float | None
    avg_speed_kmh: float | None
    work_kj: float | None
    kj_per_kg: float | None
    avg_temp_c: float | None
    max_temp_c: float | None

    has_power: bool
    has_hr: bool
    hr_quality_reliable: bool

    avg_hr_bpm: float | None
    max_hr_bpm: int | None
    avg_cadence_rpm: float | None
    max_cadence_rpm: int | None
    low_cadence_grind_pct: float | None

    avg_power_w: float | None = None
    max_power_w: int | None = None
    normalized_power_w: float | None = None
    w_per_kg_np: float | None = None
    intensity_factor: float | None = None
    variability_index: float | None = None
    avg_torque_nm: float | None = None

    mmp_5s_w: float | None = None
    mmp_60s_w: float | None = None
    mmp_300s_w: float | None = None
    mmp_1200s_w: float | None = None
    mmp_3600s_w: float | None = None
    mmp_300s_after_15kj_kg_w: float | None = None

    ef_overall: float | None = None
    ef_steady_z2: float | None = None
    z2_steady_duration_sec: float | None = None
    aerobic_decoupling_pct: float | None = None
    decoupling_valid: bool = False
    decoupling_note: str | None = None

    hrr_60s_bpm: int | None = None
    hrr_120s_bpm: int | None = None
    hrr_start_bpm: int | None = None
    hrr_method: str = "unavailable"

    hr_zones_sec: dict[str, int] | None = None
    power_zones_sec: dict[str, int] | None = None
    grade_dist_sec: dict[str, int] | None = None
    downsampled_profile: list[dict[str, Any]] = field(default_factory=list)
    blocks: list[ActivityBlock] = field(default_factory=list)

    garmin_ref_np_w: float | None = None
    garmin_ref_tss: float | None = None


def compute_normalized_power(active_power_1hz: NDArray[np.float64]) -> float | None:
    """Coggan Normalized Power: 30s rolling mean on 1 Hz active stream, 4th-power average."""
    valid = active_power_1hz[np.isfinite(active_power_1hz)]
    if len(valid) == 0:
        return None
    if len(valid) < 30:
        return float(np.mean(valid))
    kernel = np.ones(30, dtype=np.float64) / 30.0
    rolling_30 = np.convolve(valid, kernel, mode="valid")
    return float(np.power(np.mean(np.power(rolling_30, 4)), 0.25))


def compute_mmp_window(elapsed_power_1hz: NDArray[np.float64], window_sec: int) -> float | None:
    """Exact sliding-window Mean Maximal Power on elapsed 1 Hz stream (pauses = 0 W)."""
    n = len(elapsed_power_1hz)
    if n < window_sec or window_sec <= 0:
        return None
    p = np.where(np.isfinite(elapsed_power_1hz), elapsed_power_1hz, 0.0)
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(p, out=csum[1:])
    window_means = (csum[window_sec:] - csum[:-window_sec]) / float(window_sec)
    best = float(np.max(window_means))
    return round(best, 1) if best > 0.0 else None


def compute_durability_mmp_after_kj_per_kg(
    elapsed_power_1hz: NDArray[np.float64],
    *,
    weight_kg: float,
    threshold_kj_per_kg: float = 15.0,
    window_sec: int = 300,
) -> float | None:
    """Best `window_sec` power achieved strictly after cumulative work exceeds `15 kJ/kg`."""
    p = np.where(np.isfinite(elapsed_power_1hz), elapsed_power_1hz, 0.0)
    cum_kj = np.cumsum(p) / 1000.0
    target_kj = threshold_kj_per_kg * weight_kg
    crossed = np.flatnonzero(cum_kj >= target_kj)
    if len(crossed) == 0:
        return None
    start_idx = int(crossed[0])
    tail = p[start_idx:]
    if len(tail) < window_sec:
        return None
    return compute_mmp_window(tail, window_sec)


def compute_aerobic_decoupling(
    stream: FitStream1Hz,
) -> tuple[float | None, bool, str]:
    """Compute Pw:Hr (%) on core moving ride (trimming 10m warm-up & 5m cool-down when >=40m)."""
    if not (stream.has_power and stream.has_hr):
        return None, False, "missing_power_or_hr"

    mov_idx = np.flatnonzero(stream.is_moving)
    total_moving_sec = len(mov_idx)
    if total_moving_sec < 1200:
        return None, False, "too_short_under_20min"

    p_mov = stream.power_w[mov_idx]
    h_mov = stream.hr_bpm[mov_idx]
    valid_both = np.isfinite(p_mov) & np.isfinite(h_mov) & (h_mov > 40.0)
    coverage = float(np.sum(valid_both)) / float(total_moving_sec)
    if coverage < 0.90:
        return None, False, f"insufficient_sensor_coverage_{coverage:.2f}"

    if total_moving_sec >= 2400:
        core_lo = 600
        core_hi = total_moving_sec - 300
    else:
        core_lo = min(300, total_moving_sec // 6)
        core_hi = total_moving_sec - min(120, total_moving_sec // 10)

    p_core = p_mov[core_lo:core_hi]
    h_core = h_mov[core_lo:core_hi]
    mask = np.isfinite(p_core) & np.isfinite(h_core) & (h_core > 40.0)
    p_clean = p_core[mask]
    h_clean = h_core[mask]
    if len(p_clean) < 600:
        return None, False, "core_window_too_short"

    np_core = compute_normalized_power(p_clean)
    avg_p_core = float(np.mean(p_clean))
    if not np_core or avg_p_core <= 0:
        return None, False, "zero_power"

    vi_core = np_core / avg_p_core
    mid = len(p_clean) // 2
    np1 = compute_normalized_power(p_clean[:mid])
    np2 = compute_normalized_power(p_clean[mid:])
    hr1 = float(np.mean(h_clean[:mid]))
    hr2 = float(np.mean(h_clean[mid:]))
    if not np1 or not np2 or hr1 <= 0 or hr2 <= 0:
        return None, False, "invalid_half_averages"

    ef1 = np1 / hr1
    ef2 = np2 / hr2
    dec_pct = round(((ef1 - ef2) / ef1) * 100.0, 2)

    if total_moving_sec < 2400:
        return dec_pct, False, "under_40min_informational_only"
    if vi_core > 1.12:
        return dec_pct, False, f"invalid_non_steady_vi_{vi_core:.2f}"

    return dec_pct, True, "valid_steady"


def compute_heart_rate_recovery(
    stream: FitStream1Hz,
    *,
    ftp_w: float,
    lthr_bpm: int,
) -> tuple[int | None, int | None, int | None, str]:
    """Detect 60s and 120s HRR: prefer true `post_stop`, fallback to `in_ride_post_interval`."""
    if not stream.has_hr:
        return None, None, None, "unavailable"

    hr = stream.hr_bpm
    n = len(hr)
    z3_hr_floor = 0.90 * lthr_bpm
    z4_hr_floor = 0.94 * lthr_bpm

    # 1. Search for true `post_stop` windows (stopped for >=60s after sustained >=Z3 HR)
    stopped = ~stream.is_moving
    qualifying_stops: list[tuple[int, int | None, int]] = []  # (hrr60, hrr120, start_hr)
    i = 30
    while i < n - 60:
        if stopped[i] and not stopped[i - 1]:
            # Check continuous stop for at least 60s
            j = i
            while j < n and stopped[j]:
                j += 1
            rest_len = j - i
            if rest_len >= 60:
                sustained_hr = hr[max(0, i - 30) : i]
                sustained_valid = sustained_hr[np.isfinite(sustained_hr)]
                pre_hr = hr[max(0, i - 5) : i + 1]
                pre_valid = pre_hr[np.isfinite(pre_hr)]
                hr60 = hr[i + 60] if (i + 60 < n) else np.nan
                if (
                    len(sustained_valid) >= 10
                    and float(np.mean(sustained_valid)) >= z3_hr_floor
                    and len(pre_valid) >= 3
                    and np.isfinite(hr60)
                ):
                    start_bpm = float(np.mean(pre_valid))
                    if start_bpm >= z3_hr_floor:
                        drop60 = int(round(start_bpm - float(hr60)))
                        drop120: int | None = None
                        if rest_len >= 120 and (i + 120 < n) and np.isfinite(hr[i + 120]):
                            d120 = int(round(start_bpm - float(hr[i + 120])))
                            if d120 > 0:
                                drop120 = d120
                        if drop60 > 0:
                            qualifying_stops.append((drop60, drop120, int(round(start_bpm))))
            i = max(i + 1, j)
        else:
            i += 1

    if qualifying_stops:
        # Prefer the last qualifying stop (end-of-workout recovery) over mid-ride outliers
        last_stop = qualifying_stops[-1]
        return last_stop[0], last_stop[1], last_stop[2], "post_stop"

    # 2. Fallback: `in_ride_post_interval` (after >=60s high intensity into >=60s Z1 <=55% FTP)
    if stream.has_power:
        p = stream.power_w
        high_effort = stream.is_moving & (
            (np.isfinite(p) & (p >= 0.91 * ftp_w)) | (np.isfinite(hr) & (hr >= z4_hr_floor))
        )
        easy_spin = stream.is_moving & np.isfinite(p) & (p <= 0.55 * ftp_w)
        iv_candidates: list[tuple[int, int | None, int]] = []
        i = 60
        while i < n - 60:
            if easy_spin[i] and not easy_spin[i - 1] and np.sum(high_effort[i - 60 : i]) >= 45:
                j = i
                while j < n and easy_spin[j]:
                    j += 1
                rec_len = j - i
                if rec_len >= 60 and np.isfinite(hr[i + 60]):
                    pre_valid = hr[i - 5 : i + 1][np.isfinite(hr[i - 5 : i + 1])]
                    if len(pre_valid) >= 3:
                        start_bpm = float(np.mean(pre_valid))
                        drop60 = int(round(start_bpm - float(hr[i + 60])))
                        drop120 = None
                        if rec_len >= 120 and (i + 120 < n) and np.isfinite(hr[i + 120]):
                            d120 = int(round(start_bpm - float(hr[i + 120])))
                            if d120 > 0:
                                drop120 = d120
                        if drop60 > 0:
                            iv_candidates.append((drop60, drop120, int(round(start_bpm))))
                i = max(i + 1, j)
            else:
                i += 1
        if iv_candidates:
            # Select median candidate by 60s drop to eliminate upward max-selection bias
            iv_sorted = sorted(iv_candidates, key=lambda item: item[0])
            med = iv_sorted[len(iv_sorted) // 2]
            return med[0], med[1], med[2], "in_ride_post_interval"

    return None, None, None, "unavailable"


def compute_activity_metrics(
    parsed_fit: ParsedFitActivity | None,
    *,
    api_summary: dict[str, Any] | None,
    profile: AthleteProfile,
    thresholds: ThresholdSnapshot,
    activity_category: ActivityCategory,
    is_indoor: bool,
) -> ComputedActivityMetrics:
    """Compute complete GPS-free physiological metrics from `.FIT` (preferred) or API summary."""
    ftp_w = thresholds.effective_ftp(is_indoor=is_indoor)
    weight_kg = thresholds.weight_kg
    lthr_bpm = thresholds.lthr_bpm

    # Commutes without external chest strap have unreliable wrist optical HR
    hr_sensor = parsed_fit.hr_sensor_source if parsed_fit is not None else "unknown"
    is_commute = activity_category == "commute"
    hr_reliable = not (is_commute and hr_sensor != "external_strap")

    if parsed_fit is not None and parsed_fit.stream is not None:
        return _compute_from_stream(
            parsed_fit,
            profile=profile,
            ftp_w=ftp_w,
            weight_kg=weight_kg,
            lthr_bpm=lthr_bpm,
            is_indoor=is_indoor,
            is_commute=is_commute,
            hr_reliable=hr_reliable,
        )

    return _compute_from_summary_only(
        parsed_fit=parsed_fit,
        api_summary=api_summary or {},
        ftp_w=ftp_w,
        weight_kg=weight_kg,
        is_indoor=is_indoor,
        is_commute=is_commute,
        hr_reliable=hr_reliable,
    )


def _compute_from_stream(
    parsed: ParsedFitActivity,
    *,
    profile: AthleteProfile,
    ftp_w: float,
    weight_kg: float,
    lthr_bpm: int,
    is_indoor: bool,
    is_commute: bool,
    hr_reliable: bool,
) -> ComputedActivityMetrics:
    assert parsed.stream is not None
    st = parsed.stream
    mov = st.is_moving

    elapsed_sec = max(parsed.elapsed_time_sec, 1.0)
    moving_sec = max(min(parsed.moving_time_sec, elapsed_sec), 1.0)
    stop_ratio_pct = round(max(0.0, (1.0 - (moving_sec / elapsed_sec)) * 100.0), 1)

    raw_elev = parsed.elevation_gain_m or 0.0
    outdoor_elev = 0.0 if is_indoor else round(raw_elev, 1)
    virtual_elev = round(raw_elev, 1) if (is_indoor and raw_elev > 0.0) else None
    elev_loss = None if is_indoor else parsed.elevation_loss_m

    dist_m = parsed.distance_m
    avg_speed_kmh = (
        round((dist_m / 1000.0) / (moving_sec / 3600.0), 2) if (dist_m and dist_m > 0 and moving_sec > 0) else None
    )
    vam = (
        round(outdoor_elev / (moving_sec / 3600.0), 0)
        if (not is_indoor and outdoor_elev >= 100.0 and moving_sec >= 600.0)
        else None
    )

    work_kj = parsed.work_kj
    kj_per_kg = round(work_kj / weight_kg, 2) if work_kj is not None else None

    # Heart rate & cadence
    avg_hr: float | None = None
    max_hr: int | None = None
    if st.has_hr:
        hr_mov = st.hr_bpm[mov]
        hr_val = hr_mov[np.isfinite(hr_mov)]
        if len(hr_val) > 0:
            avg_hr = round(float(np.mean(hr_val)), 1)
            max_hr = int(round(float(np.max(hr_val)))) if hr_reliable else None

    avg_cad: float | None = None
    max_cad: int | None = None
    low_cad_pct: float | None = None
    cad_mov = st.cadence_rpm[mov]
    cad_ped = cad_mov[np.isfinite(cad_mov) & (cad_mov > 0)]
    if len(cad_ped) > 0:
        avg_cad = round(float(np.mean(cad_ped)), 1)
        max_cad = int(round(float(np.max(cad_ped))))

    # Power metrics
    avg_p: float | None = None
    max_p: int | None = None
    np_w: float | None = None
    w_kg_np: float | None = None
    if_val: float | None = None
    vi_val: float | None = None
    avg_torque: float | None = None
    mmp_5: float | None = None
    mmp_60: float | None = None
    mmp_300: float | None = None
    mmp_1200: float | None = None
    mmp_3600: float | None = None
    mmp_300_dur: float | None = None
    p_zones: dict[str, int] | None = None

    if st.has_power:
        p_mov = st.power_w[mov]
        p_val = p_mov[np.isfinite(p_mov)]
        if len(p_val) > 0:
            avg_p = round(float(np.mean(p_val)), 1)
            max_p = int(round(float(np.max(p_val))))
            np_raw = compute_normalized_power(p_val)
            np_w = round(np_raw, 1) if np_raw is not None else avg_p
            w_kg_np = round(np_w / weight_kg, 2)
            if_val = round(np_w / ftp_w, 3)
            vi_val = round(np_w / avg_p, 3) if avg_p > 0 else None

            # Torque (Nm) & low-cadence grinding (<65 rpm while producing >=55% FTP)
            ped_mask = (
                mov
                & np.isfinite(st.power_w)
                & (st.power_w > 10.0)
                & np.isfinite(st.cadence_rpm)
                & (st.cadence_rpm >= 30.0)
            )
            if np.any(ped_mask):
                torques = (st.power_w[ped_mask] * 60.0) / (2.0 * math.pi * st.cadence_rpm[ped_mask])
                avg_torque = round(float(np.mean(torques)), 1)
                loaded_ped = ped_mask & (st.power_w >= 0.55 * ftp_w)
                if np.any(loaded_ped):
                    grind = loaded_ped & (st.cadence_rpm < 65.0)
                    low_cad_pct = round((float(np.sum(grind)) / float(np.sum(loaded_ped))) * 100.0, 1)

            mmp_5 = compute_mmp_window(st.power_w, 5)
            mmp_60 = compute_mmp_window(st.power_w, 60)
            mmp_300 = compute_mmp_window(st.power_w, 300)
            mmp_1200 = compute_mmp_window(st.power_w, 1200)
            mmp_3600 = compute_mmp_window(st.power_w, 3600)
            mmp_300_dur = compute_durability_mmp_after_kj_per_kg(
                st.power_w,
                weight_kg=weight_kg,
                threshold_kj_per_kg=15.0,
                window_sec=300,
            )
            p_zones = _compute_power_zones_sec(p_val, profile.power_zone_bounds_watts(ftp_w))

    blocks, z2_spans = extract_activity_blocks(
        st,
        parsed.laps,
        ftp_w=ftp_w,
        weight_kg=weight_kg,
        is_indoor=is_indoor,
    )

    ef_all: float | None = None
    ef_z2: float | None = None
    z2_dur_sec: float | None = None
    dec_pct: float | None = None
    dec_valid = False
    dec_note: str | None = None
    hrr60: int | None = None
    hrr120: int | None = None
    hrr_start: int | None = None
    hrr_method = "unavailable"
    hr_zones: dict[str, int] | None = None

    if not is_commute and hr_reliable and st.has_hr:
        hr_mov_valid = st.hr_bpm[mov][np.isfinite(st.hr_bpm[mov])]
        if len(hr_mov_valid) > 0:
            hr_zones = _compute_hr_zones_sec(hr_mov_valid, profile.hr_zone_bounds_bpm(lthr_bpm))

        if st.has_power and np_w and avg_hr and avg_hr > 40.0:
            ef_all = round(np_w / avg_hr, 3)

            if z2_spans:
                # Concatenate Z2 steady spans trimming first 30s of each span for HR lag
                p_z2_parts: list[NDArray[np.float64]] = []
                h_z2_parts: list[NDArray[np.float64]] = []
                for lo, hi in z2_spans:
                    lag_lo = min(lo + 30, hi)
                    mask = np.isfinite(st.power_w[lag_lo:hi]) & np.isfinite(st.hr_bpm[lag_lo:hi])
                    if np.sum(mask) >= 60:
                        p_z2_parts.append(st.power_w[lag_lo:hi][mask])
                        h_z2_parts.append(st.hr_bpm[lag_lo:hi][mask])
                if p_z2_parts:
                    p_z2_all = np.concatenate(p_z2_parts)
                    h_z2_all = np.concatenate(h_z2_parts)
                    np_z2 = compute_normalized_power(p_z2_all)
                    hr_z2 = float(np.mean(h_z2_all))
                    if np_z2 and hr_z2 > 40.0:
                        ef_z2 = round(np_z2 / hr_z2, 3)
                        z2_dur_sec = float(len(p_z2_all))

            dec_pct, dec_valid, dec_note = compute_aerobic_decoupling(st)

        hrr60, hrr120, hrr_start, hrr_method = compute_heart_rate_recovery(
            st,
            ftp_w=ftp_w,
            lthr_bpm=lthr_bpm,
        )
    elif is_commute:
        dec_note = "excluded_commute"

    grade_dist = _compute_grade_dist_sec(st.grade_pct[mov], is_indoor=is_indoor)
    downsampled = _build_downsampled_profile(st, is_indoor=is_indoor, target_points=60)

    return ComputedActivityMetrics(
        elapsed_time_sec=round(elapsed_sec, 1),
        moving_time_sec=round(moving_sec, 1),
        stop_ratio_pct=stop_ratio_pct,
        stop_count=parsed.stop_count,
        distance_m=dist_m,
        elevation_gain_m=outdoor_elev,
        elevation_loss_m=elev_loss,
        virtual_elev_gain_m=virtual_elev,
        vam_m_per_h=vam,
        avg_speed_kmh=avg_speed_kmh,
        work_kj=work_kj,
        kj_per_kg=kj_per_kg,
        avg_temp_c=parsed.avg_temp_c,
        max_temp_c=parsed.max_temp_c,
        has_power=st.has_power,
        has_hr=st.has_hr,
        hr_quality_reliable=hr_reliable,
        avg_hr_bpm=avg_hr,
        max_hr_bpm=max_hr,
        avg_cadence_rpm=avg_cad,
        max_cadence_rpm=max_cad,
        low_cadence_grind_pct=low_cad_pct,
        avg_power_w=avg_p,
        max_power_w=max_p,
        normalized_power_w=np_w,
        w_per_kg_np=w_kg_np,
        intensity_factor=if_val,
        variability_index=vi_val,
        avg_torque_nm=avg_torque,
        mmp_5s_w=mmp_5,
        mmp_60s_w=mmp_60,
        mmp_300s_w=mmp_300,
        mmp_1200s_w=mmp_1200,
        mmp_3600s_w=mmp_3600,
        mmp_300s_after_15kj_kg_w=mmp_300_dur,
        ef_overall=ef_all,
        ef_steady_z2=ef_z2,
        z2_steady_duration_sec=z2_dur_sec,
        aerobic_decoupling_pct=dec_pct,
        decoupling_valid=dec_valid,
        decoupling_note=dec_note,
        hrr_60s_bpm=hrr60,
        hrr_120s_bpm=hrr120,
        hrr_start_bpm=hrr_start,
        hrr_method=hrr_method,
        hr_zones_sec=hr_zones,
        power_zones_sec=p_zones,
        grade_dist_sec=grade_dist,
        downsampled_profile=downsampled,
        blocks=blocks if not is_commute else [],
        garmin_ref_np_w=parsed.garmin_ref_np_w,
        garmin_ref_tss=parsed.garmin_ref_tss,
    )


def _compute_from_summary_only(
    *,
    parsed_fit: ParsedFitActivity | None,
    api_summary: dict[str, Any],
    ftp_w: float,
    weight_kg: float,
    is_indoor: bool,
    is_commute: bool,
    hr_reliable: bool,
) -> ComputedActivityMetrics:
    """Fallback when an activity has Garmin API summary JSON but no downloadable `.FIT` stream."""

    def num(key: str) -> float | None:
        v = api_summary.get(key)
        if v is None or isinstance(v, bool):
            return None
        try:
            f = float(v)
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    elapsed = (
        parsed_fit.elapsed_time_sec
        if parsed_fit and parsed_fit.elapsed_time_sec > 0
        else (num("elapsedDuration") or num("duration") or 1.0)
    )
    moving = (
        parsed_fit.moving_time_sec
        if parsed_fit and parsed_fit.moving_time_sec > 0
        else (num("movingDuration") or num("duration") or elapsed)
    )
    moving = min(moving, elapsed)
    stop_ratio = round(max(0.0, (1.0 - (moving / max(elapsed, 1.0))) * 100.0), 1)

    dist = parsed_fit.distance_m if (parsed_fit and parsed_fit.distance_m is not None) else num("distance")
    raw_elev = (
        parsed_fit.elevation_gain_m
        if (parsed_fit and parsed_fit.elevation_gain_m is not None)
        else (num("elevationGain") or 0.0)
    )
    outdoor_elev = 0.0 if is_indoor else round(raw_elev, 1)
    virtual_elev = round(raw_elev, 1) if (is_indoor and raw_elev > 0.0) else None

    avg_p = num("avgPower") or num("averagePower")
    max_p_f = num("maxPower")
    np_w = num("normPower") or num("normalizedPower")
    has_power = avg_p is not None and avg_p > 0.0

    avg_hr = num("averageHR")
    max_hr_f = num("maxHR")
    has_hr = avg_hr is not None and avg_hr > 0.0

    work_kj = (
        parsed_fit.work_kj
        if (parsed_fit and parsed_fit.work_kj is not None)
        else (round((avg_p * moving) / 1000.0, 1) if avg_p else None)
    )

    if_val = round(np_w / ftp_w, 3) if (has_power and np_w) else None
    vi_val = round(np_w / avg_p, 3) if (has_power and np_w and avg_p and avg_p > 0) else None
    ef_all = (
        round(np_w / avg_hr, 3)
        if (not is_commute and hr_reliable and has_power and np_w and avg_hr and avg_hr > 40)
        else None
    )

    return ComputedActivityMetrics(
        elapsed_time_sec=round(elapsed, 1),
        moving_time_sec=round(moving, 1),
        stop_ratio_pct=stop_ratio,
        stop_count=parsed_fit.stop_count if parsed_fit else 0,
        distance_m=round(dist, 1) if dist is not None else None,
        elevation_gain_m=outdoor_elev,
        elevation_loss_m=None if is_indoor else num("elevationLoss"),
        virtual_elev_gain_m=virtual_elev,
        vam_m_per_h=None,
        avg_speed_kmh=round((dist / 1000.0) / (moving / 3600.0), 2) if (dist and moving > 0) else None,
        work_kj=work_kj,
        kj_per_kg=round(work_kj / weight_kg, 2) if work_kj else None,
        avg_temp_c=num("averageTemperature"),
        max_temp_c=num("maxTemperature"),
        has_power=has_power,
        has_hr=has_hr,
        hr_quality_reliable=hr_reliable,
        avg_hr_bpm=round(avg_hr, 1) if avg_hr else None,
        max_hr_bpm=int(round(max_hr_f)) if (max_hr_f and hr_reliable) else None,
        avg_cadence_rpm=num("averageBikingCadenceInRevPerMinute"),
        max_cadence_rpm=(int(round(c)) if (c := num("maxBikingCadenceInRevPerMinute")) is not None else None),
        low_cadence_grind_pct=None,
        avg_power_w=round(avg_p, 1) if avg_p else None,
        max_power_w=int(round(max_p_f)) if max_p_f else None,
        normalized_power_w=round(np_w, 1) if np_w else None,
        w_per_kg_np=round(np_w / weight_kg, 2) if (has_power and np_w) else None,
        intensity_factor=if_val,
        variability_index=vi_val,
        mmp_5s_w=num("maxAvgPower_5"),
        mmp_60s_w=num("maxAvgPower_60"),
        mmp_300s_w=num("maxAvgPower_300"),
        mmp_1200s_w=num("maxAvgPower_1200"),
        mmp_3600s_w=num("maxAvgPower_3600"),
        ef_overall=ef_all,
        decoupling_valid=False,
        decoupling_note="no_fit_stream",
        garmin_ref_np_w=num("normPower"),
        garmin_ref_tss=num("trainingStressScore"),
    )


def _compute_power_zones_sec(
    moving_power: NDArray[np.float64],
    bounds: dict[str, tuple[float, float]],
) -> dict[str, int]:
    result: dict[str, int] = {"coasting": int(np.sum(moving_power < 5.0))}
    pedaling = moving_power[moving_power >= 5.0]
    items = list(bounds.items())
    for idx, (zname, (_lo, hi)) in enumerate(items):
        if idx == 0:
            cnt = int(np.sum(pedaling <= hi))
        elif idx == len(items) - 1:
            cnt = int(np.sum(pedaling > items[idx - 1][1][1]))
        else:
            prev_hi = items[idx - 1][1][1]
            cnt = int(np.sum((pedaling > prev_hi) & (pedaling <= hi)))
        result[zname] = cnt
    return result


def _compute_hr_zones_sec(
    moving_hr: NDArray[np.float64],
    bounds: dict[str, tuple[float, float]],
) -> dict[str, int]:
    result: dict[str, int] = {}
    items = list(bounds.items())
    for idx, (zname, (_lo, hi)) in enumerate(items):
        if idx == 0:
            cnt = int(np.sum(moving_hr <= hi))
        elif idx == len(items) - 1:
            cnt = int(np.sum(moving_hr > items[idx - 1][1][1]))
        else:
            prev_hi = items[idx - 1][1][1]
            cnt = int(np.sum((moving_hr > prev_hi) & (moving_hr <= hi)))
        result[zname] = cnt
    return result


def _compute_grade_dist_sec(
    moving_grade: NDArray[np.float64],
    *,
    is_indoor: bool,
) -> dict[str, int] | None:
    if is_indoor:
        return None
    g = moving_grade[np.isfinite(moving_grade)]
    if len(g) == 0:
        return None
    return {
        "descent_lt_-3": int(np.sum(g < -3.0)),
        "flat_-3_to_1": int(np.sum((g >= -3.0) & (g < 1.0))),
        "rolling_1_4": int(np.sum((g >= 1.0) & (g < 4.0))),
        "climb_4_8": int(np.sum((g >= 4.0) & (g < 8.0))),
        "steep_8_12": int(np.sum((g >= 8.0) & (g < 12.0))),
        "wall_gt_12": int(np.sum(g >= 12.0)),
    }


def _build_downsampled_profile(
    stream: FitStream1Hz,
    *,
    is_indoor: bool,
    target_points: int = 60,
) -> list[dict[str, Any]]:
    """Build ~60-point GPS-free profile with relative altitude (`rel_alt_m = alt - alt_0`)."""
    n = len(stream.elapsed_sec)
    if n < 10:
        return []
    buckets = min(target_points, n)
    edges = np.linspace(0, n, buckets + 1, dtype=np.int64)

    base_alt: float | None = None
    if not is_indoor and stream.has_altitude:
        valid_alts = stream.altitude_m[np.isfinite(stream.altitude_m)]
        if len(valid_alts) > 0:
            base_alt = float(valid_alts[0])

    samples: list[dict[str, Any]] = []
    for idx in range(buckets):
        lo, hi = int(edges[idx]), int(edges[idx + 1])
        if hi <= lo:
            continue
        pt: dict[str, Any] = {"min": round(((lo + hi) / 2.0) / 60.0, 1)}
        d_val = stream.distance_m[lo:hi][np.isfinite(stream.distance_m[lo:hi])]
        if len(d_val) > 0:
            pt["km"] = round(float(d_val[-1]) / 1000.0, 2)
        if base_alt is not None:
            a_val = stream.altitude_m[lo:hi][np.isfinite(stream.altitude_m[lo:hi])]
            if len(a_val) > 0:
                pt["rel_alt_m"] = round(float(np.mean(a_val)) - base_alt, 1)
            g_val = stream.grade_pct[lo:hi][np.isfinite(stream.grade_pct[lo:hi])]
            if len(g_val) > 0:
                pt["grade_pct"] = round(float(np.mean(g_val)), 1)
        if stream.has_power:
            p_val = stream.power_w[lo:hi][np.isfinite(stream.power_w[lo:hi])]
            if len(p_val) > 0:
                pt["w"] = int(round(float(np.mean(p_val))))
        if stream.has_hr:
            h_val = stream.hr_bpm[lo:hi][np.isfinite(stream.hr_bpm[lo:hi])]
            if len(h_val) > 0:
                pt["hr"] = int(round(float(np.mean(h_val))))
        samples.append(pt)
    return samples


def verify_against_garmin_reference(
    computed_np_w: float | None,
    garmin_ref_np_w: float | None,
    *,
    tolerance_pct: float = 2.0,
) -> dict[str, Any] | None:
    """Compare locally computed NP against Garmin `.FIT` session reference NP."""
    if not computed_np_w or not garmin_ref_np_w or garmin_ref_np_w <= 0:
        return None
    diff_pct = abs(computed_np_w - garmin_ref_np_w) / garmin_ref_np_w * 100.0
    return {
        "computed_np_w": computed_np_w,
        "garmin_ref_np_w": garmin_ref_np_w,
        "diff_pct": round(diff_pct, 2),
        "within_tolerance": diff_pct <= tolerance_pct,
    }
