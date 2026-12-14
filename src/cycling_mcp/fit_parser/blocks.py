"""GPS-free block segmentation: device laps, steady Z2 blocks, and outdoor climbs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .stream import FitStream1Hz, RawDeviceLap


@dataclass(frozen=True, slots=True)
class ActivityBlock:
    block_index: int
    block_source: str  # 'device_lap' | 'auto_steady_z2' | 'auto_climb'
    block_label: str
    start_offset_sec: float
    duration_sec: float
    distance_m: float | None
    elev_gain_m: float | None
    avg_grade_pct: float | None
    vam_m_per_h: float | None
    avg_power_w: float | None
    np_w: float | None
    w_per_kg: float | None
    avg_hr_bpm: float | None
    max_hr_bpm: int | None
    avg_cadence_rpm: float | None
    ef: float | None
    decoupling_pct: float | None
    end_hrr_60s_bpm: int | None
    avg_temp_c: float | None


def _rolling_30s_np(power_slice: NDArray[np.float64]) -> float | None:
    valid = power_slice[np.isfinite(power_slice)]
    if len(valid) == 0:
        return None
    if len(valid) < 30:
        return float(np.mean(valid))
    kernel = np.ones(30, dtype=np.float64) / 30.0
    r30 = np.convolve(valid, kernel, mode="valid")
    return float(np.power(np.mean(np.power(r30, 4)), 0.25))


def _segment_decoupling(
    power_slice: NDArray[np.float64],
    hr_slice: NDArray[np.float64],
) -> float | None:
    mask = np.isfinite(power_slice) & np.isfinite(hr_slice) & (hr_slice > 40.0)
    if np.sum(mask) < 300:
        return None
    p = power_slice[mask]
    h = hr_slice[mask]
    mid = len(p) // 2
    np1, np2 = _rolling_30s_np(p[:mid]), _rolling_30s_np(p[mid:])
    hr1, hr2 = float(np.mean(h[:mid])), float(np.mean(h[mid:]))
    if not np1 or not np2 or hr1 <= 0 or hr2 <= 0:
        return None
    ef1 = np1 / hr1
    ef2 = np2 / hr2
    if ef1 <= 0:
        return None
    return round(((ef1 - ef2) / ef1) * 100.0, 2)


def _end_hrr_60s(full_hr: NDArray[np.float64], end_idx: int) -> int | None:
    if end_idx + 60 >= len(full_hr) or end_idx < 5:
        return None
    start_window = full_hr[max(0, end_idx - 5) : end_idx + 1]
    valid_start = start_window[np.isfinite(start_window)]
    hr_after = full_hr[end_idx + 60]
    if len(valid_start) == 0 or not np.isfinite(hr_after):
        return None
    drop = int(round(float(np.mean(valid_start)) - float(hr_after)))
    return drop if drop > 0 else None


def _summarize_slice(
    stream: FitStream1Hz,
    lo: int,
    hi: int,
    *,
    block_index: int,
    block_source: str,
    block_label: str,
    weight_kg: float,
    is_indoor: bool,
) -> ActivityBlock:
    moving = stream.is_moving[lo:hi]
    dur_sec = float(np.sum(moving)) or float(hi - lo)

    dist_m: float | None = None
    if np.any(np.isfinite(stream.distance_m[lo:hi])):
        d_slice = stream.distance_m[lo:hi]
        valid_d = d_slice[np.isfinite(d_slice)]
        if len(valid_d) >= 2:
            dist_m = round(float(valid_d[-1] - valid_d[0]), 1)

    elev_gain: float | None = None
    avg_grade: float | None = None
    vam: float | None = None
    if not is_indoor and stream.has_altitude:
        alt_slice = stream.altitude_m[lo:hi]
        valid_alt = alt_slice[np.isfinite(alt_slice)]
        if len(valid_alt) >= 2:
            net_up = max(0.0, float(valid_alt[-1] - valid_alt[0]))
            pos_diffs = np.diff(valid_alt)
            gross_up = float(np.sum(pos_diffs[pos_diffs > 0.3]))
            elev_gain = round(max(net_up, min(gross_up, net_up * 1.35 + 5.0)), 1)
            if dist_m and dist_m >= 50.0:
                avg_grade = round(((float(valid_alt[-1] - valid_alt[0])) / dist_m) * 100.0, 2)
            if elev_gain >= 15.0 and dur_sec >= 60.0:
                vam = round(elev_gain / (dur_sec / 3600.0), 0)

    avg_p: float | None = None
    np_w: float | None = None
    w_kg: float | None = None
    if stream.has_power:
        p_mov = stream.power_w[lo:hi][moving]
        p_val = p_mov[np.isfinite(p_mov)]
        if len(p_val) > 0:
            avg_p = round(float(np.mean(p_val)), 1)
            np_calc = _rolling_30s_np(p_val)
            np_w = round(np_calc, 1) if np_calc is not None else avg_p
            w_kg = round((np_w or avg_p) / weight_kg, 2)

    avg_hr: float | None = None
    max_hr: int | None = None
    if stream.has_hr:
        h_slice = stream.hr_bpm[lo:hi][moving]
        h_val = h_slice[np.isfinite(h_slice)]
        if len(h_val) > 0:
            avg_hr = round(float(np.mean(h_val)), 1)
            max_hr = int(round(float(np.max(h_val))))

    avg_cad: float | None = None
    c_slice = stream.cadence_rpm[lo:hi][moving]
    c_ped = c_slice[np.isfinite(c_slice) & (c_slice > 0)]
    if len(c_ped) > 0:
        avg_cad = round(float(np.mean(c_ped)), 1)

    ef: float | None = None
    if np_w is not None and avg_hr is not None and avg_hr > 40.0:
        ef = round(np_w / avg_hr, 3)

    dec = (
        _segment_decoupling(stream.power_w[lo:hi][moving], stream.hr_bpm[lo:hi][moving])
        if (stream.has_power and stream.has_hr)
        else None
    )
    hrr60 = _end_hrr_60s(stream.hr_bpm, hi - 1) if stream.has_hr else None

    t_slice = stream.temp_c[lo:hi]
    t_val = t_slice[np.isfinite(t_slice)]
    avg_t = round(float(np.mean(t_val)), 1) if len(t_val) > 0 else None

    return ActivityBlock(
        block_index=block_index,
        block_source=block_source,
        block_label=block_label,
        start_offset_sec=float(lo),
        duration_sec=round(dur_sec, 1),
        distance_m=dist_m,
        elev_gain_m=elev_gain,
        avg_grade_pct=avg_grade,
        vam_m_per_h=vam,
        avg_power_w=avg_p,
        np_w=np_w,
        w_per_kg=w_kg,
        avg_hr_bpm=avg_hr,
        max_hr_bpm=max_hr,
        avg_cadence_rpm=avg_cad,
        ef=ef,
        decoupling_pct=dec,
        end_hrr_60s_bpm=hrr60,
        avg_temp_c=avg_t,
    )


def extract_activity_blocks(
    stream: FitStream1Hz | None,
    device_laps: list[RawDeviceLap],
    *,
    ftp_w: float,
    weight_kg: float,
    is_indoor: bool,
) -> tuple[list[ActivityBlock], list[tuple[int, int]]]:
    """Extract device laps, steady Z2 segments (also returned as index spans), and outdoor climbs."""
    blocks: list[ActivityBlock] = []
    steady_z2_spans: list[tuple[int, int]] = []

    if stream is None:
        for lap in device_laps[:20]:
            if lap.total_timer_time_sec < 15.0:
                continue
            np_v = lap.normalized_power_w or lap.avg_power_w
            ef_v = round(np_v / lap.avg_hr_bpm, 3) if (np_v and lap.avg_hr_bpm and lap.avg_hr_bpm > 40) else None
            blocks.append(
                ActivityBlock(
                    block_index=lap.lap_index,
                    block_source="device_lap",
                    block_label=f"Lap #{lap.lap_index}",
                    start_offset_sec=0.0,
                    duration_sec=round(lap.total_timer_time_sec, 1),
                    distance_m=lap.total_distance_m,
                    elev_gain_m=0.0 if is_indoor else lap.total_ascent_m,
                    avg_grade_pct=None,
                    vam_m_per_h=None,
                    avg_power_w=lap.avg_power_w,
                    np_w=np_v,
                    w_per_kg=round(np_v / weight_kg, 2) if np_v else None,
                    avg_hr_bpm=lap.avg_hr_bpm,
                    max_hr_bpm=lap.max_hr_bpm,
                    avg_cadence_rpm=lap.avg_cadence_rpm,
                    ef=ef_v,
                    decoupling_pct=None,
                    end_hrr_60s_bpm=None,
                    avg_temp_c=lap.avg_temp_c,
                )
            )
        return blocks, steady_z2_spans

    n = len(stream.elapsed_sec)

    # 1. Device laps (when between 2 and 20 meaningful laps exist)
    if 2 <= len(device_laps) <= 20:
        cursor = 0
        for lap in device_laps:
            span = max(1, int(round(lap.total_elapsed_time_sec)))
            lo = min(cursor, n - 1)
            hi = min(n, lo + span)
            cursor = hi
            if hi - lo >= 15:
                blocks.append(
                    _summarize_slice(
                        stream,
                        lo,
                        hi,
                        block_index=lap.lap_index,
                        block_source="device_lap",
                        block_label=f"Lap #{lap.lap_index}",
                        weight_kg=weight_kg,
                        is_indoor=is_indoor,
                    )
                )

    # 2. Auto-detected Steady Z2 segments (>=10 min continuous after 10 min warm-up)
    if stream.has_power and n >= 1200:
        z2_low = 0.56 * ftp_w
        z2_high = 0.75 * ftp_w
        p_clean = np.where(np.isfinite(stream.power_w), stream.power_w, 0.0)
        kernel = np.ones(30, dtype=np.float64) / 30.0
        p30 = np.convolve(np.pad(p_clean, (29, 0), mode="edge"), kernel, mode="valid")
        cad_ok = (~np.isfinite(stream.cadence_rpm)) | (stream.cadence_rpm >= 50.0)
        in_z2 = stream.is_moving & (p30 >= z2_low) & (p30 <= z2_high) & cad_ok

        # Forgive brief <= 15s micro-excursions (gear shifts / corners)
        in_z2_bridged = _bridge_short_gaps(in_z2, max_gap=15)
        warmup_offset = 600  # skip first 10 minutes
        z2_idx = 1
        for lo, hi in _find_true_runs(in_z2_bridged, min_len=600):
            adj_lo = max(lo, warmup_offset)
            if hi - adj_lo < 600:
                continue
            p_seg = stream.power_w[adj_lo:hi]
            avg_seg = float(np.nanmean(p_seg))
            np_seg = _rolling_30s_np(p_seg) or avg_seg
            vi_seg = (np_seg / avg_seg) if avg_seg > 0 else 9.9
            if vi_seg <= 1.08:
                steady_z2_spans.append((adj_lo, hi))
                blocks.append(
                    _summarize_slice(
                        stream,
                        adj_lo,
                        hi,
                        block_index=z2_idx,
                        block_source="auto_steady_z2",
                        block_label=f"Steady Z2 #{z2_idx}",
                        weight_kg=weight_kg,
                        is_indoor=is_indoor,
                    )
                )
                z2_idx += 1

    # 3. Auto-detected GPS-free Outdoor Climbs (>=500 m distance & >=4.0% avg grade)
    if not is_indoor and stream.has_altitude and np.any(np.isfinite(stream.grade_pct)):
        climbing_mask = stream.is_moving & np.isfinite(stream.grade_pct) & (stream.grade_pct >= 3.0)
        climbing_bridged = _bridge_short_gaps(climbing_mask, max_gap=20)
        climb_idx = 1
        for lo, hi in _find_true_runs(climbing_bridged, min_len=90):
            d_lo = stream.distance_m[lo]
            d_hi = stream.distance_m[hi - 1]
            a_lo = stream.altitude_m[lo]
            a_hi = stream.altitude_m[hi - 1]
            if not (np.isfinite(d_lo) and np.isfinite(d_hi) and np.isfinite(a_lo) and np.isfinite(a_hi)):
                continue
            dist_seg = float(d_hi - d_lo)
            gain_seg = float(a_hi - a_lo)
            if dist_seg >= 500.0 and gain_seg >= 25.0:
                avg_gr = (gain_seg / dist_seg) * 100.0
                if avg_gr >= 4.0:
                    label = f"Climb #{climb_idx} ({dist_seg / 1000.0:.2f} km @ {avg_gr:.1f}%)"
                    blocks.append(
                        _summarize_slice(
                            stream,
                            lo,
                            hi,
                            block_index=climb_idx,
                            block_source="auto_climb",
                            block_label=label,
                            weight_kg=weight_kg,
                            is_indoor=False,
                        )
                    )
                    climb_idx += 1

    return blocks, steady_z2_spans


def _bridge_short_gaps(mask: NDArray[np.bool_], *, max_gap: int) -> NDArray[np.bool_]:
    out = mask.copy()
    n = len(out)
    i = 0
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _find_true_runs(mask: NDArray[np.bool_], *, min_len: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if (j - i) >= min_len:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs
