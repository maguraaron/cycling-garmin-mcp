"""GPS-stripped .FIT binary parser and 1 Hz stream normalizer.

Privacy firewall: `fitdecode` reads raw `.FIT` frames in memory and `_get_allowed_record_fields`
immediately discards all non-allowlisted fields (latitude, longitude, bounding-box semicircles,
and course point names) so GPS coordinates never enter Python stream arrays, SQLite, or MCP
responses. Raw `.FIT` files remain solely in the local `data/fit_cache/` directory.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import fitdecode
import numpy as np
from numpy.typing import NDArray

ALLOWED_RECORD_FIELDS: frozenset[str] = frozenset(
    {
        "timestamp",
        "distance",
        "enhanced_altitude",
        "altitude",
        "heart_rate",
        "power",
        "cadence",
        "temperature",
        "enhanced_speed",
        "speed",
    }
)

MAX_VALID_POWER_W = 1800.0
MAX_INTERPOLATE_GAP_SEC = 15
MIN_MOVING_SPEED_MPS = 0.8


@dataclass(frozen=True, slots=True)
class RawDeviceLap:
    """GPS-free lap metadata extracted from `.FIT` `lap` messages."""

    lap_index: int
    start_time_utc: datetime | None
    total_elapsed_time_sec: float
    total_timer_time_sec: float
    total_distance_m: float | None
    total_ascent_m: float | None
    avg_power_w: float | None
    normalized_power_w: float | None
    avg_hr_bpm: float | None
    max_hr_bpm: int | None
    avg_cadence_rpm: float | None
    avg_temp_c: float | None


@dataclass(slots=True)
class FitStream1Hz:
    """1 Hz uniform elapsed-time grid of GPS-free activity streams."""

    start_time_utc: datetime
    elapsed_sec: NDArray[np.int64]
    is_moving: NDArray[np.bool_]
    power_w: NDArray[np.float64]
    hr_bpm: NDArray[np.float64]
    cadence_rpm: NDArray[np.float64]
    distance_m: NDArray[np.float64]
    altitude_m: NDArray[np.float64]
    grade_pct: NDArray[np.float64]
    temp_c: NDArray[np.float64]
    has_power: bool
    has_hr: bool
    has_altitude: bool


@dataclass(slots=True)
class ParsedFitActivity:
    """Complete GPS-free extraction result from a `.FIT` file."""

    sport: str | None
    sub_sport: str | None
    recording_device: str | None
    hr_sensor_source: str  # 'external_strap' | 'wrist_optical' | 'unknown' | 'none'
    start_time_utc: datetime | None
    elapsed_time_sec: float
    moving_time_sec: float
    stop_count: int
    distance_m: float | None
    elevation_gain_m: float | None
    elevation_loss_m: float | None
    work_kj: float | None
    avg_temp_c: float | None
    max_temp_c: float | None
    garmin_ref_np_w: float | None
    garmin_ref_tss: float | None
    laps: list[RawDeviceLap] = field(default_factory=list)
    stream: FitStream1Hz | None = None


def _to_utc(dt: Any) -> datetime | None:
    if not isinstance(dt, datetime):
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _get_allowed_record_fields(frame: fitdecode.FitDataMessage) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field_data in frame.fields:
        if field_data.name in ALLOWED_RECORD_FIELDS and field_data.value is not None:
            out[field_data.name] = field_data.value
    return out


def _get_field(frame: fitdecode.FitDataMessage, name: str) -> Any:
    for f in frame.fields:
        if f.name == name:
            return f.value
    return None


def parse_fit_bytes(
    fit_bytes: bytes,
    *,
    athlete_ftp_w: float | None = None,
    athlete_hrmax_bpm: int | None = None,
) -> ParsedFitActivity:
    """Parse raw `.FIT` bytes into sanitized 1 Hz streams, discarding all GPS fields before storage."""
    raw_records: list[dict[str, Any]] = []
    stop_timestamps: list[float] = []
    laps: list[RawDeviceLap] = []

    sport: str | None = None
    sub_sport: str | None = None
    manufacturer: str | None = None
    product_name: str | None = None
    found_external_hr_strap = False
    found_local_optical_hr = False

    session_start_utc: datetime | None = None
    session_elapsed_sec: float | None = None
    session_timer_sec: float | None = None
    session_distance_m: float | None = None
    session_ascent_m: float | None = None
    session_descent_m: float | None = None
    session_work_j: float | None = None
    session_avg_temp_c: float | None = None
    session_max_temp_c: float | None = None
    garmin_ref_np_w: float | None = None
    garmin_ref_tss: float | None = None

    with fitdecode.FitReader(
        io.BytesIO(fit_bytes),
        error_handling=fitdecode.ErrorHandling.WARN,
    ) as reader:
        for frame in reader:
            if not isinstance(frame, fitdecode.FitDataMessage):
                continue

            mname = frame.name
            if mname == "record":
                rec = _get_allowed_record_fields(frame)
                ts = _to_utc(rec.get("timestamp"))
                if ts is not None:
                    rec["ts_epoch"] = ts.timestamp()
                    raw_records.append(rec)

            elif mname == "event":
                ev = str(_get_field(frame, "event") or "").lower()
                ev_type = str(_get_field(frame, "event_type") or "").lower()
                ts = _to_utc(_get_field(frame, "timestamp"))
                if ts is not None and "timer" in ev and "stop" in ev_type:
                    stop_timestamps.append(ts.timestamp())

            elif mname == "file_id":
                m = _get_field(frame, "manufacturer")
                p = (
                    _get_field(frame, "garmin_product")
                    or _get_field(frame, "product_name")
                    or _get_field(frame, "product")
                )
                if m is not None and manufacturer is None:
                    manufacturer = str(m).lower()
                if p is not None and product_name is None:
                    product_name = str(p).lower()

            elif mname == "device_info":
                dev_type = str(
                    _get_field(frame, "antplus_device_type")
                    or _get_field(frame, "ble_device_type")
                    or _get_field(frame, "device_type")
                    or ""
                ).lower()
                src_type = str(_get_field(frame, "source_type") or "").lower()
                dev_idx = _get_field(frame, "device_index")
                if dev_idx in (0, "creator") and product_name is None:
                    p = _get_field(frame, "garmin_product") or _get_field(frame, "product_name")
                    if p is not None:
                        product_name = str(p).lower()
                if dev_type in ("heart_rate", "120"):
                    if src_type in ("antplus", "bluetooth_low_energy", "1", "3"):
                        found_external_hr_strap = True
                    elif src_type in ("local", "5"):
                        found_local_optical_hr = True

            elif mname == "lap":
                laps.append(
                    RawDeviceLap(
                        lap_index=len(laps) + 1,
                        start_time_utc=_to_utc(_get_field(frame, "start_time")),
                        total_elapsed_time_sec=_safe_float(_get_field(frame, "total_elapsed_time")) or 0.0,
                        total_timer_time_sec=_safe_float(_get_field(frame, "total_timer_time")) or 0.0,
                        total_distance_m=_safe_float(_get_field(frame, "total_distance")),
                        total_ascent_m=_safe_float(_get_field(frame, "total_ascent")),
                        avg_power_w=_safe_float(_get_field(frame, "avg_power")),
                        normalized_power_w=_safe_float(_get_field(frame, "normalized_power")),
                        avg_hr_bpm=_safe_float(_get_field(frame, "avg_heart_rate")),
                        max_hr_bpm=(
                            int(v) if (v := _safe_float(_get_field(frame, "max_heart_rate"))) is not None else None
                        ),
                        avg_cadence_rpm=_safe_float(_get_field(frame, "avg_cadence")),
                        avg_temp_c=_safe_float(_get_field(frame, "avg_temperature")),
                    )
                )

            elif mname == "session":
                sp = _get_field(frame, "sport")
                ssp = _get_field(frame, "sub_sport")
                if sp is not None:
                    sport = str(sp).lower()
                if ssp is not None and str(ssp).lower() not in ("generic", "0", "none"):
                    sub_sport = str(ssp).lower()
                session_start_utc = _to_utc(_get_field(frame, "start_time")) or session_start_utc
                session_elapsed_sec = _safe_float(_get_field(frame, "total_elapsed_time"))
                session_timer_sec = _safe_float(_get_field(frame, "total_timer_time"))
                session_distance_m = _safe_float(_get_field(frame, "total_distance"))
                session_ascent_m = _safe_float(_get_field(frame, "total_ascent"))
                session_descent_m = _safe_float(_get_field(frame, "total_descent"))
                session_work_j = _safe_float(_get_field(frame, "total_work"))
                session_avg_temp_c = _safe_float(_get_field(frame, "avg_temperature"))
                session_max_temp_c = _safe_float(_get_field(frame, "max_temperature"))
                garmin_ref_np_w = _safe_float(_get_field(frame, "normalized_power"))
                garmin_ref_tss = _safe_float(_get_field(frame, "training_stress_score"))

    recording_device = (
        f"{manufacturer}_{product_name}"
        if manufacturer and product_name and not product_name.startswith(manufacturer)
        else (product_name or manufacturer)
    )

    stream = _build_1hz_stream(
        raw_records,
        athlete_ftp_w=athlete_ftp_w,
        athlete_hrmax_bpm=athlete_hrmax_bpm,
        stop_timestamps=stop_timestamps,
    )

    has_any_hr = stream.has_hr if stream is not None else any(lap.avg_hr_bpm for lap in laps)
    if not has_any_hr:
        hr_sensor_source = "none"
    elif found_external_hr_strap:
        hr_sensor_source = "external_strap"
    elif found_local_optical_hr:
        hr_sensor_source = "wrist_optical"
    else:
        hr_sensor_source = "unknown"

    if stream is not None:
        start_utc = session_start_utc or stream.start_time_utc
        elapsed_sec = session_elapsed_sec or float(len(stream.elapsed_sec))
        moving_from_stream = float(np.sum(stream.is_moving))
        if moving_from_stream > 0.0:
            if session_timer_sec and 0.0 < session_timer_sec <= elapsed_sec:
                moving_sec = min(session_timer_sec, moving_from_stream)
            else:
                moving_sec = min(moving_from_stream, elapsed_sec)
        else:
            moving_sec = (
                session_timer_sec if (session_timer_sec and 0.0 < session_timer_sec <= elapsed_sec) else elapsed_sec
            )

        # Count distinct pauses (>5s non-moving blocks) or timer stop events
        non_moving = ~stream.is_moving
        transitions = int(np.sum(non_moving[1:] & (~non_moving[:-1]))) if len(non_moving) > 1 else 0
        stop_count = max(len(stop_timestamps), transitions)

        dist_m = session_distance_m
        if dist_m is None and np.any(np.isfinite(stream.distance_m)):
            dist_m = float(np.nanmax(stream.distance_m))

        elev_gain = session_ascent_m
        elev_loss = session_descent_m
        if elev_gain is None and stream.has_altitude:
            elev_gain, elev_loss = _compute_elevation_changes(stream.altitude_m)

        work_kj = (session_work_j / 1000.0) if session_work_j is not None else None
        if work_kj is None and stream.has_power:
            active_p = np.where(stream.is_moving & np.isfinite(stream.power_w), stream.power_w, 0.0)
            work_kj = float(np.sum(active_p) / 1000.0)

        valid_temps = stream.temp_c[np.isfinite(stream.temp_c)]
        avg_temp = (
            session_avg_temp_c
            if session_avg_temp_c is not None
            else (float(np.mean(valid_temps)) if len(valid_temps) > 0 else None)
        )
        max_temp = (
            session_max_temp_c
            if session_max_temp_c is not None
            else (float(np.max(valid_temps)) if len(valid_temps) > 0 else None)
        )
    else:
        start_utc = session_start_utc
        elapsed_sec = session_elapsed_sec or 0.0
        moving_sec = session_timer_sec or elapsed_sec
        stop_count = len(stop_timestamps)
        dist_m = session_distance_m
        elev_gain = session_ascent_m
        elev_loss = session_descent_m
        work_kj = (session_work_j / 1000.0) if session_work_j is not None else None
        avg_temp = session_avg_temp_c
        max_temp = session_max_temp_c

    return ParsedFitActivity(
        sport=sport,
        sub_sport=sub_sport,
        recording_device=recording_device,
        hr_sensor_source=hr_sensor_source,
        start_time_utc=start_utc,
        elapsed_time_sec=round(elapsed_sec, 1),
        moving_time_sec=round(min(moving_sec, elapsed_sec), 1),
        stop_count=stop_count,
        distance_m=round(dist_m, 1) if dist_m is not None else None,
        elevation_gain_m=round(elev_gain, 1) if elev_gain is not None else None,
        elevation_loss_m=round(elev_loss, 1) if elev_loss is not None else None,
        work_kj=round(work_kj, 1) if work_kj is not None else None,
        avg_temp_c=round(avg_temp, 1) if avg_temp is not None else None,
        max_temp_c=round(max_temp, 1) if max_temp is not None else None,
        garmin_ref_np_w=round(garmin_ref_np_w, 1) if garmin_ref_np_w is not None else None,
        garmin_ref_tss=round(garmin_ref_tss, 1) if garmin_ref_tss is not None else None,
        laps=laps,
        stream=stream,
    )


def parse_fit_file(
    path: Path,
    *,
    athlete_ftp_w: float | None = None,
    athlete_hrmax_bpm: int | None = None,
) -> ParsedFitActivity:
    return parse_fit_bytes(
        path.read_bytes(),
        athlete_ftp_w=athlete_ftp_w,
        athlete_hrmax_bpm=athlete_hrmax_bpm,
    )


def _build_1hz_stream(
    raw_records: list[dict[str, Any]],
    *,
    athlete_ftp_w: float | None,
    athlete_hrmax_bpm: int | None,
    stop_timestamps: list[float] | None = None,
) -> FitStream1Hz | None:
    if len(raw_records) < 2:
        return None

    raw_records.sort(key=lambda r: r["ts_epoch"])
    t0_epoch = int(round(raw_records[0]["ts_epoch"]))
    t_end_epoch = int(round(raw_records[-1]["ts_epoch"]))
    total_len = t_end_epoch - t0_epoch + 1
    if total_len < 2 or total_len > 86400 * 2:
        return None

    start_time_utc = datetime.fromtimestamp(t0_epoch, tz=UTC)
    grid_t = np.arange(total_len, dtype=np.int64)

    rec_offsets = np.array(
        [int(round(r["ts_epoch"])) - t0_epoch for r in raw_records],
        dtype=np.int64,
    )
    _, unique_idx = np.unique(rec_offsets, return_index=True)
    rec_offsets = rec_offsets[unique_idx]
    dedup_records = [raw_records[int(i)] for i in unique_idx]

    def extract_raw(keys: tuple[str, ...]) -> NDArray[np.float64]:
        arr = np.full(len(dedup_records), np.nan, dtype=np.float64)
        for idx, rec in enumerate(dedup_records):
            for k in keys:
                val = _safe_float(rec.get(k))
                if val is not None:
                    arr[idx] = val
                    break
        return arr

    raw_power = extract_raw(("power",))
    raw_hr = extract_raw(("heart_rate",))
    raw_cad = extract_raw(("cadence",))
    raw_dist = extract_raw(("distance",))
    raw_alt = extract_raw(("enhanced_altitude", "altitude"))
    raw_spd = extract_raw(("enhanced_speed", "speed"))
    raw_tmp = extract_raw(("temperature",))

    # Filter sensor spikes on raw vectors before interpolation
    raw_power = np.where((raw_power < 0.0) | (raw_power > MAX_VALID_POWER_W), np.nan, raw_power)
    raw_hr = np.where((raw_hr < 25.0) | (raw_hr > 245.0), np.nan, raw_hr)
    raw_cad = np.where((raw_cad < 0.0) | (raw_cad > 240.0), np.nan, raw_cad)

    has_power = bool(np.sum(np.isfinite(raw_power)) >= 10)
    has_hr = bool(np.sum(np.isfinite(raw_hr)) >= 10)
    has_cadence = bool(np.sum(np.isfinite(raw_cad)) >= 10)
    has_altitude = bool(np.sum(np.isfinite(raw_alt)) >= 10)
    has_speed = bool(np.sum(np.isfinite(raw_spd)) >= 10)

    # Identify active intervals vs recording pauses (> MAX_INTERPOLATE_GAP_SEC or explicit timer stop events)
    stop_offsets = (
        np.array([int(round(ts)) - t0_epoch for ts in stop_timestamps], dtype=np.int64)
        if stop_timestamps
        else np.empty(0, dtype=np.int64)
    )
    active_sample_mask = np.zeros(total_len, dtype=np.bool_)
    active_sample_mask[rec_offsets] = True
    for k in range(len(rec_offsets) - 1):
        lo_off = int(rec_offsets[k])
        hi_off = int(rec_offsets[k + 1])
        dt = hi_off - lo_off
        if 1 < dt <= MAX_INTERPOLATE_GAP_SEC:
            has_stop = bool(len(stop_offsets) > 0 and np.any((stop_offsets >= lo_off) & (stop_offsets < hi_off)))
            if not has_stop:
                active_sample_mask[lo_off : hi_off + 1] = True

    power_1hz = _interp_bounded(grid_t, rec_offsets, raw_power, active_sample_mask, mode="hold")
    hr_1hz = _interp_bounded(grid_t, rec_offsets, raw_hr, active_sample_mask, mode="linear")
    cad_1hz = _interp_bounded(grid_t, rec_offsets, raw_cad, active_sample_mask, mode="hold")
    dist_1hz = _interp_monotonic_distance(grid_t, rec_offsets, raw_dist)
    alt_1hz = _interp_bounded(grid_t, rec_offsets, raw_alt, active_sample_mask, mode="linear")
    spd_1hz = _interp_bounded(grid_t, rec_offsets, raw_spd, active_sample_mask, mode="linear")
    tmp_1hz = _interp_bounded(grid_t, rec_offsets, raw_tmp, active_sample_mask, mode="linear")

    # Mask winter cold-strap HR spike in first 180 seconds
    if has_hr and athlete_hrmax_bpm is not None:
        early_end = min(180, total_len)
        spike_thresh = 0.95 * athlete_hrmax_bpm
        if has_power and athlete_ftp_w is not None:
            low_effort = np.isnan(power_1hz[:early_end]) | (power_1hz[:early_end] < 0.65 * athlete_ftp_w)
            cold_spike = (hr_1hz[:early_end] > spike_thresh) & low_effort
            hr_1hz[:early_end] = np.where(cold_spike, np.nan, hr_1hz[:early_end])

    # Moving mask: active recording interval AND movement/pedaling signal
    if has_speed:
        spd_moving = np.isfinite(spd_1hz) & (spd_1hz >= MIN_MOVING_SPEED_MPS)
        pwr_moving = np.isfinite(power_1hz) & (power_1hz > 0.0)
        cad_moving = np.isfinite(cad_1hz) & (cad_1hz > 0.0)
        is_moving = active_sample_mask & (spd_moving | pwr_moving | cad_moving)
    elif has_power or has_cadence:
        pwr_moving = np.isfinite(power_1hz) & (power_1hz > 0.0)
        cad_moving = np.isfinite(cad_1hz) & (cad_1hz > 0.0)
        pedaling = _bridge_short_false_gaps(pwr_moving | cad_moving, max_gap=15)
        is_moving = active_sample_mask & pedaling
    else:
        is_moving = active_sample_mask

    # Where recording is paused/stopped, set power to 0.0 (for honest elapsed-time MMP),
    # while preserving NaN for >15s moving power-meter dropouts so they don't drag down NP/avg power.
    if has_power:
        power_1hz = np.where(~is_moving, 0.0, power_1hz)

    grade_1hz = (
        _compute_smoothed_grade_pct(dist_1hz, alt_1hz, is_moving) if has_altitude else np.full(total_len, np.nan)
    )

    return FitStream1Hz(
        start_time_utc=start_time_utc,
        elapsed_sec=grid_t,
        is_moving=is_moving,
        power_w=power_1hz,
        hr_bpm=hr_1hz,
        cadence_rpm=cad_1hz,
        distance_m=dist_1hz,
        altitude_m=alt_1hz,
        grade_pct=grade_1hz,
        temp_c=tmp_1hz,
        has_power=has_power,
        has_hr=has_hr,
        has_altitude=has_altitude,
    )


def _bridge_short_false_gaps(mask: NDArray[np.bool_], *, max_gap: int) -> NDArray[np.bool_]:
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


def _interp_bounded(
    grid_t: NDArray[np.int64],
    offsets: NDArray[np.int64],
    values: NDArray[np.float64],
    active_mask: NDArray[np.bool_],
    *,
    mode: str,
) -> NDArray[np.float64]:
    valid = np.isfinite(values)
    if np.sum(valid) < 2:
        out = np.full(len(grid_t), np.nan, dtype=np.float64)
        if np.sum(valid) == 1:
            out[offsets[valid]] = values[valid]
        return out

    v_off = offsets[valid]
    v_val = values[valid]

    if mode == "linear":
        interp = np.interp(grid_t, v_off, v_val, left=np.nan, right=np.nan)
    else:
        # Zero-order hold (forward fill within active recording windows)
        idx = np.searchsorted(v_off, grid_t, side="right") - 1
        interp = np.where(idx >= 0, v_val[np.maximum(idx, 0)], np.nan)

    # Mask gaps larger than MAX_INTERPOLATE_GAP_SEC between consecutive valid samples of this channel
    out = np.where(active_mask, interp, np.nan)
    for k in range(len(v_off) - 1):
        if (v_off[k + 1] - v_off[k]) > MAX_INTERPOLATE_GAP_SEC:
            out[v_off[k] + 1 : v_off[k + 1]] = np.nan
    return out


def _interp_monotonic_distance(
    grid_t: NDArray[np.int64],
    offsets: NDArray[np.int64],
    raw_dist: NDArray[np.float64],
) -> NDArray[np.float64]:
    valid = np.isfinite(raw_dist)
    if np.sum(valid) < 2:
        return np.full(len(grid_t), np.nan, dtype=np.float64)
    d = np.interp(grid_t, offsets[valid], raw_dist[valid])
    return np.maximum.accumulate(d)


def _compute_smoothed_grade_pct(
    dist_m: NDArray[np.float64],
    alt_m: NDArray[np.float64],
    is_moving: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Compute terrain gradient (%) from smoothed barometric altitude & distance (no GPS)."""
    n = len(dist_m)
    out = np.full(n, np.nan, dtype=np.float64)
    if not (np.any(np.isfinite(dist_m)) and np.any(np.isfinite(alt_m))) or n < 10:
        return out

    # Fill internal altitude gaps linearly for smoothing
    idx = np.arange(n)
    valid_alt = np.isfinite(alt_m)
    if np.sum(valid_alt) < 10:
        return out
    alt_filled = np.interp(idx, idx[valid_alt], alt_m[valid_alt])

    # 7-second centered boxcar smoothing on barometric altitude to suppress sensor quantization noise
    kernel = np.ones(7, dtype=np.float64) / 7.0
    alt_smooth = np.convolve(np.pad(alt_filled, (3, 3), mode="edge"), kernel, mode="valid")

    # Look ahead/behind ~5 seconds (~25-40m on a bike) for stable delta_alt / delta_dist
    half_w = 5
    for i in range(n):
        if not is_moving[i]:
            continue
        lo = max(0, i - half_w)
        hi = min(n - 1, i + half_w)
        dd = dist_m[hi] - dist_m[lo]
        if dd >= 12.0:
            da = alt_smooth[hi] - alt_smooth[lo]
            g = (da / dd) * 100.0
            if -35.0 <= g <= 35.0:
                out[i] = g
        else:
            out[i] = 0.0
    return out


def _compute_elevation_changes(alt_m: NDArray[np.float64], hysteresis_m: float = 2.0) -> tuple[float, float]:
    """Compute total ascent and descent with 2.0m barometric hysteresis filter."""
    valid = alt_m[np.isfinite(alt_m)]
    if len(valid) < 2:
        return 0.0, 0.0
    gain = 0.0
    loss = 0.0
    anchor = float(valid[0])
    for val in valid[1:]:
        diff = float(val) - anchor
        if diff >= hysteresis_m:
            gain += diff
            anchor = float(val)
        elif diff <= -hysteresis_m:
            loss += -diff
            anchor = float(val)
    return gain, loss
