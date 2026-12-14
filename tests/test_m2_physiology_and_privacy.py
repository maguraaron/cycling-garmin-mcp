"""Milestone 2 tests: physiological formulas, commute wrist-HR protection, and Zero-GPS ingest."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest

from cycling_mcp.config import AppSettings, load_athlete_profile
from cycling_mcp.fit_parser.classifier import classify_activity
from cycling_mcp.fit_parser.stream import (
    ALLOWED_RECORD_FIELDS,
    FitStream1Hz,
    ParsedFitActivity,
    _build_1hz_stream,
)
from cycling_mcp.metrics.load_pmc import compute_activity_load, compute_pmc_series
from cycling_mcp.metrics.power_hr import (
    compute_activity_metrics,
    compute_heart_rate_recovery,
    compute_normalized_power,
    verify_against_garmin_reference,
)
from cycling_mcp.metrics.wellness import compute_wellness_trends_payload
from cycling_mcp.storage.macro_queries import compare_periods_macro
from cycling_mcp.storage.repository import CyclingRepository


def _make_stream(
    n_sec: int,
    *,
    power_w: np.ndarray | float | None,
    hr_bpm: np.ndarray | float | None,
    cadence_rpm: float = 88.0,
    altitude_m: np.ndarray | None = None,
    speed_mps: float = 8.0,
) -> FitStream1Hz:
    grid = np.arange(n_sec, dtype=np.int64)
    moving = np.ones(n_sec, dtype=np.bool_)
    if power_w is None:
        p = np.full(n_sec, np.nan, dtype=np.float64)
        has_p = False
    elif isinstance(power_w, np.ndarray):
        p = power_w.astype(np.float64)
        has_p = True
    else:
        p = np.full(n_sec, float(power_w), dtype=np.float64)
        has_p = True

    if hr_bpm is None:
        h = np.full(n_sec, np.nan, dtype=np.float64)
        has_h = False
    elif isinstance(hr_bpm, np.ndarray):
        h = hr_bpm.astype(np.float64)
        has_h = True
    else:
        h = np.full(n_sec, float(hr_bpm), dtype=np.float64)
        has_h = True

    dist = grid.astype(np.float64) * speed_mps
    if altitude_m is not None:
        alt = altitude_m.astype(np.float64)
        has_alt = True
        dd = np.gradient(dist)
        da = np.gradient(alt)
        grade = np.where(dd > 0.1, (da / dd) * 100.0, 0.0)
    else:
        alt = np.full(n_sec, np.nan, dtype=np.float64)
        grade = np.full(n_sec, np.nan, dtype=np.float64)
        has_alt = False

    return FitStream1Hz(
        start_time_utc=datetime(2026, 12, 10, 17, 0, tzinfo=UTC),
        elapsed_sec=grid,
        is_moving=moving,
        power_w=p,
        hr_bpm=h,
        cadence_rpm=np.full(n_sec, cadence_rpm, dtype=np.float64),
        distance_m=dist,
        altitude_m=alt,
        grade_pct=grade,
        temp_c=np.full(n_sec, 21.0, dtype=np.float64),
        has_power=has_p,
        has_hr=has_h,
        has_altitude=has_alt,
    )


def test_threshold_1h_calibration_power_tss_and_hrtss_both_equal_100() -> None:
    """1 hour at 250 W (FTP) and 1 hour at 170 bpm (LTHR) must BOTH yield 100.0 TSS."""
    settings = AppSettings()
    profile = load_athlete_profile(settings.project_root / "athlete_profile.example.yaml")
    snap = profile.resolve_thresholds(date(2026, 12, 10))

    p_1h = np.full(3600, 250.0, dtype=np.float64)
    np_val = compute_normalized_power(p_1h)
    assert np_val == pytest.approx(250.0)

    p_load = compute_activity_load(
        sport="cycling",
        activity_category="workout",
        is_indoor=True,
        moving_time_sec=3600.0,
        normalized_power_w=np_val,
        hr_stream_moving=np.full(3600, 170.0),
        avg_hr_bpm=170.0,
        rpe=None,
        daily_rhr_bpm=52,
        profile=profile,
        thresholds=snap,
    )
    assert p_load.load_method == "power_tss"
    assert p_load.load_tss == 100.0

    hr_only_load = compute_activity_load(
        sport="cycling",
        activity_category="workout",
        is_indoor=False,
        moving_time_sec=3600.0,
        normalized_power_w=None,
        hr_stream_moving=np.full(3600, 170.0),
        avg_hr_bpm=170.0,
        rpe=None,
        daily_rhr_bpm=52,
        profile=profile,
        thresholds=snap,
    )
    assert hr_only_load.load_method == "hr_trimp_tss"
    assert hr_only_load.load_tss == 100.0


def test_decoupling_validity_gate_and_post_stop_hrr() -> None:
    settings = AppSettings()
    profile = load_athlete_profile(settings.project_root / "athlete_profile.example.yaml")
    snap = profile.resolve_thresholds(date(2026, 12, 10))

    # 55-min steady Z2 indoor ride (165 W = 66% of 250 W FTP) + 2-min post-stop recovery
    n_ride = 3300
    n_rest = 130
    n_tot = n_ride + n_rest
    p = np.zeros(n_tot, dtype=np.float64)
    p[:n_ride] = 165.0

    hr = np.zeros(n_tot, dtype=np.float64)
    hr[:600] = 132.0
    hr[600:1800] = 140.0
    hr[1800:n_ride] = 162.0  # hits >=Z3 floor (0.90 * 170 = 153 bpm) right before stopping
    hr[n_ride:] = np.linspace(162.0, 118.0, n_rest)

    st = _make_stream(n_tot, power_w=p, hr_bpm=hr)
    st.is_moving[n_ride:] = False

    parsed = ParsedFitActivity(
        sport="cycling",
        sub_sport="indoor_cycling",
        recording_device="zwift",
        hr_sensor_source="external_strap",
        start_time_utc=st.start_time_utc,
        elapsed_time_sec=float(n_tot),
        moving_time_sec=float(n_ride),
        stop_count=1,
        distance_m=28000.0,
        elevation_gain_m=420.0,  # Virtual Zwift climb -> must be zeroed in main elevation!
        elevation_loss_m=420.0,
        work_kj=429.0,
        avg_temp_c=25.5,
        max_temp_c=27.0,
        garmin_ref_np_w=165.0,
        garmin_ref_tss=40.0,
        stream=st,
    )

    m = compute_activity_metrics(
        parsed,
        api_summary=None,
        profile=profile,
        thresholds=snap,
        activity_category="workout",
        is_indoor=True,
    )

    assert m.elevation_gain_m == 0.0
    assert m.virtual_elev_gain_m == 420.0
    assert m.ef_steady_z2 is not None
    assert m.decoupling_valid is True
    assert m.aerobic_decoupling_pct is not None and m.aerobic_decoupling_pct > 5.0
    assert m.hrr_method == "post_stop"
    assert m.hrr_60s_bpm is not None and 20 <= m.hrr_60s_bpm <= 35
    assert m.hrr_120s_bpm is not None and m.hrr_120s_bpm > m.hrr_60s_bpm

    ref_check = verify_against_garmin_reference(m.normalized_power_w, m.garmin_ref_np_w)
    assert ref_check is not None and ref_check["within_tolerance"] is True

    # High-VI interval ride must mark decoupling_valid = False
    p_iv = np.tile(np.concatenate([np.full(120, 310.0), np.full(180, 115.0)]), 10)
    st_iv = _make_stream(len(p_iv), power_w=p_iv, hr_bpm=165.0)
    parsed_iv = ParsedFitActivity(
        sport="cycling",
        sub_sport="indoor_cycling",
        recording_device="mywhoosh",
        hr_sensor_source="external_strap",
        start_time_utc=st_iv.start_time_utc,
        elapsed_time_sec=float(len(p_iv)),
        moving_time_sec=float(len(p_iv)),
        stop_count=0,
        distance_m=25000.0,
        elevation_gain_m=0.0,
        elevation_loss_m=0.0,
        work_kj=450.0,
        avg_temp_c=23.0,
        max_temp_c=24.0,
        garmin_ref_np_w=None,
        garmin_ref_tss=None,
        stream=st_iv,
    )
    m_iv = compute_activity_metrics(
        parsed_iv,
        api_summary=None,
        profile=profile,
        thresholds=snap,
        activity_category="workout",
        is_indoor=True,
    )
    assert m_iv.variability_index is not None and m_iv.variability_index > 1.12
    assert m_iv.decoupling_valid is False


def test_commute_wrist_hr_isolation_and_zero_gps_storage(tmp_path: Path) -> None:
    """Commute with 195 bpm wrist-HR spike must not blow up TSS, pollute HR zones, or store GPS."""
    assert "position_lat" not in ALLOWED_RECORD_FIELDS
    assert "position_long" not in ALLOWED_RECORD_FIELDS

    settings = AppSettings()
    profile = load_athlete_profile(settings.project_root / "athlete_profile.example.yaml")
    snap = profile.resolve_thresholds(date(2026, 12, 11))

    cls = classify_activity(raw_sport="cycling", raw_sub_sport="commuting")
    assert cls.activity_category == "commute"
    assert cls.is_indoor is False

    # 30-min commute with noisy 195 bpm optical wrist HR spike
    st = _make_stream(1800, power_w=None, hr_bpm=195.0, speed_mps=5.5)
    parsed = ParsedFitActivity(
        sport="cycling",
        sub_sport="commuting",
        recording_device="garmin_forerunner",
        hr_sensor_source="wrist_optical",
        start_time_utc=st.start_time_utc,
        elapsed_time_sec=1800.0,
        moving_time_sec=1800.0,
        stop_count=4,
        distance_m=9900.0,
        elevation_gain_m=45.0,
        elevation_loss_m=45.0,
        work_kj=None,
        avg_temp_c=8.0,
        max_temp_c=9.0,
        garmin_ref_np_w=None,
        garmin_ref_tss=None,
        stream=st,
    )

    canary_api_json = {
        "startLatitude": 37.774929,
        "startLongitude": -122.419416,
        "endLatitude": 37.804363,
        "endLongitude": -122.271111,
        "polyline": "}_p~iF~ps|U_ulLnnqC",
    }

    m = compute_activity_metrics(
        parsed,
        api_summary=canary_api_json,
        profile=profile,
        thresholds=snap,
        activity_category=cls.activity_category,
        is_indoor=cls.is_indoor,
    )
    assert m.hr_quality_reliable is False
    assert m.max_hr_bpm is None
    assert m.hr_zones_sec is None
    assert m.ef_overall is None

    load = compute_activity_load(
        sport=cls.sport,
        activity_category=cls.activity_category,
        is_indoor=cls.is_indoor,
        moving_time_sec=m.moving_time_sec,
        normalized_power_w=m.normalized_power_w,
        hr_stream_moving=st.hr_bpm,
        avg_hr_bpm=m.avg_hr_bpm,
        rpe=None,
        daily_rhr_bpm=55,
        profile=profile,
        thresholds=snap,
    )
    assert load.load_method == "commute_duration_est"
    assert load.load_tss == 14.0  # 0.5h * 28 TSS/h instead of ~60+ exponential hrTSS!

    # Persist into SQLite and assert raw DB bytes contain zero canary coordinates/polylines
    db_path = tmp_path / "privacy_check.db"
    repo = CyclingRepository(db_path)
    repo.init_schema()
    repo.upsert_activity(
        activity_id=999001,
        start_time_utc="2026-12-11T07:30:00+00:00",
        start_time_local="2026-12-11T08:30:00",
        local_date=date(2026, 12, 11),
        title="Morning Commute",
        sport=cls.sport,
        sub_sport=cls.sub_sport,
        activity_category=cls.activity_category,
        category_source=cls.category_source,
        is_cycling=cls.is_cycling,
        is_indoor=cls.is_indoor,
        recording_device=parsed.recording_device,
        hr_sensor_source=parsed.hr_sensor_source,
        has_fit_parsed=True,
        metrics=m,
        load_tss=load.load_tss,
        load_method=load.load_method,
        raw_banister_trimp=load.raw_banister_trimp,
        applied_weight_kg=snap.weight_kg,
        applied_ftp_w=snap.ftp_outdoor_w,
        applied_lthr_bpm=snap.lthr_bpm,
        applied_hrmax_bpm=snap.max_hr_bpm,
        applied_rhr_bpm=snap.resting_hr_default_bpm,
    )
    repo.recompute_and_store_pmc(
        history_start_date=date(2024, 1, 1),
        as_of_date=date(2026, 12, 11),
    )

    raw_bytes = db_path.read_bytes()
    for canary in (b"37.7749", b"-122.4194", b"37.8043", b"_p~iF"):
        assert canary not in raw_bytes

    macro = compare_periods_macro(
        repo,
        mode="named_periods",
        periods=[{"label": "Dec", "start_date": "2026-12-01", "end_date": "2026-12-15"}],
    )
    comp = macro["comparison"][0]
    assert comp["workouts"] == 0
    assert comp["commute_summary"]["rides"] == 1
    assert comp["commute_summary"]["est_tss"] == 14.0

    pmc = compute_pmc_series(
        {
            date(2026, 12, 11): {
                "workout_tss": 0.0,
                "commute_tss": 14.0,
                "other_tss": 0.0,
                "workout_count": 0,
                "commute_count": 1,
            }
        },
        start_date=date(2026, 12, 11),
        end_date=date(2026, 12, 11),
    )
    assert len(pmc) == 1
    assert pmc[0].ctl_cycling_workout == 0.0
    assert pmc[0].ctl > 0.0


def test_autopause_off_moving_time_and_power_dropout_nan() -> None:
    """Coffee stops with auto-pause off must not inflate TSS; >5s moving power dropouts stay NaN."""
    settings = AppSettings()
    profile = load_athlete_profile(settings.project_root / "athlete_profile.example.yaml")
    snap = profile.resolve_thresholds(date(2026, 12, 10))

    # Build 1 Hz raw records: 1800s riding @ 250 W + 600s stopped (speed=0, power=0, cad=0) + 1800s riding @ 250 W
    # with a 60s power-meter dropout (power=None) while moving at speed=8.0 m/s
    t0 = 1_765_000_000.0
    raw_records: list[dict[str, float | None]] = []
    for sec in range(4200):
        is_coffee_stop = 1800 <= sec < 2400
        is_power_dropout = 3000 <= sec < 3060
        raw_records.append(
            {
                "ts_epoch": t0 + sec,
                "speed": 0.0 if is_coffee_stop else 8.0,
                "power": 0.0 if is_coffee_stop else (None if is_power_dropout else 250.0),
                "heart_rate": 100.0 if is_coffee_stop else 170.0,
                "cadence": 0.0 if is_coffee_stop else 90.0,
                "distance": float(min(sec, 1800) + max(0, sec - 2400)) * 8.0,
            }
        )

    stream = _build_1hz_stream(raw_records, athlete_ftp_w=snap.ftp_outdoor_w, athlete_hrmax_bpm=snap.max_hr_bpm)
    assert stream is not None
    # Exactly 3600s moving (coffee stop excluded)
    assert int(np.sum(stream.is_moving)) == 3600
    # During moving >5s power dropout, power stays NaN (not 0 W)
    assert np.all(np.isnan(stream.power_w[3001:3060]))
    # Average power and NP on moving valid samples remain 250.0 W
    p_valid = stream.power_w[stream.is_moving]
    p_valid = p_valid[np.isfinite(p_valid)]
    assert float(np.mean(p_valid)) == pytest.approx(250.0)
    assert compute_normalized_power(p_valid) == pytest.approx(250.0)


def test_summary_only_missing_norm_power_and_cycling_multiplier_fallback() -> None:
    """Summary-only rides without normPower must not fabricate NP; missing cycling multiplier defaults to 1.0."""
    settings = AppSettings()
    profile = load_athlete_profile(settings.project_root / "athlete_profile.example.yaml")
    snap = profile.resolve_thresholds(date(2026, 12, 10))

    m = compute_activity_metrics(
        None,
        api_summary={"elapsedDuration": 3600.0, "movingDuration": 3600.0, "avgPower": 180.0, "averageHR": 145.0},
        profile=profile,
        thresholds=snap,
        activity_category="workout",
        is_indoor=False,
    )
    assert m.avg_power_w == 180.0
    assert m.normalized_power_w is None
    assert m.variability_index is None
    assert m.intensity_factor is None

    # Empty cross_training_load_multipliers must still use 1.0 for cycling (not 0.75)
    profile_no_mult = profile.model_copy(update={"cross_training_load_multipliers": {}})
    hr_load = compute_activity_load(
        sport="cycling",
        activity_category="workout",
        is_indoor=False,
        moving_time_sec=3600.0,
        normalized_power_w=None,
        hr_stream_moving=np.full(3600, 170.0),
        avg_hr_bpm=170.0,
        rpe=None,
        daily_rhr_bpm=52,
        profile=profile_no_mult,
        thresholds=snap,
    )
    assert hr_load.load_tss == 100.0


def test_classifier_excludes_motorcycling_and_hrr_excludes_downhill_coasting() -> None:
    """Motorcycling must not classify as cycling; moving downhill coasting must not classify as post_stop HRR."""
    cls_moto = classify_activity(raw_sport="motorcycling", raw_sub_sport="motorcycling")
    assert cls_moto.is_cycling is False
    assert cls_moto.activity_category == "other_sport"

    cls_ebike = classify_activity(raw_sport="e_bike_fitness", raw_sub_sport="e_bike_fitness")
    assert cls_ebike.is_cycling is True

    # 3 min hard climb (165 bpm, 240 W) followed by 2 min moving downhill coasting (is_moving=True, power=0 W)
    n_climb, n_desc = 180, 130
    p = np.concatenate([np.full(n_climb, 240.0), np.zeros(n_desc)])
    hr = np.concatenate([np.full(n_climb, 165.0), np.linspace(165.0, 125.0, n_desc)])
    st = _make_stream(n_climb + n_desc, power_w=p, hr_bpm=hr, speed_mps=12.0)
    # Rider is STILL moving downhill (st.is_moving is all True) -> must NOT be labeled post_stop!
    _h60, _h120, _start, method = compute_heart_rate_recovery(st, ftp_w=250.0, lthr_bpm=170)
    assert method != "post_stop"


def test_macro_preserves_empty_middle_month_and_commute_elevation(tmp_path: Path) -> None:
    """timeline_buckets trims only leading/trailing empty months, keeping internal injury/off-season gaps."""
    settings = AppSettings()
    profile = load_athlete_profile(settings.project_root / "athlete_profile.example.yaml")
    snap = profile.resolve_thresholds(date(2026, 10, 15))
    repo = CyclingRepository(tmp_path / "macro_gaps.db")
    repo.init_schema()

    def _insert(act_id: int, d: date, *, category: str, elev: float) -> None:
        m = compute_activity_metrics(
            None,
            api_summary={
                "elapsedDuration": 3600.0,
                "movingDuration": 3600.0,
                "elevationGain": elev,
                "distance": 25000.0,
            },
            profile=profile,
            thresholds=snap,
            activity_category=category,  # type: ignore[arg-type]
            is_indoor=False,
        )
        repo.upsert_activity(
            activity_id=act_id,
            start_time_utc=f"{d.isoformat()}T08:00:00+00:00",
            start_time_local=f"{d.isoformat()}T09:00:00",
            local_date=d,
            title="Test Ride",
            sport="cycling",
            sub_sport="road_biking" if category == "workout" else "commuting",
            activity_category=category,  # type: ignore[arg-type]
            category_source="garmin_type",
            is_cycling=True,
            is_indoor=False,
            recording_device="edge",
            hr_sensor_source="external_strap",
            has_fit_parsed=False,
            metrics=m,
            load_tss=50.0 if category == "workout" else 28.0,
            load_method="duration_default" if category == "workout" else "commute_duration_est",
            raw_banister_trimp=None,
            applied_weight_kg=snap.weight_kg,
            applied_ftp_w=snap.ftp_outdoor_w,
            applied_lthr_bpm=snap.lthr_bpm,
            applied_hrmax_bpm=snap.max_hr_bpm,
            applied_rhr_bpm=snap.resting_hr_default_bpm,
        )

    # Active in Oct and Dec; empty in Sep (leading), Nov (middle), Jan (trailing)
    _insert(1, date(2026, 10, 10), category="workout", elev=500.0)
    _insert(2, date(2026, 12, 10), category="commute", elev=120.0)

    res = compare_periods_macro(
        repo,
        mode="timeline_buckets",
        bucket_size="month",
        start_date=date(2026, 9, 1),
        end_date=date(2027, 1, 31),
    )
    labels = [b["label"] for b in res["buckets"]]
    assert labels == ["2026-10", "2026-11", "2026-12"]
    assert res["buckets"][1]["workouts"] == 0
    assert res["buckets"][2]["commute_summary"]["elev_gain_m"] == 120.0


def test_wellness_prior_28d_baseline_excludes_ref_date_and_computes_ln_cv() -> None:
    """Today's HRV drop must be compared against prior-28d baseline (excluding today) and include ln(rMSSD) CV%."""
    rows = {}
    for offset in range(1, 11):
        d = date(2026, 12, offset)
        rows[d] = {
            "calendar_date": d.isoformat(),
            "hrv_last_night_avg": 70 + (offset % 3),
            "rhr_bpm": 50,
            "resp_sleep_avg_brpm": 13.5,
            "stress_avg": 25,
        }
    # Day 11 has a sharp drop to 40 ms
    ref = date(2026, 12, 11)
    rows[ref] = {
        "calendar_date": ref.isoformat(),
        "hrv_last_night_avg": 40,
        "rhr_bpm": 56,
        "resp_sleep_avg_brpm": 15.0,
        "stress_avg": 45,
    }
    payload = compute_wellness_trends_payload(rows, as_of_date=ref)
    assert "hrv_ln_cv_pct" in payload["rolling_baselines"]["7d"]
    assert "hrv_ln_mean" in payload["rolling_baselines"]["7d"]
    assert "hrv_ln_sd" in payload["rolling_baselines"]["7d"]
    # Prior 10 days all have HRV in [70..72] (mean ~70.9), so delta vs prior-28d is ~-30.9 (not diluted by 40!)
    assert payload["readiness_signals"]["hrv_vs_28d_delta_ms"] < -30.0
    assert payload["readiness_signals"]["rhr_vs_28d_delta_bpm"] == 6.0


def test_garmin_smart_recording_8_to_10s_gaps_preserved_while_timer_stops_excluded() -> None:
    """Smart Recording 6-10s intervals must count as moving time, while explicit timer-stop gaps stay paused."""
    t0 = 1_765_000_000.0
    # 900s ride recorded every 9s (Smart Recording), with one explicit 10s timer-stop pause at t=450..460
    offsets = list(range(0, 451, 9)) + list(range(460, 911, 9))
    raw_records: list[dict[str, float | None]] = []
    dist = 0.0
    prev_off = 0
    for off in offsets:
        if off != 460:  # distance advances while riding, not across the timer-stop pause
            dist += (off - prev_off) * 7.5
        raw_records.append(
            {
                "ts_epoch": t0 + off,
                "speed": 7.5,
                "power": 190.0,
                "heart_rate": 148.0,
                "cadence": 86.0,
                "distance": dist,
            }
        )
        prev_off = off

    stream = _build_1hz_stream(
        raw_records,
        athlete_ftp_w=250.0,
        athlete_hrmax_bpm=190,
        stop_timestamps=[t0 + 450.0],
    )
    assert stream is not None
    # Active moving time should be ~900s (not dropped to ~100s!), while the 9s inside the timer stop stay False
    assert 895 <= int(np.sum(stream.is_moving)) <= 905
    assert not np.any(stream.is_moving[451:460])
