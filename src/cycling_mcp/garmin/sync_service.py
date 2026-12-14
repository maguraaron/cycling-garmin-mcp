"""End-to-end synchronization, 2024+ backfill, and local `.FIT` cache recomputation."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from garmin_personal_api import HttpError

from ..config import AppSettings, AthleteProfile, ThresholdSnapshot, format_activity_title
from ..fit_parser.classifier import classify_activity
from ..fit_parser.stream import ParsedFitActivity, parse_fit_bytes
from ..metrics.load_pmc import compute_activity_load
from ..metrics.power_hr import compute_activity_metrics, verify_against_garmin_reference
from ..storage.repository import CyclingRepository
from .client_adapter import GarminPersonalClientAdapter
from .zip_extractor import FitExtractionError, extract_fit_from_zip_bytes

_LOGGER = logging.getLogger(__name__)


def fit_cache_path_for_activity(fit_cache_dir: Path, year: int, activity_id: int) -> Path:
    return fit_cache_dir / str(year) / f"{activity_id}.fit"


def sync_from_garmin(
    *,
    settings: AppSettings,
    profile: AthleteProfile,
    repo: CyclingRepository,
    client: GarminPersonalClientAdapter,
    start_date: date | None = None,
    end_date: date | None = None,
    lookback_days: int = 14,
    max_fit_downloads: int = 25,
    include_wellness: bool = True,
    include_activities: bool = True,
) -> dict[str, Any]:
    """Synchronize wellness and activities from Garmin Personal API into Zero-GPS SQLite."""
    repo.init_schema()
    settings.ensure_runtime_dirs()

    min_hist = profile.athlete.history_start_date
    today = end_date or date.today()

    if start_date is not None:
        eff_start = max(min_hist, start_date)
    else:
        prev_state = repo.get_sync_state("activities" if include_activities else "wellness")
        if prev_state and prev_state.get("cursor_value"):
            last_d = date.fromisoformat(str(prev_state["cursor_value"]))
            eff_start = max(min_hist, min(last_d - timedelta(days=2), today - timedelta(days=lookback_days - 1)))
        else:
            eff_start = max(min_hist, today - timedelta(days=lookback_days - 1))

    warnings: list[str] = []
    wellness_upserted = 0

    if include_wellness:
        wellness_rows = _fetch_and_merge_wellness(client, eff_start, today, warnings=warnings)
        wellness_upserted = repo.upsert_daily_wellness_batch(wellness_rows)
        repo.upsert_sync_state(
            "wellness",
            cursor_value=today.isoformat(),
            status="ok",
            details={"synced_from": eff_start.isoformat(), "days": wellness_upserted},
        )

    activities_discovered = 0
    fit_downloaded = 0
    fit_parsed_from_cache = 0
    fit_remaining_queue = 0
    ref_discrepancies = 0

    if include_activities:
        api_activities = client.fetch_activities_in_range(eff_start, today)
        # Process oldest -> newest so resumable sync progresses chronologically
        api_activities.sort(key=lambda a: str(a.get("startTimeGMT") or a.get("startTimeLocal") or ""))

        for api_act in api_activities:
            act_id_raw = api_act.get("activityId")
            if not isinstance(act_id_raw, int) or act_id_raw <= 0:
                continue

            local_dt_str, utc_dt_str, act_date = _extract_activity_timestamps(api_act)
            if act_date < min_hist:
                continue

            activities_discovered += 1
            thresholds = profile.resolve_thresholds(act_date)
            daily_rhr, measured_weight = repo.get_rhr_and_weight_on_or_before(act_date)
            if measured_weight is not None:
                thresholds = ThresholdSnapshot(
                    effective_from=thresholds.effective_from,
                    weight_kg=measured_weight,
                    ftp_outdoor_w=thresholds.ftp_outdoor_w,
                    ftp_indoor_w=thresholds.ftp_indoor_w,
                    lthr_bpm=thresholds.lthr_bpm,
                    max_hr_bpm=thresholds.max_hr_bpm,
                    resting_hr_default_bpm=thresholds.resting_hr_default_bpm,
                )

            cache_file = fit_cache_path_for_activity(settings.fit_cache_dir, act_date.year, act_id_raw)
            parsed_fit: ParsedFitActivity | None = None

            if cache_file.exists():
                if repo.activity_has_parsed_fit(act_id_raw):
                    # Already downloaded and parsed into SQLite; skip redundant binary re-parse
                    continue
                parsed_fit = _safe_parse_fit(cache_file.read_bytes(), thresholds, act_id_raw, warnings)
                if parsed_fit is not None:
                    fit_parsed_from_cache += 1
            elif fit_downloaded < max_fit_downloads:
                try:
                    zip_bytes = client.download_activity_zip(act_id_raw)
                    if zip_bytes:
                        fit_bytes = extract_fit_from_zip_bytes(zip_bytes)
                        if fit_bytes:
                            cache_file.parent.mkdir(parents=True, exist_ok=True)
                            cache_file.write_bytes(fit_bytes)
                            fit_downloaded += 1
                            parsed_fit = _safe_parse_fit(fit_bytes, thresholds, act_id_raw, warnings)
                except HttpError as err:
                    if err.status_code == 429:
                        warnings.append(f"Rate limit (HTTP 429) reached after {fit_downloaded} .FIT downloads.")
                        fit_remaining_queue += 1
                    else:
                        warnings.append(f"HTTP {err.status_code} downloading activity {act_id_raw}.")
                except FitExtractionError as err:
                    warnings.append(f"FIT extraction skipped for {act_id_raw}: {err}")
            else:
                fit_remaining_queue += 1

            existing_note = repo.get_existing_note_and_override(act_id_raw)
            manual_override = existing_note.get("category_override") if existing_note else None
            rpe_note = existing_note.get("rpe") if existing_note else None

            api_type_key = (
                api_act.get("activityType", {}).get("typeKey")
                if isinstance(api_act.get("activityType"), dict)
                else None
            )
            api_event_key = (
                api_act.get("eventType", {}).get("typeKey") if isinstance(api_act.get("eventType"), dict) else None
            )

            cls = classify_activity(
                raw_sport=(parsed_fit.sport if parsed_fit and parsed_fit.sport else api_type_key),
                raw_sub_sport=(parsed_fit.sub_sport if parsed_fit and parsed_fit.sub_sport else api_type_key),
                garmin_event_type=api_event_key,
                recording_device=parsed_fit.recording_device if parsed_fit else None,
                detect_commute_from_garmin_type=profile.commute_handling.detect_from_garmin_commute_type,
                manual_override=manual_override,
            )

            metrics = compute_activity_metrics(
                parsed_fit,
                api_summary=api_act,
                profile=profile,
                thresholds=thresholds,
                activity_category=cls.activity_category,
                is_indoor=cls.is_indoor,
            )

            hr_mov = (
                parsed_fit.stream.hr_bpm[parsed_fit.stream.is_moving]
                if (parsed_fit and parsed_fit.stream and parsed_fit.stream.has_hr)
                else None
            )
            eff_rhr = daily_rhr or thresholds.resting_hr_default_bpm
            load_res = compute_activity_load(
                sport=cls.sport,
                activity_category=cls.activity_category,
                is_indoor=cls.is_indoor,
                moving_time_sec=metrics.moving_time_sec,
                normalized_power_w=metrics.normalized_power_w,
                hr_stream_moving=hr_mov,
                avg_hr_bpm=metrics.avg_hr_bpm,
                rpe=rpe_note,
                daily_rhr_bpm=eff_rhr,
                profile=profile,
                thresholds=thresholds,
            )

            ref_check = verify_against_garmin_reference(metrics.normalized_power_w, metrics.garmin_ref_np_w)
            if ref_check and not ref_check["within_tolerance"]:
                ref_discrepancies += 1

            raw_title = str(api_act.get("activityName") or cls.sub_sport or cls.sport).strip()
            title = format_activity_title(
                raw_title,
                sport=cls.sport,
                sub_sport=cls.sub_sport,
                is_indoor=cls.is_indoor,
                local_date=act_date,
                redact=settings.redact_activity_titles,
            )
            repo.upsert_activity(
                activity_id=act_id_raw,
                start_time_utc=utc_dt_str,
                start_time_local=local_dt_str,
                local_date=act_date,
                title=title,
                sport=cls.sport,
                sub_sport=cls.sub_sport,
                activity_category=cls.activity_category,
                category_source=cls.category_source,
                is_cycling=cls.is_cycling,
                is_indoor=cls.is_indoor,
                recording_device=parsed_fit.recording_device if parsed_fit else None,
                hr_sensor_source=parsed_fit.hr_sensor_source if parsed_fit else "unknown",
                has_fit_parsed=(parsed_fit is not None and parsed_fit.stream is not None),
                metrics=metrics,
                load_tss=load_res.load_tss,
                load_method=load_res.load_method,
                raw_banister_trimp=load_res.raw_banister_trimp,
                applied_weight_kg=thresholds.weight_kg,
                applied_ftp_w=thresholds.effective_ftp(is_indoor=cls.is_indoor),
                applied_lthr_bpm=thresholds.lthr_bpm,
                applied_hrmax_bpm=thresholds.max_hr_bpm,
                applied_rhr_bpm=eff_rhr,
            )

        repo.recompute_and_store_pmc(history_start_date=min_hist, as_of_date=today)
        sync_status = "partial_pending_fit" if fit_remaining_queue > 0 else "ok"
        repo.upsert_sync_state(
            "activities",
            cursor_value=today.isoformat(),
            status=sync_status,
            details={
                "synced_from": eff_start.isoformat(),
                "discovered": activities_discovered,
                "fit_downloaded": fit_downloaded,
                "fit_remaining_queue": fit_remaining_queue,
            },
        )

    return {
        "status": "partial_pending_fit" if fit_remaining_queue > 0 else "ok",
        "synced_range": {"from": eff_start.isoformat(), "to": today.isoformat()},
        "wellness_days_upserted": wellness_upserted,
        "activities_discovered": activities_discovered,
        "fit_files_downloaded_and_parsed": fit_downloaded,
        "fit_files_parsed_from_local_cache": fit_parsed_from_cache,
        "fit_downloads_remaining_in_queue": fit_remaining_queue,
        "garmin_np_ref_discrepancies": ref_discrepancies,
        "auth_token_expires_in_hours": client.token_expires_in_hours,
        "warnings": warnings[:15],
    }


def recompute_all_from_local_cache(
    *,
    settings: AppSettings,
    profile: AthleteProfile,
    repo: CyclingRepository,
) -> dict[str, int]:
    """Recompute metrics and PMC for all stored activities from local `.FIT` cache (0 API calls)."""
    with repo.connect() as conn:
        stored = [dict(r) for r in conn.execute("SELECT * FROM activities ORDER BY local_date ASC").fetchall()]

    recomputed = 0
    for row in stored:
        act_id = int(row["activity_id"])
        act_date = date.fromisoformat(row["local_date"])
        if act_date < profile.athlete.history_start_date:
            continue

        thresholds = profile.resolve_thresholds(act_date)
        daily_rhr, measured_weight = repo.get_rhr_and_weight_on_or_before(act_date)
        if measured_weight is not None:
            thresholds = ThresholdSnapshot(
                effective_from=thresholds.effective_from,
                weight_kg=measured_weight,
                ftp_outdoor_w=thresholds.ftp_outdoor_w,
                ftp_indoor_w=thresholds.ftp_indoor_w,
                lthr_bpm=thresholds.lthr_bpm,
                max_hr_bpm=thresholds.max_hr_bpm,
                resting_hr_default_bpm=thresholds.resting_hr_default_bpm,
            )

        cache_file = fit_cache_path_for_activity(settings.fit_cache_dir, act_date.year, act_id)
        parsed_fit: ParsedFitActivity | None = None
        if cache_file.exists():
            parsed_fit = _safe_parse_fit(cache_file.read_bytes(), thresholds, act_id, [])

        existing_note = repo.get_existing_note_and_override(act_id)
        manual_override = existing_note.get("category_override") if existing_note else None
        rpe_note = existing_note.get("rpe") if existing_note else None

        cls = classify_activity(
            raw_sport=parsed_fit.sport if (parsed_fit and parsed_fit.sport) else row["sport"],
            raw_sub_sport=parsed_fit.sub_sport if (parsed_fit and parsed_fit.sub_sport) else row["sub_sport"],
            garmin_event_type=(
                "transportation"
                if (row["activity_category"] == "commute" and row["category_source"] == "garmin_type")
                else None
            ),
            recording_device=parsed_fit.recording_device if parsed_fit else row["recording_device"],
            detect_commute_from_garmin_type=profile.commute_handling.detect_from_garmin_commute_type,
            manual_override=manual_override,
        )

        if parsed_fit is not None and parsed_fit.stream is not None:
            metrics = compute_activity_metrics(
                parsed_fit,
                api_summary=None,
                profile=profile,
                thresholds=thresholds,
                activity_category=cls.activity_category,
                is_indoor=cls.is_indoor,
            )
            hr_mov = parsed_fit.stream.hr_bpm[parsed_fit.stream.is_moving] if parsed_fit.stream.has_hr else None
            eff_rhr = daily_rhr or thresholds.resting_hr_default_bpm
            load_res = compute_activity_load(
                sport=cls.sport,
                activity_category=cls.activity_category,
                is_indoor=cls.is_indoor,
                moving_time_sec=metrics.moving_time_sec,
                normalized_power_w=metrics.normalized_power_w,
                hr_stream_moving=hr_mov,
                avg_hr_bpm=metrics.avg_hr_bpm,
                rpe=rpe_note,
                daily_rhr_bpm=eff_rhr,
                profile=profile,
                thresholds=thresholds,
            )
            repo.upsert_activity(
                activity_id=act_id,
                start_time_utc=row["start_time_utc"],
                start_time_local=row["start_time_local"],
                local_date=act_date,
                title=format_activity_title(
                    row["title"],
                    sport=cls.sport,
                    sub_sport=cls.sub_sport,
                    is_indoor=cls.is_indoor,
                    local_date=act_date,
                    redact=settings.redact_activity_titles,
                ),
                sport=cls.sport,
                sub_sport=cls.sub_sport,
                activity_category=cls.activity_category,
                category_source=cls.category_source,
                is_cycling=cls.is_cycling,
                is_indoor=cls.is_indoor,
                recording_device=parsed_fit.recording_device or row["recording_device"],
                hr_sensor_source=parsed_fit.hr_sensor_source,
                has_fit_parsed=True,
                metrics=metrics,
                load_tss=load_res.load_tss,
                load_method=load_res.load_method,
                raw_banister_trimp=load_res.raw_banister_trimp,
                applied_weight_kg=thresholds.weight_kg,
                applied_ftp_w=thresholds.effective_ftp(is_indoor=cls.is_indoor),
                applied_lthr_bpm=thresholds.lthr_bpm,
                applied_hrmax_bpm=thresholds.max_hr_bpm,
                applied_rhr_bpm=eff_rhr,
            )
            recomputed += 1

    pmc_days = repo.recompute_and_store_pmc(history_start_date=profile.athlete.history_start_date)
    return {"activities_recomputed_from_fit": recomputed, "pmc_days_updated": pmc_days}


def _safe_parse_fit(
    fit_bytes: bytes,
    thresholds: ThresholdSnapshot,
    activity_id: int,
    warnings: list[str],
) -> ParsedFitActivity | None:
    try:
        return parse_fit_bytes(
            fit_bytes,
            athlete_ftp_w=thresholds.ftp_outdoor_w,
            athlete_hrmax_bpm=thresholds.max_hr_bpm,
        )
    except Exception as exc:
        _LOGGER.warning("Failed to parse .FIT for activity %s: %s", activity_id, exc)
        warnings.append(f"Failed to parse .FIT for activity {activity_id}: {type(exc).__name__}")
        return None


def _extract_activity_timestamps(api_act: dict[str, Any]) -> tuple[str, str, date]:
    raw_local = str(api_act.get("startTimeLocal") or "").strip().replace(" ", "T")
    raw_gmt = str(api_act.get("startTimeGMT") or "").strip().replace(" ", "T")

    if not raw_local and raw_gmt:
        raw_local = raw_gmt
    if not raw_gmt and raw_local:
        raw_gmt = raw_local
    if not raw_local:
        now = datetime.now(UTC)
        return now.isoformat(), now.isoformat(), now.date()

    act_date = date.fromisoformat(raw_local[:10])
    utc_str = raw_gmt if (raw_gmt.endswith("Z") or "+" in raw_gmt[10:]) else f"{raw_gmt}Z"
    return raw_local, utc_str, act_date


def _fetch_and_merge_wellness(
    client: GarminPersonalClientAdapter,
    start_date: date,
    end_date: date,
    *,
    warnings: list[str],
) -> list[dict[str, Any]]:
    by_date: dict[str, dict[str, Any]] = {}

    def ensure_day(d_str: str) -> dict[str, Any]:
        return by_date.setdefault(d_str, {"calendar_date": d_str})

    try:
        for item in client.fetch_daily_summaries(start_date, end_date):
            cdate = item.get("calendarDate")
            if not cdate:
                continue
            row = ensure_day(str(cdate))
            hr = item.get("heartRate")
            if isinstance(hr, dict) and hr.get("restingValue") is not None:
                row["rhr_bpm"] = int(hr["restingValue"])
            elif item.get("restingHeartRate") is not None:
                row["rhr_bpm"] = int(item["restingHeartRate"])

            st = item.get("stress")
            if isinstance(st, dict):
                if st.get("avgLevel") is not None and int(st["avgLevel"]) >= 0:
                    row["stress_avg"] = int(st["avgLevel"])
                if st.get("maxLevel") is not None and int(st["maxLevel"]) >= 0:
                    row["stress_max"] = int(st["maxLevel"])
                if st.get("qualifier"):
                    row["stress_qualifier"] = str(st["qualifier"])
                if st.get("restProportion") is not None:
                    row["stress_rest_pct"] = round(float(st["restProportion"]) * 100.0, 1)
                if st.get("highStressProportion") is not None:
                    row["stress_high_pct"] = round(float(st["highStressProportion"]) * 100.0, 1)

            bb = item.get("bodyBattery")
            if isinstance(bb, dict):
                row["body_battery_min"] = bb.get("minValue")
                row["body_battery_max"] = bb.get("maxValue")
                row["body_battery_wake"] = bb.get("endOfDayValue") or bb.get("latestValue")
    except Exception as exc:
        warnings.append(f"Daily summaries sync warning: {type(exc).__name__}")

    try:
        for hrv in client.fetch_hrv_summaries(start_date, end_date):
            cdate = hrv.get("calendarDate")
            if not cdate:
                continue
            row = ensure_day(str(cdate))
            row["hrv_last_night_avg"] = hrv.get("lastNightAvg")
            row["hrv_last_night_5min_high"] = hrv.get("lastNight5MinHigh")
            row["hrv_weekly_avg"] = hrv.get("weeklyAvg")
            row["hrv_status"] = hrv.get("status")
            base = hrv.get("baseline")
            if isinstance(base, dict):
                row["hrv_base_low_upper"] = base.get("lowUpper")
                row["hrv_base_balanced_low"] = base.get("balancedLow")
                row["hrv_base_balanced_upper"] = base.get("balancedUpper")
    except Exception as exc:
        warnings.append(f"HRV sync warning: {type(exc).__name__}")

    try:
        for resp_item in client.fetch_sleep_respiration_only(start_date, end_date):
            row = ensure_day(resp_item["calendarDate"])
            row["resp_sleep_avg_brpm"] = resp_item.get("resp_sleep_avg_brpm")
            row["resp_sleep_low_brpm"] = resp_item.get("resp_sleep_low_brpm")
            row["resp_sleep_high_brpm"] = resp_item.get("resp_sleep_high_brpm")
    except Exception as exc:
        warnings.append(f"Nocturnal respiration sync warning: {type(exc).__name__}")

    try:
        for cdate, w_kg in client.fetch_weight_measurements(start_date, end_date).items():
            ensure_day(cdate)["weight_kg"] = w_kg
    except Exception as exc:
        warnings.append(f"Weight sync warning: {type(exc).__name__}")

    return [by_date[k] for k in sorted(by_date)]
