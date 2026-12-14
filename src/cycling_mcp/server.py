"""Model Context Protocol (MCP) server over stdio exposing cycling physiology & plan tools."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import date, timedelta
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from .config import AppSettings, AthleteProfile, format_activity_title, load_athlete_profile
from .garmin.client_adapter import GarminPersonalClientAdapter
from .garmin.sync_service import sync_from_garmin
from .metrics.wellness import compute_wellness_trends_payload
from .plan.plan_manager import get_training_plan_status_payload, update_training_plan_file
from .storage.macro_queries import compare_periods_macro as run_macro_query
from .storage.repository import CyclingRepository

_SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"(ApiKey\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
)


class _SecretRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for pat in _SECRET_PATTERNS:
            msg = pat.sub(r"\1[REDACTED]", msg)
        record.msg = msg
        record.args = ()
        return True


def configure_stderr_logging() -> None:
    """Ensure all logs go strictly to stderr (stdout belongs exclusively to MCP JSON-RPC)."""
    root = logging.getLogger()
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    handler.addFilter(_SecretRedactingFilter())
    root.addHandler(handler)
    root.setLevel(logging.WARNING)


def _strip_nones(obj: Any) -> Any:
    """Recursively drop `None` keys to minimize LLM context token usage."""
    if isinstance(obj, dict):
        return {k: _strip_nones(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_nones(item) for item in obj]
    return obj


def _runtime() -> tuple[AppSettings, AthleteProfile, CyclingRepository]:
    settings = AppSettings()
    settings.ensure_runtime_dirs()
    profile = load_athlete_profile(settings.resolved_profile_path)
    repo = CyclingRepository(settings.db_path)
    repo.init_schema()
    return settings, profile, repo


READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    idempotent_hint=True,
    destructive_hint=False,
    open_world_hint=False,
)

LOCAL_SYNC_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    idempotent_hint=True,
    destructive_hint=False,
    open_world_hint=True,
)

LOCAL_WRITE_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    idempotent_hint=True,
    destructive_hint=False,
    open_world_hint=False,
)


def create_mcp_server() -> MCPServer:
    mcp = MCPServer(
        name="cycling-garmin-mcp",
        title="Cycling Garmin Connect Physiology & Training Plan MCP",
        instructions=(
            "Local cycling physiology and dynamic training plan MCP server. "
            "GPS coordinates are stripped before SQLite storage and MCP tool responses "
            "(raw .FIT files remain cached locally on disk for offline recomputation). "
            "Commutes are separated from workouts so optical wrist-HR noise never contaminates "
            "training metrics or plan adherence."
        ),
        version="0.1.0",
    )

    @mcp.tool(
        name="sync_garmin_data",
        description=(
            "Synchronize recent wellness (HRV, RHR, nocturnal respiration, stress) and activities "
            "(.FIT streams) from Garmin Connect Personal API into local SQLite, then update CTL/ATL/TSB."
        ),
        annotations=LOCAL_SYNC_ANNOTATIONS,
    )
    def sync_garmin_data(
        lookback_days: int = 14,
        max_fit_downloads: int = 25,
        include_wellness: bool = True,
        include_activities: bool = True,
    ) -> dict[str, Any]:
        settings, profile, repo = _runtime()
        lookback = max(1, min(lookback_days, 365))
        max_fit = max(0, min(max_fit_downloads, 100))
        with GarminPersonalClientAdapter(settings) as client:
            res = sync_from_garmin(
                settings=settings,
                profile=profile,
                repo=repo,
                client=client,
                lookback_days=lookback,
                max_fit_downloads=max_fit,
                include_wellness=include_wellness,
                include_activities=include_activities,
            )
        return _strip_nones(res)

    @mcp.tool(
        name="get_wellness_trends",
        description=(
            "Get daily HRV, RHR, nocturnal respiration rate, and daytime stress alongside "
            "7d, 14d, and 28d (4-week) rolling baselines, HRV CV%, and readiness flags (excludes sleep stages)."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
    )
    def get_wellness_trends(
        as_of_date: str | None = None,
        daily_history_days: int = 14,
        include_body_battery: bool = False,
    ) -> dict[str, Any]:
        _settings, _profile, repo = _runtime()
        ref_d = date.fromisoformat(as_of_date) if as_of_date else date.today()
        hist_days = max(1, min(daily_history_days, 60))
        query_start = ref_d - timedelta(days=max(28, hist_days) + 2)
        rows = repo.fetch_wellness_range(query_start, ref_d)
        payload = compute_wellness_trends_payload(
            rows,
            as_of_date=ref_d,
            daily_history_days=hist_days,
            include_body_battery=include_body_battery,
        )
        return _strip_nones(payload)

    @mcp.tool(
        name="list_recent_activities",
        description=(
            "List recent workouts in compact token-efficient format. Excludes bicycle commutes by default "
            "(set include_commutes=True or only_commutes=True to inspect commutes)."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
    )
    def list_recent_activities(
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 15,
        sport: Literal[
            "all", "cycling", "running", "hiking", "xc_skiing", "alpine_skiing", "strength", "other"
        ] = "all",
        environment: Literal["all", "indoor", "outdoor"] = "all",
        include_commutes: bool = False,
        only_commutes: bool = False,
    ) -> dict[str, Any]:
        settings, _profile, repo = _runtime()
        s_d = date.fromisoformat(start_date) if start_date else None
        e_d = date.fromisoformat(end_date) if end_date else None
        rows = repo.query_recent_activities(
            start_date=s_d,
            end_date=e_d,
            limit=max(1, min(limit, 50)),
            sport=sport,
            environment=environment,
            include_commutes=include_commutes,
            only_commutes=only_commutes,
        )
        items = [
            {
                "activity_id": r["activity_id"],
                "date": r["local_date"],
                "title": format_activity_title(
                    r["title"],
                    sport=r["sport"],
                    sub_sport=r["sub_sport"],
                    is_indoor=bool(r["is_indoor"]),
                    local_date=r["local_date"],
                    redact=settings.redact_activity_titles,
                ),
                "sport": r["sport"],
                "sub_sport": r["sub_sport"],
                "category": r["activity_category"],
                "indoor": bool(r["is_indoor"]),
                "moving_min": round(float(r["moving_time_sec"]) / 60.0, 1),
                "dist_km": round(float(r["distance_m"]) / 1000.0, 1) if r["distance_m"] is not None else None,
                "elev_m": round(float(r["elevation_gain_m"]), 0),
                "np_w": r["normalized_power_w"],
                "w_kg_np": r["w_per_kg_np"],
                "avg_hr_bpm": r["avg_hr_bpm"],
                "hr_sensor": r["hr_sensor_source"],
                "if": r["intensity_factor"],
                "ef_z2": r["ef_steady_z2"] or r["ef_overall"],
                "decoupling_pct": r["aerobic_decoupling_pct"] if r["decoupling_valid"] else None,
                "load_tss": r["load_tss"],
                "load_method": r["load_method"],
                "has_note": bool(r["has_note"]),
            }
            for r in rows
        ]
        return _strip_nones({"count": len(items), "activities": items})

    @mcp.tool(
        name="get_activity_analysis",
        description=(
            "Deep physiological analysis of a single activity (pass integer activity_id or 'latest'): "
            "zones, climbs/laps/steady-Z2 blocks, peak W & W/kg, durability after 15 kJ/kg, EF, Pw:Hr decoupling, "
            "60s/120s HRR, relative altitude-power-HR profile, morning wellness context, and user notes."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
    )
    def get_activity_analysis(
        activity_id: int | str = "latest",
        include_profile_samples: bool = True,
    ) -> dict[str, Any]:
        settings, _profile, repo = _runtime()
        resolved_id = repo.resolve_activity_id(activity_id)
        if resolved_id is None:
            return {"error": f"No matching activity found for {activity_id!r}."}

        detail = repo.query_activity_full_detail(resolved_id)
        if detail is None:
            return {"error": f"Activity {resolved_id} not found."}

        a = detail["activity"]
        wt = float(a["applied_weight_kg"] or 70.0)

        def _mmp(val: Any) -> dict[str, float] | None:
            if val is None:
                return None
            w = round(float(val), 1)
            return {"w": w, "w_kg": round(w / wt, 2)}

        p_zones = json.loads(a["power_zones_sec_json"]) if a["power_zones_sec_json"] else None
        h_zones = json.loads(a["hr_zones_sec_json"]) if a["hr_zones_sec_json"] else None
        g_dist = json.loads(a["grade_dist_sec_json"]) if a["grade_dist_sec_json"] else None

        zones_min: dict[str, Any] = {}
        if p_zones:
            zones_min["power_min"] = {k: round(v / 60.0, 1) for k, v in p_zones.items()}
        if h_zones:
            zones_min["hr_min"] = {k: round(v / 60.0, 1) for k, v in h_zones.items()}

        grade_pct_time: dict[str, float] | None = None
        if g_dist and sum(g_dist.values()) > 0:
            tot_g = float(sum(g_dist.values()))
            grade_pct_time = {k: round((v / tot_g) * 100.0, 1) for k, v in g_dist.items()}

        morning_ctx: dict[str, Any] = {}
        w_today = detail["wellness_today"]
        b28 = detail["wellness_28d_means"] or {}
        if w_today:
            morning_ctx["hrv_night_ms"] = w_today.get("hrv_last_night_avg")
            if w_today.get("hrv_last_night_avg") is not None and b28.get("hrv_28d") is not None:
                morning_ctx["hrv_vs_28d_delta_ms"] = round(
                    float(w_today["hrv_last_night_avg"]) - float(b28["hrv_28d"]), 1
                )
            morning_ctx["rhr_bpm"] = w_today.get("rhr_bpm")
            if w_today.get("rhr_bpm") is not None and b28.get("rhr_28d") is not None:
                morning_ctx["rhr_vs_28d_delta_bpm"] = round(float(w_today["rhr_bpm"]) - float(b28["rhr_28d"]), 1)
            morning_ctx["resp_sleep_avg_brpm"] = w_today.get("resp_sleep_avg_brpm")
            morning_ctx["stress_avg"] = w_today.get("stress_avg")
        if detail["pmc_today"]:
            morning_ctx["tsb_pre_activity"] = detail["pmc_today"].get("tsb_pre_activity")

        note_obj = None
        if detail["note"]:
            n = detail["note"]
            note_obj = {
                "rpe": n.get("rpe"),
                "tags": json.loads(n["tags_json"]) if n.get("tags_json") else None,
                "category_override": n.get("category_override"),
                "note_text": n.get("note_text"),
            }

        blocks_out = [
            {
                "source": b["block_source"],
                "idx": b["block_index"],
                "label": b["block_label"],
                "min": round(float(b["duration_sec"]) / 60.0, 1),
                "dist_km": round(float(b["distance_m"]) / 1000.0, 2) if b["distance_m"] is not None else None,
                "elev_m": b["elev_gain_m"],
                "grade_pct": b["avg_grade_pct"],
                "vam": b["vam_m_per_h"],
                "avg_w": b["avg_power_w"],
                "np_w": b["np_w"],
                "w_kg": b["w_per_kg"],
                "avg_hr": b["avg_hr_bpm"],
                "max_hr": b["max_hr_bpm"],
                "rpm": b["avg_cadence_rpm"],
                "ef": b["ef"],
                "decoupling_pct": b["decoupling_pct"],
                "end_hrr_60s_bpm": b["end_hrr_60s_bpm"],
                "temp_c": b["avg_temp_c"],
            }
            for b in detail["blocks"]
        ]

        payload: dict[str, Any] = {
            "activity_id": a["activity_id"],
            "start_local": a["start_time_local"],
            "title": format_activity_title(
                a["title"],
                sport=a["sport"],
                sub_sport=a["sub_sport"],
                is_indoor=bool(a["is_indoor"]),
                local_date=a["local_date"],
                redact=settings.redact_activity_titles,
            ),
            "sport": a["sport"],
            "sub_sport": a["sub_sport"],
            "category": a["activity_category"],
            "indoor": bool(a["is_indoor"]),
            "sensors": {
                "recording_device": a["recording_device"],
                "has_power": bool(a["has_power"]),
                "hr_sensor": a["hr_sensor_source"],
                "hr_quality_reliable": bool(a["hr_quality_reliable"]),
            },
            "athlete_snapshot": {
                "weight_kg": a["applied_weight_kg"],
                "ftp_w": a["applied_ftp_w"],
                "lthr_bpm": a["applied_lthr_bpm"],
                "hrmax_bpm": a["applied_hrmax_bpm"],
            },
            "summary": {
                "elapsed_min": round(float(a["elapsed_time_sec"]) / 60.0, 1),
                "moving_min": round(float(a["moving_time_sec"]) / 60.0, 1),
                "stop_ratio_pct": a["stop_ratio_pct"],
                "stop_count": a["stop_count"],
                "dist_km": round(float(a["distance_m"]) / 1000.0, 2) if a["distance_m"] is not None else None,
                "outdoor_elev_gain_m": a["elevation_gain_m"],
                "virtual_elev_gain_m": a["virtual_elev_gain_m"],
                "vam_m_per_h": a["vam_m_per_h"],
                "avg_speed_kmh": a["avg_speed_kmh"],
                "work_kj": a["work_kj"],
                "kj_per_kg": a["kj_per_kg"],
                "avg_power_w": a["avg_power_w"],
                "max_power_w": a["max_power_w"],
                "np_w": a["normalized_power_w"],
                "w_per_kg_np": a["w_per_kg_np"],
                "if": a["intensity_factor"],
                "vi": a["variability_index"],
                "avg_torque_nm": a["avg_torque_nm"],
                "avg_hr_bpm": a["avg_hr_bpm"],
                "max_hr_bpm": a["max_hr_bpm"],
                "avg_cadence_rpm": a["avg_cadence_rpm"],
                "low_cadence_grind_pct": a["low_cadence_grind_pct"],
                "avg_temp_c": a["avg_temp_c"],
                "max_temp_c": a["max_temp_c"],
                "load_tss": a["load_tss"],
                "load_method": a["load_method"],
            },
            "physiology": {
                "ef_overall": a["ef_overall"],
                "ef_steady_z2": a["ef_steady_z2"],
                "z2_steady_min": (
                    round(float(a["z2_steady_duration_sec"]) / 60.0, 1) if a["z2_steady_duration_sec"] else None
                ),
                "aerobic_decoupling_pct": a["aerobic_decoupling_pct"],
                "decoupling_valid": bool(a["decoupling_valid"]),
                "decoupling_note": a["decoupling_note"],
                "hrr_60s_bpm": a["hrr_60s_bpm"],
                "hrr_120s_bpm": a["hrr_120s_bpm"],
                "hrr_start_bpm": a["hrr_start_bpm"],
                "hrr_method": a["hrr_method"] if a["hrr_method"] != "unavailable" else None,
            },
            "peak_powers": {
                "5s": _mmp(a["mmp_5s_w"]),
                "1m": _mmp(a["mmp_60s_w"]),
                "5m": _mmp(a["mmp_300s_w"]),
                "20m": _mmp(a["mmp_1200s_w"]),
                "60m": _mmp(a["mmp_3600s_w"]),
                "5m_after_15kj_kg": _mmp(a["mmp_300s_after_15kj_kg_w"]),
            },
            "time_in_zones": zones_min or None,
            "terrain_grade_pct_moving_time": grade_pct_time,
            "blocks": blocks_out or None,
            "same_day_morning_context": morning_ctx or None,
            "user_note": note_obj,
        }

        if include_profile_samples and a["downsampled_profile_json"]:
            payload["profile_samples"] = json.loads(a["downsampled_profile_json"])

        return _strip_nones(payload)

    @mcp.tool(
        name="get_training_load_pmc",
        description=(
            "Get Performance Management Chart metrics (CTL, ATL, TSB, 7d/28d Ramp Rate, Foster Monotony & Strain), "
            "separating true cycling workouts from background commutes and cross-training."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
    )
    def get_training_load_pmc(
        days: int = 42,
        resolution: Literal["daily", "weekly"] = "weekly",
    ) -> dict[str, Any]:
        _settings, _profile, repo = _runtime()
        res = repo.query_pmc_range(days=max(7, min(days, 365)), resolution=resolution)
        return _strip_nones(res)

    @mcp.tool(
        name="compare_periods_macro",
        description=(
            "SQL-powered weekly, monthly, or multi-season comparison (2024 vs 2025 vs 2026) without dumping raw rows. "
            "Returns volume, outdoor climbing, median steady-Z2 EF, valid Pw:Hr decoupling, best W & W/kg MMP, "
            "zone polarization %, wellness averages, and separate commute volume."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
    )
    def compare_periods_macro(
        mode: Literal["timeline_buckets", "named_periods"] = "timeline_buckets",
        bucket_size: Literal["week", "month"] = "month",
        start_date: str | None = None,
        end_date: str | None = None,
        periods: list[dict[str, str]] | None = None,
        cycling_only: bool = True,
    ) -> dict[str, Any]:
        _settings, _profile, repo = _runtime()
        res = run_macro_query(
            repo,
            mode=mode,
            bucket_size=bucket_size,
            start_date=date.fromisoformat(start_date) if start_date else None,
            end_date=date.fromisoformat(end_date) if end_date else None,
            periods=periods,
            cycling_only=cycling_only,
        )
        return _strip_nones(res)

    @mcp.tool(
        name="get_training_plan_status",
        description=(
            "Read `training_plan.md` and automatically reconcile planned workouts against actual completed "
            "workouts in SQLite (keeping commutes separate so they don't falsely mark workouts done)."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
    )
    def get_training_plan_status() -> dict[str, Any]:
        settings, _profile, repo = _runtime()
        res = get_training_plan_status_payload(
            plan_path=settings.resolved_plan_path,
            repo=repo,
            redact_titles=settings.redact_activity_titles,
        )
        return _strip_nones(res)

    @mcp.tool(
        name="update_training_plan",
        description=(
            "Update `training_plan.md` ONLY after explicit user approval (`user_confirmed=True`). "
            "Creates an automatic timestamped backup in `data/plan_backups/` and automatically appends "
            "a changelog entry from `reason_summary` (no need to manually add a duplicate changelog line)."
        ),
        annotations=LOCAL_WRITE_ANNOTATIONS,
    )
    def update_training_plan(
        updated_markdown: str,
        reason_summary: str,
        user_confirmed: bool = False,
        expected_prev_sha256: str | None = None,
    ) -> dict[str, Any]:
        settings, _profile, repo = _runtime()
        res = update_training_plan_file(
            plan_path=settings.resolved_plan_path,
            backups_dir=settings.plan_backups_dir,
            repo=repo,
            updated_markdown=updated_markdown,
            reason_summary=reason_summary,
            user_confirmed=user_confirmed,
            expected_prev_sha256=expected_prev_sha256,
        )
        return _strip_nones(res)

    @mcp.tool(
        name="save_activity_note",
        description=(
            "Save an optional subjective context note (e.g. 'hot room', 'low carbs', 'heavy legs'), "
            "optional RPE (1-10), tags, or `category_override` ('workout' | 'commute' | 'other_sport') "
            "for an activity_id or 'latest'."
        ),
        annotations=LOCAL_WRITE_ANNOTATIONS,
    )
    def save_activity_note(
        note_text: str,
        activity_id: int | str = "latest",
        rpe: float | None = None,
        tags: list[str] | None = None,
        category_override: Literal["workout", "commute", "other_sport"] | None = None,
    ) -> dict[str, Any]:
        _settings, profile, repo = _runtime()
        resolved_id = repo.resolve_activity_id(activity_id)
        if resolved_id is None:
            raise ValueError(f"No matching activity found for {activity_id!r}.")
        res = repo.save_activity_note(
            activity_id=resolved_id,
            note_text=note_text,
            rpe=rpe,
            tags=tags,
            category_override=category_override,
            profile=profile,
        )
        return _strip_nones(res)

    return mcp


def run_stdio_server() -> None:
    configure_stderr_logging()
    server = create_mcp_server()
    server.run(transport="stdio")
