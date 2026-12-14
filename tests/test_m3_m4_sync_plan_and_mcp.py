"""Milestone 3 & 4 end-to-end tests: Garmin sync adapter, ZIP safety, plan reconciliation, and MCP tools."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import mcp
import pytest

from cycling_mcp.config import AppSettings, load_athlete_profile
from cycling_mcp.garmin.client_adapter import iter_date_chunks, strip_gps_from_api_activity
from cycling_mcp.garmin.sync_service import sync_from_garmin
from cycling_mcp.garmin.zip_extractor import FitExtractionError, extract_fit_from_zip_bytes
from cycling_mcp.plan.plan_manager import get_training_plan_status_payload, update_training_plan_file
from cycling_mcp.server import create_mcp_server
from cycling_mcp.storage.repository import CyclingRepository


def _make_fake_fit_zip(member_name: str = "12345_ACTIVITY.fit") -> bytes:
    # Minimal 14-byte ANT+ .FIT header signature (14, protocol, profile, data_size=0, b'.FIT', crc)
    fake_fit_header = bytes([14, 0x10, 0x08, 0x08, 0, 0, 0, 0]) + b".FIT" + bytes([0, 0])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member_name, fake_fit_header)
    return buf.getvalue()


class _FakeGarminAdapter:
    """Deterministic double for GarminPersonalClientAdapter carrying canary GPS & sleep stage data."""

    token_expires_in_hours = 23.5

    def fetch_daily_summaries(self, start_date: date, end_date: date) -> list[dict[str, Any]]:
        return [
            {
                "calendarDate": "2026-12-14",
                "heartRate": {"restingValue": 53},
                "stress": {"avgLevel": 24, "maxLevel": 72, "qualifier": "calm", "restProportion": 0.62},
                "bodyBattery": {"minValue": 28, "maxValue": 89, "endOfDayValue": 41},
            },
            {
                "calendarDate": "2026-12-15",
                "heartRate": {"restingValue": 54},
                "stress": {"avgLevel": 26, "maxLevel": 75, "qualifier": "balanced", "restProportion": 0.58},
                "bodyBattery": {"minValue": 25, "maxValue": 85, "endOfDayValue": 38},
            },
        ]

    def fetch_hrv_summaries(self, start_date: date, end_date: date) -> list[dict[str, Any]]:
        return [
            {
                "calendarDate": "2026-12-14",
                "lastNightAvg": 66,
                "lastNight5MinHigh": 82,
                "weeklyAvg": 64,
                "status": "BALANCED",
                "baseline": {"lowUpper": 54, "balancedLow": 56, "balancedUpper": 72},
            },
            {
                "calendarDate": "2026-12-15",
                "lastNightAvg": 65,
                "lastNight5MinHigh": 80,
                "weeklyAvg": 64,
                "status": "BALANCED",
                "baseline": {"lowUpper": 54, "balancedLow": 56, "balancedUpper": 72},
            },
        ]

    def fetch_sleep_respiration_only(self, start_date: date, end_date: date) -> list[dict[str, Any]]:
        # Simulates client_adapter.fetch_sleep_respiration_only output
        return [
            {
                "calendarDate": "2026-12-15",
                "resp_sleep_avg_brpm": 13.7,
                "resp_sleep_low_brpm": 12.0,
                "resp_sleep_high_brpm": 16.0,
            }
        ]

    def fetch_weight_measurements(self, start_date: date, end_date: date) -> dict[str, float]:
        return {"2026-12-14": 69.8}

    def fetch_activities_in_range(self, start_date: date, end_date: date) -> list[dict[str, Any]]:
        raw_commute = {
            "activityId": 5001,
            "activityName": "Morning Bike Commute",
            "startTimeLocal": "2026-12-15 08:05:00",
            "startTimeGMT": "2026-12-15 07:05:00",
            "activityType": {"typeKey": "commuting"},
            "eventType": {"typeKey": "transportation"},
            "elapsedDuration": 1900.0,
            "movingDuration": 1800.0,
            "distance": 9500.0,
            "elevationGain": 42.0,
            "averageHR": 188.0,  # Noisy wrist OHR spike!
            "maxHR": 199.0,
            "startLatitude": 37.774929,
            "startLongitude": -122.419416,
            "endLatitude": 37.804363,
            "endLongitude": -122.271111,
            "polyline": "SECRET_HOME_POLYLINE",
        }
        raw_workout = {
            "activityId": 5002,
            "activityName": "Zwift - Endurance Z2",
            "startTimeLocal": "2026-12-15 18:00:00",
            "startTimeGMT": "2026-12-15 17:00:00",
            "activityType": {"typeKey": "virtual_ride"},
            "eventType": {"typeKey": "training"},
            "elapsedDuration": 3600.0,
            "movingDuration": 3600.0,
            "distance": 31000.0,
            "elevationGain": 380.0,  # Virtual Zwift climb -> must become 0 outdoor elevation!
            "avgPower": 132.0,
            "normPower": 135.0,
            "maxPower": 210.0,
            "maxAvgPower_60": 180.0,
            "maxAvgPower_300": 152.0,
            "maxAvgPower_1200": 140.0,
            "averageHR": 158.0,
            "maxHR": 169.0,
            "startLatitude": -11.64,  # Watopia virtual coordinate -> must also be stripped!
            "startLongitude": 166.95,
        }
        return [strip_gps_from_api_activity(raw_commute), strip_gps_from_api_activity(raw_workout)]

    def download_activity_zip(self, activity_id: int) -> bytes | None:
        return None  # Exercises summary fallback cleanly without network


def test_zip_extractor_and_chunking_safety() -> None:
    chunks = list(iter_date_chunks(date(2026, 1, 1), date(2026, 3, 5), max_days=28))
    assert len(chunks) == 3
    assert chunks[0] == (date(2026, 1, 1), date(2026, 1, 28))
    assert chunks[-1][1] == date(2026, 3, 5)

    valid_zip = _make_fake_fit_zip()
    extracted = extract_fit_from_zip_bytes(valid_zip)
    assert extracted is not None and extracted[8:12] == b".FIT"

    # Reject zip-slip path traversal
    evil_zip = _make_fake_fit_zip("../outside.fit")
    with pytest.raises(FitExtractionError):
        extract_fit_from_zip_bytes(evil_zip)


def test_end_to_end_sync_plan_reconciliation_and_mcp_protocol(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_dir = tmp_path / "data"
    plan_file = tmp_path / "training_plan.md"
    orig_plan = (repo_root / "training_plan.example.md").read_text(encoding="utf-8")
    plan_file.write_text(orig_plan, encoding="utf-8")

    monkeypatch.setenv("CYCLING_MCP_DATA_DIR", str(data_dir))
    monkeypatch.setenv("CYCLING_MCP_PROFILE_PATH", str(repo_root / "athlete_profile.example.yaml"))
    monkeypatch.setenv("CYCLING_MCP_PLAN_PATH", str(plan_file))

    settings = AppSettings()
    profile = load_athlete_profile(settings.resolved_profile_path)
    repo = CyclingRepository(settings.db_path)

    fake_client = _FakeGarminAdapter()
    sync_res = sync_from_garmin(
        settings=settings,
        profile=profile,
        repo=repo,
        client=fake_client,  # type: ignore[arg-type]
        start_date=date(2026, 12, 14),
        end_date=date(2026, 12, 15),
    )
    assert sync_res["status"] == "ok"
    assert sync_res["activities_discovered"] == 2
    assert sync_res["wellness_days_upserted"] == 2

    # Plan reconciliation check: Tuesday 2026-12-15 has BOTH a morning commute and an evening Z2 workout.
    # Only the workout should count toward actual_workout_tss, while commute sits in background_commutes!
    plan_status = get_training_plan_status_payload(
        plan_path=plan_file,
        repo=repo,
        today=date(2026, 12, 15),
    )
    w51 = plan_status["weeks_reconciliation"][0]
    assert w51["week"] == "2026-W51"
    assert w51["background_commutes"]["rides"] == 1
    assert w51["background_commutes"]["est_tss"] == 14.0
    tue_entry = [d for d in w51["days"] if d["date"] == "2026-12-15"][0]
    assert tue_entry["status"] == "completed"
    assert len(tue_entry["actual_workouts"]) == 1
    assert tue_entry["actual_workouts"][0]["activity_id"] == 5002

    # Guard against unconfirmed plan updates
    with pytest.raises(ValueError, match="user_confirmed=True"):
        update_training_plan_file(
            plan_path=plan_file,
            backups_dir=settings.plan_backups_dir,
            repo=repo,
            updated_markdown=orig_plan,
            reason_summary="Test modification",
            user_confirmed=False,
        )

    # Exercise the real MCP protocol in-memory using `mcp.Client(server)`
    server = create_mcp_server()

    async def _exercise_mcp() -> None:
        async with mcp.Client(server) as client:
            tools_res = await client.list_tools()
            tool_names = {t.name for t in tools_res.tools}
            assert {
                "sync_garmin_data",
                "get_wellness_trends",
                "list_recent_activities",
                "get_activity_analysis",
                "get_training_load_pmc",
                "compare_periods_macro",
                "get_training_plan_status",
                "update_training_plan",
                "save_activity_note",
            } == tool_names

            # 1. Wellness trends (no sleep stages, nocturnal respiration present)
            w_call = await client.call_tool("get_wellness_trends", {"as_of_date": "2026-12-15"})
            w_text = json.dumps([c.model_dump() for c in w_call.content])
            assert "13.7" in w_text
            assert "sleepScore" not in w_text

            # 2. Recent activities excludes commute by default
            l_call = await client.call_tool("list_recent_activities", {})
            l_text = w_call_to_text(l_call)
            l_json = json.loads(l_text)
            assert l_json["count"] == 1
            assert l_json["activities"][0]["activity_id"] == 5002
            assert l_json["activities"][0]["elev_m"] == 0.0  # Virtual elevation zeroed!

            # 3. Save subjective note on latest workout & inspect full analysis
            await client.call_tool(
                "save_activity_note",
                {
                    "activity_id": "latest",
                    "note_text": "Warm room, steady Z2 felt good.",
                    "rpe": 5.5,
                    "tags": ["warm_room"],
                },
            )
            a_call = await client.call_tool("get_activity_analysis", {"activity_id": 5002})
            a_json = json.loads(w_call_to_text(a_call))
            assert a_json["user_note"]["rpe"] == 5.5
            assert a_json["same_day_morning_context"]["hrv_night_ms"] == 65
            assert a_json["summary"]["virtual_elev_gain_m"] == 380.0
            assert a_json["summary"]["outdoor_elev_gain_m"] == 0.0

            # 4. Approved training plan update creates backup
            upd_call = await client.call_tool(
                "update_training_plan",
                {
                    "updated_markdown": orig_plan,
                    "reason_summary": "Fine-tuned Thursday sweet spot session",
                    "user_confirmed": True,
                    "expected_prev_sha256": plan_status["plan_sha256"],
                },
            )
            upd_json = json.loads(w_call_to_text(upd_call))
            assert upd_json["status"] == "updated"
            assert Path(upd_json["backup_file"]).exists()

            # 5. Global privacy assertion across all MCP responses and raw SQLite DB
            for forbidden_canary in ("37.7749", "-122.4194", "SECRET_HOME_POLYLINE", "-11.64"):
                assert forbidden_canary not in l_text
                assert forbidden_canary not in json.dumps(a_json)
                assert forbidden_canary.encode() not in settings.db_path.read_bytes()

    asyncio.run(_exercise_mcp())


def w_call_to_text(result: Any) -> str:
    for block in result.content:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            return text
    raise AssertionError(f"No text content block in tool result: {result}")


def test_save_note_preserves_hrtss_and_rpe_and_title_redaction_and_changelog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Bug #4 (hrTSS & RPE preservation), Bug #7 (form_zone), P2 (title redaction), and English changelog."""
    repo_root = Path(__file__).resolve().parents[1]
    profile = load_athlete_profile(repo_root / "athlete_profile.example.yaml")
    snap = profile.resolve_thresholds(date(2026, 12, 15))
    db_path = tmp_path / "data" / "cycling.db"
    repo = CyclingRepository(db_path)
    repo.init_schema()

    # Insert an HR-only workout with a higher 1 Hz raw_banister_trimp than avg_hr alone would yield
    import numpy as np

    from cycling_mcp.metrics.load_pmc import compute_banister_trimp_and_hrtss
    from cycling_mcp.metrics.power_hr import compute_activity_metrics

    hr_stream = np.concatenate([np.full(1800, 140.0), np.full(1800, 180.0)])
    raw_trimp_1hz, hrtss_1hz = compute_banister_trimp_and_hrtss(
        hr_stream,
        duration_sec=3600.0,
        rhr_bpm=52,
        hrmax_bpm=190,
        lthr_bpm=170,
        sex="male",
    )
    avg_hr_val = float(np.mean(hr_stream))  # 160 bpm -> flat avg_hr would underestimate TRIMP!
    _, hrtss_from_avg = compute_banister_trimp_and_hrtss(
        avg_hr_val,
        duration_sec=3600.0,
        rhr_bpm=52,
        hrmax_bpm=190,
        lthr_bpm=170,
        sex="male",
    )
    assert hrtss_1hz > hrtss_from_avg + 5.0

    m = compute_activity_metrics(
        None,
        api_summary={"elapsedDuration": 3600.0, "movingDuration": 3600.0, "averageHR": avg_hr_val},
        profile=profile,
        thresholds=snap,
        activity_category="workout",
        is_indoor=False,
    )
    repo.upsert_activity(
        activity_id=7001,
        start_time_utc="2026-12-15T09:00:00+00:00",
        start_time_local="2026-12-15T10:00:00",
        local_date=date(2026, 12, 15),
        title="Budapest Cycling",
        sport="cycling",
        sub_sport="road_biking",
        activity_category="workout",
        category_source="garmin_type",
        is_cycling=True,
        is_indoor=False,
        recording_device="edge",
        hr_sensor_source="external_strap",
        has_fit_parsed=True,
        metrics=m,
        load_tss=hrtss_1hz,
        load_method="hr_trimp_tss",
        raw_banister_trimp=raw_trimp_1hz,
        applied_weight_kg=snap.weight_kg,
        applied_ftp_w=snap.ftp_outdoor_w,
        applied_lthr_bpm=snap.lthr_bpm,
        applied_hrmax_bpm=snap.max_hr_bpm,
        applied_rhr_bpm=52,
    )

    # First note sets RPE=7.5; second note omits RPE -> both hrTSS and RPE must be preserved!
    r1 = repo.save_activity_note(
        activity_id=7001,
        note_text="Hard tempo intervals",
        rpe=7.5,
        tags=["tempo"],
        category_override=None,
        profile=profile,
    )
    assert r1["load_tss"] == hrtss_1hz
    assert r1["rpe"] == 7.5

    r2 = repo.save_activity_note(
        activity_id=7001,
        note_text="Updated note text",
        rpe=None,
        tags=None,
        category_override=None,
        profile=profile,
    )
    assert r2["load_tss"] == hrtss_1hz
    assert r2["rpe"] == 7.5
    assert r2["tags"] == ["tempo"]

    # PMC form_zone uses tsb_pre_activity (0.0 on first day -> neutral_maintenance, not post-ride fatigue)
    pmc_res = repo.query_pmc_range(days=7, resolution="daily")
    assert pmc_res["current"]["tsb_pre_activity"] == 0.0
    assert pmc_res["current"]["form_zone"] == "neutral_maintenance"

    # Title redaction via CYCLING_MCP_REDACT_TITLES=true hides city name in MCP tools
    plan_file = tmp_path / "training_plan.md"
    en_plan = (
        "# Training Plan\n\n"
        "| Date | Day | Type | Target min | Target TSS | Notes |\n"
        "| :--- | :--- | :--- | :---: | :---: | :--- |\n"
        "| 2026-12-15 | Tue | endurance_z2 | 60 | 50 | Steady Z2 |\n\n"
        "## 5. Changelog\n"
        "- `2026-12-01` – Initial plan.\n"
    )
    plan_file.write_text(en_plan, encoding="utf-8")

    monkeypatch.setenv("CYCLING_MCP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CYCLING_MCP_PROFILE_PATH", str(repo_root / "athlete_profile.example.yaml"))
    monkeypatch.setenv("CYCLING_MCP_PLAN_PATH", str(plan_file))
    monkeypatch.setenv("CYCLING_MCP_REDACT_TITLES", "true")

    server = create_mcp_server()

    async def _check_redaction() -> None:
        async with mcp.Client(server) as client:
            l_res = json.loads(w_call_to_text(await client.call_tool("list_recent_activities", {})))
            assert "Budapest" not in l_res["activities"][0]["title"]
            assert l_res["activities"][0]["title"] == "Road Biking (2026-12-15)"

            a_res = json.loads(w_call_to_text(await client.call_tool("get_activity_analysis", {"activity_id": 7001})))
            assert "Budapest" not in a_res["title"]

            p_res = json.loads(w_call_to_text(await client.call_tool("get_training_plan_status", {})))
            tue = p_res["weeks_reconciliation"][0]["days"][0]
            assert "Budapest" not in tue["actual_workouts"][0]["title"]

    asyncio.run(_check_redaction())

    # English ## 5. Changelog header appends cleanly without duplicating header
    upd = update_training_plan_file(
        plan_path=plan_file,
        backups_dir=tmp_path / "backups",
        repo=repo,
        updated_markdown=en_plan,
        reason_summary="Adjusted Tuesday volume",
        user_confirmed=True,
    )
    assert upd["status"] == "updated"
    updated_text = plan_file.read_text(encoding="utf-8")
    assert updated_text.count("## 5. Changelog") == 1
    assert "Adjusted Tuesday volume" in updated_text
