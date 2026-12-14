"""Read, reconcile against SQLite actuals, and safely update `training_plan.md`."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from ..config import format_activity_title
from ..storage.repository import CyclingRepository

PLAN_ROW_RE = re.compile(
    r"^\|\s*(\d{4}-\d{2}-\d{2})\s*\|\s*([^|]*)\|\s*([^|]*)\|\s*([^|]*)\|\s*([^|]*)\|\s*([^|]*)\|\s*$"
)


@dataclass(frozen=True, slots=True)
class PlannedDay:
    plan_date: date
    day_label: str
    workout_type: str
    target_minutes: float
    target_tss: float
    structure_note: str


def _sha256_text(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def parse_planned_days(markdown_text: str) -> list[PlannedDay]:
    days: list[PlannedDay] = []
    for line in markdown_text.splitlines():
        m = PLAN_ROW_RE.match(line.strip())
        if not m:
            continue
        d_str, day_lbl, w_type, min_str, tss_str, note = (g.strip() for g in m.groups())
        try:
            p_date = date.fromisoformat(d_str)
        except ValueError:
            continue

        def _parse_num(s: str) -> float:
            cleaned = s.replace(",", ".").strip()
            try:
                return float(cleaned)
            except ValueError:
                return 0.0

        days.append(
            PlannedDay(
                plan_date=p_date,
                day_label=day_lbl,
                workout_type=w_type,
                target_minutes=_parse_num(min_str),
                target_tss=_parse_num(tss_str),
                structure_note=note,
            )
        )
    days.sort(key=lambda x: x.plan_date)
    return days


def get_training_plan_status_payload(
    *,
    plan_path: Path,
    repo: CyclingRepository,
    today: date | None = None,
    redact_titles: bool = False,
) -> dict[str, Any]:
    """Read `training_plan.md` and reconcile planned workouts vs. actual SQLite workouts."""
    if not plan_path.exists():
        raise FileNotFoundError(f"Training plan file not found at {plan_path}")

    ref_today = today or date.today()
    md_text = plan_path.read_text(encoding="utf-8")
    plan_hash = _sha256_text(md_text)
    planned_days = parse_planned_days(md_text)

    if not planned_days:
        return {
            "plan_sha256": plan_hash,
            "as_of_date": ref_today.isoformat(),
            "markdown_content": md_text,
            "weeks_reconciliation": [],
        }

    min_d = planned_days[0].plan_date
    max_d = planned_days[-1].plan_date

    # Fetch all activities (including commutes separately!) across the planned window
    all_acts = repo.query_recent_activities(
        start_date=min_d,
        end_date=max_d,
        limit=500,
        include_commutes=True,
    )
    workouts_by_date: dict[date, list[dict[str, Any]]] = {}
    commutes_by_week: dict[str, list[dict[str, Any]]] = {}

    for act in all_acts:
        ad = date.fromisoformat(act["local_date"])
        iso = ad.isocalendar()
        w_key = f"{iso.year}-W{iso.week:02d}"
        if act["activity_category"] == "commute":
            commutes_by_week.setdefault(w_key, []).append(act)
        else:
            workouts_by_date.setdefault(ad, []).append(act)

    # Group planned days by ISO week
    weeks_map: dict[str, list[PlannedDay]] = {}
    for pd in planned_days:
        iso = pd.plan_date.isocalendar()
        w_key = f"{iso.year}-W{iso.week:02d}"
        weeks_map.setdefault(w_key, []).append(pd)

    weeks_out: list[dict[str, Any]] = []
    for w_key, p_list in weeks_map.items():
        planned_min = sum(p.target_minutes for p in p_list)
        planned_tss = sum(p.target_tss for p in p_list)
        actual_min = 0.0
        actual_tss = 0.0
        day_entries: list[dict[str, Any]] = []

        for pd in p_list:
            acts = workouts_by_date.get(pd.plan_date, [])
            d_act_min = round(sum(float(a["moving_time_sec"]) for a in acts) / 60.0, 1)
            d_act_tss = round(sum(float(a["load_tss"]) for a in acts), 1)
            actual_min += d_act_min
            actual_tss += d_act_tss

            is_rest_planned = pd.target_minutes <= 0 and pd.workout_type.lower().startswith("rest")
            if acts:
                status = "completed" if not is_rest_planned else "unplanned_workout_on_rest_day"
            elif is_rest_planned:
                status = "rest_as_planned" if pd.plan_date <= ref_today else "upcoming_rest"
            else:
                status = (
                    "missed"
                    if pd.plan_date < ref_today
                    else ("today_pending" if pd.plan_date == ref_today else "upcoming")
                )

            entry: dict[str, Any] = {
                "date": pd.plan_date.isoformat(),
                "day": pd.day_label,
                "planned_type": pd.workout_type,
                "planned_min": pd.target_minutes,
                "planned_tss": pd.target_tss,
                "status": status,
                "note": pd.structure_note,
            }
            if acts:
                entry["actual_workouts"] = [
                    {
                        "activity_id": a["activity_id"],
                        "title": format_activity_title(
                            a["title"],
                            sport=a["sport"],
                            sub_sport=a["sub_sport"],
                            is_indoor=bool(a["is_indoor"]),
                            local_date=a["local_date"],
                            redact=redact_titles,
                        ),
                        "sport": a["sport"],
                        "moving_min": round(float(a["moving_time_sec"]) / 60.0, 1),
                        "np_w": a["normalized_power_w"],
                        "load_tss": a["load_tss"],
                    }
                    for a in acts
                ]
            day_entries.append(entry)

        w_commutes = commutes_by_week.get(w_key, [])
        weeks_out.append(
            {
                "week": w_key,
                "planned_hours": round(planned_min / 60.0, 2),
                "actual_workout_hours": round(actual_min / 60.0, 2),
                "planned_tss": round(planned_tss, 1),
                "actual_workout_tss": round(actual_tss, 1),
                "tss_adherence_pct": round((actual_tss / planned_tss) * 100.0, 1) if planned_tss > 0 else None,
                "background_commutes": {
                    "rides": len(w_commutes),
                    "minutes": round(sum(float(c["moving_time_sec"]) for c in w_commutes) / 60.0, 1),
                    "est_tss": round(sum(float(c["load_tss"]) for c in w_commutes), 1),
                },
                "days": day_entries,
            }
        )

    return {
        "plan_sha256": plan_hash,
        "as_of_date": ref_today.isoformat(),
        "weeks_reconciliation": weeks_out,
        "markdown_content": md_text,
    }


def _count_changelog_entries_for_date(markdown_text: str, date_str: str) -> int:
    """Count bullet lines containing `date_str` inside the Changelog section."""
    in_changelog = False
    count = 0
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            in_changelog = stripped in ("## 5. Changelog", "## Changelog")
            continue
        if in_changelog and stripped.startswith("-") and date_str in stripped:
            count += 1
    return count


def update_training_plan_file(
    *,
    plan_path: Path,
    backups_dir: Path,
    repo: CyclingRepository,
    updated_markdown: str,
    reason_summary: str,
    user_confirmed: bool,
    expected_prev_sha256: str | None = None,
) -> dict[str, Any]:
    """Atomically update `training_plan.md` after creating a timestamped backup and changelog entry."""
    if not user_confirmed:
        raise ValueError("Refusing to modify training_plan.md without explicit `user_confirmed=True`.")
    if not reason_summary.strip():
        raise ValueError("`reason_summary` must not be empty.")
    if len(updated_markdown.strip()) < 100:
        raise ValueError("`updated_markdown` appears truncated or empty (< 100 chars).")

    prev_text = plan_path.read_text(encoding="utf-8") if plan_path.exists() else ""
    prev_hash = _sha256_text(prev_text)

    if expected_prev_sha256 and expected_prev_sha256 != prev_hash:
        raise ValueError(
            f"Optimistic lock mismatch: expected SHA-256 {expected_prev_sha256}, "
            f"but current file has {prev_hash}. Re-read plan with get_training_plan_status first."
        )

    backups_dir.mkdir(parents=True, exist_ok=True)
    ts_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    backup_name = f"training_plan_{ts_str}.md"
    backup_file = backups_dir / backup_name
    if prev_text:
        backup_file.write_text(prev_text, encoding="utf-8")

    today_str = date.today().isoformat()
    changelog_line = f"- `{today_str}` – {reason_summary.strip()}"
    final_md = updated_markdown.rstrip() + "\n"
    prev_today_cnt = _count_changelog_entries_for_date(prev_text, today_str)
    new_today_cnt = _count_changelog_entries_for_date(final_md, today_str)
    # Only auto-append if the caller didn't already add a new entry for today
    if changelog_line not in final_md and new_today_cnt <= prev_today_cnt:
        changelog_headers = ("## 5. Changelog", "## Changelog")
        if any(hdr in final_md for hdr in changelog_headers):
            final_md = final_md.rstrip() + f"\n{changelog_line}\n"
        else:
            final_md = final_md.rstrip() + f"\n\n## 5. Changelog\n{changelog_line}\n"

    new_hash = _sha256_text(final_md)
    tmp_path = plan_path.with_suffix(".md.tmp")
    tmp_path.write_text(final_md, encoding="utf-8")
    tmp_path.replace(plan_path)

    repo.record_plan_change(
        backup_filename=backup_name,
        prev_sha256=prev_hash,
        new_sha256=new_hash,
        reason_summary=reason_summary.strip(),
    )

    return {
        "status": "updated",
        "backup_file": str(backup_file),
        "prev_sha256": prev_hash,
        "new_sha256": new_hash,
        "planned_days_parsed": len(parse_planned_days(final_md)),
        "reason_summary": reason_summary.strip(),
    }
