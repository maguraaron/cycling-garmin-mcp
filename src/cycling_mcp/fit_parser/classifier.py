"""Deterministic sport, indoor/outdoor, and commute vs. workout classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ActivityCategory = Literal["workout", "commute", "other_sport"]
CategorySource = Literal["garmin_type", "auto_rule", "manual_override"]

INDOOR_SUBSPORT_KEYWORDS = (
    "indoor",
    "virtual",
    "spin",
    "trainer",
    "smart_trainer",
    "e_bike_indoor",
)
INDOOR_DEVICE_KEYWORDS = (
    "zwift",
    "mywhoosh",
    "rouvy",
    "trainerroad",
    "wahoo_systm",
    "tacx_app",
    "indievelo",
    "trainingpeaks_virtual",
)


@dataclass(frozen=True, slots=True)
class ActivityClassification:
    sport: str
    sub_sport: str | None
    is_cycling: bool
    is_indoor: bool
    activity_category: ActivityCategory
    category_source: CategorySource


def normalize_sport(raw_sport: str | None, raw_sub_sport: str | None = None) -> tuple[str, str | None]:
    """Map Garmin API or .FIT sport/sub_sport keys to canonical sport labels."""
    s = (raw_sport or "other").strip().lower()
    sub = (raw_sub_sport or "").strip().lower() or None

    non_bicycle_keywords = ("motor", "horse", "auto", "driving")
    if any(kw in s or (sub is not None and kw in sub) for kw in non_bicycle_keywords):
        return (s if s and s != "cycling" else "other"), sub

    cycling_keys = (
        "cycling",
        "biking",
        "road_biking",
        "gravel_cycling",
        "unpaved_cycling",
        "mountain_biking",
        "indoor_cycling",
        "virtual_ride",
        "cyclocross",
        "commuting",
        "bike_commuting",
        "e_bike_fitness",
        "recumbent_cycling",
        "track_cycling",
    )
    if s in cycling_keys or (sub and any(k in sub for k in ("cycl", "bike", "ride", "commut"))):
        if s != "cycling" and sub is None:
            sub = s
        return "cycling", sub

    if "run" in s or s in ("trail_running", "treadmill_running", "track_running"):
        return "running", sub or (s if s != "running" else None)
    if s in ("hiking", "walking", "mountaineering", "snow_shoe_ws"):
        return "hiking", sub or (s if s != "hiking" else None)
    if s in ("cross_country_skiing_ws", "skate_skiing_ws", "backcountry_skiing_snowboarding_ws"):
        return "xc_skiing", sub or s
    if "ski" in s or "snowboard" in s:
        return "alpine_skiing", sub or s
    if "strength" in s or "fitness_equipment" in s or "gym" in s:
        return "strength", sub or s

    return s or "other", sub


def classify_activity(
    *,
    raw_sport: str | None,
    raw_sub_sport: str | None = None,
    garmin_event_type: str | None = None,
    recording_device: str | None = None,
    detect_commute_from_garmin_type: bool = True,
    manual_override: ActivityCategory | None = None,
) -> ActivityClassification:
    """Classify an activity into workout, commute, or other_sport without fragile heuristics."""
    sport, sub_sport = normalize_sport(raw_sport, raw_sub_sport)
    is_cycling = sport == "cycling"

    sub_l = (sub_sport or "").lower()
    sport_l = (raw_sport or "").lower()
    dev_l = (recording_device or "").lower()
    evt_l = (garmin_event_type or "").lower()

    is_indoor = any(kw in sub_l or kw in sport_l for kw in INDOOR_SUBSPORT_KEYWORDS) or any(
        kw in dev_l for kw in INDOOR_DEVICE_KEYWORDS
    )

    if manual_override is not None:
        return ActivityClassification(
            sport=sport,
            sub_sport=sub_sport,
            is_cycling=is_cycling,
            is_indoor=is_indoor,
            activity_category=manual_override,
            category_source="manual_override",
        )

    if not is_cycling:
        return ActivityClassification(
            sport=sport,
            sub_sport=sub_sport,
            is_cycling=False,
            is_indoor=is_indoor,
            activity_category="other_sport",
            category_source="garmin_type",
        )

    is_garmin_commute = detect_commute_from_garmin_type and (
        "commut" in sub_l or "commut" in sport_l or evt_l in ("transportation", "commuting")
    )
    if is_garmin_commute:
        return ActivityClassification(
            sport=sport,
            sub_sport=sub_sport or "commuting",
            is_cycling=True,
            is_indoor=is_indoor,
            activity_category="commute",
            category_source="garmin_type",
        )

    return ActivityClassification(
        sport=sport,
        sub_sport=sub_sport,
        is_cycling=True,
        is_indoor=is_indoor,
        activity_category="workout",
        category_source="garmin_type",
    )
