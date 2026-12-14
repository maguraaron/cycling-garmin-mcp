"""Configuration and athlete profile loader with effective-dated thresholds."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]


class AthleteInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    biological_sex: Literal["male", "female"] = "male"
    profile_type: str = "climber_road_gravel"
    default_weight_kg: float = Field(gt=25.0, lt=200.0)
    history_start_date: date = date(2024, 1, 1)


class ThresholdSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    effective_from: date
    weight_kg: float = Field(gt=25.0, lt=200.0)
    ftp_outdoor_w: float = Field(gt=50.0, lt=700.0)
    ftp_indoor_w: float | None = Field(default=None, gt=50.0, lt=700.0)
    lthr_bpm: int = Field(gt=100, lt=240)
    max_hr_bpm: int = Field(gt=120, lt=250)
    resting_hr_default_bpm: int = Field(gt=30, lt=110)

    def effective_ftp(self, *, is_indoor: bool) -> float:
        if is_indoor and self.ftp_indoor_w is not None:
            return self.ftp_indoor_w
        return self.ftp_outdoor_w


class ZoneDefinitions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    power_pct_ftp: dict[str, tuple[int, int]]
    hr_pct_lthr: dict[str, tuple[int, int]]


class CommuteHandlingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detect_from_garmin_commute_type: bool = True
    conservative_tss_per_hour: float = Field(default=28.0, ge=5.0, le=80.0)


class AthleteProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    athlete: AthleteInfo
    threshold_history: list[ThresholdSnapshot] = Field(min_length=1)
    zones: ZoneDefinitions
    commute_handling: CommuteHandlingConfig = Field(default_factory=CommuteHandlingConfig)
    cross_training_load_multipliers: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sort_thresholds(self) -> AthleteProfile:
        self.threshold_history.sort(key=lambda item: item.effective_from)
        return self

    def resolve_thresholds(self, on_date: date) -> ThresholdSnapshot:
        """Return the latest threshold snapshot effective on or before ``on_date``."""
        chosen = self.threshold_history[0]
        for snap in self.threshold_history:
            if snap.effective_from <= on_date:
                chosen = snap
            else:
                break
        return chosen

    def power_zone_bounds_watts(self, ftp_w: float) -> dict[str, tuple[float, float]]:
        """Compute absolute watt bounds for each configured power zone."""
        bounds: dict[str, tuple[float, float]] = {}
        items = list(self.zones.power_pct_ftp.items())
        for idx, (zone_name, (low_pct, high_pct)) in enumerate(items):
            low_w = 0.0 if idx == 0 else round(ftp_w * (low_pct / 100.0), 2)
            high_w = float("inf") if idx == len(items) - 1 else round(ftp_w * (high_pct / 100.0), 2)
            bounds[zone_name] = (low_w, high_w)
        return bounds

    def hr_zone_bounds_bpm(self, lthr_bpm: int) -> dict[str, tuple[float, float]]:
        """Compute absolute BPM bounds for each configured Friel HR zone."""
        bounds: dict[str, tuple[float, float]] = {}
        items = list(self.zones.hr_pct_lthr.items())
        for idx, (zone_name, (low_pct, high_pct)) in enumerate(items):
            low_hr = 0.0 if idx == 0 else round(lthr_bpm * (low_pct / 100.0), 1)
            high_hr = float("inf") if idx == len(items) - 1 else round(lthr_bpm * (high_pct / 100.0), 1)
            bounds[zone_name] = (low_hr, high_hr)
        return bounds


class AppSettings(BaseSettings):
    """Environment-backed runtime settings (always loads ``.env`` from server repo root)."""

    model_config = SettingsConfigDict(
        env_file=_REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    garmin_personal_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="GARMIN_PERSONAL_API_KEY",
    )
    project_root: Path = Field(default=_REPO_ROOT)
    data_dir: Path | None = Field(default=None, validation_alias="CYCLING_MCP_DATA_DIR")
    profile_path: Path | None = Field(default=None, validation_alias="CYCLING_MCP_PROFILE_PATH")
    plan_path: Path | None = Field(default=None, validation_alias="CYCLING_MCP_PLAN_PATH")
    redact_activity_titles: bool = Field(default=False, validation_alias="CYCLING_MCP_REDACT_TITLES")

    @property
    def resolved_data_dir(self) -> Path:
        p = self.data_dir or (self.project_root / "data")
        return p if p.is_absolute() else (self.project_root / p)

    @property
    def db_path(self) -> Path:
        return self.resolved_data_dir / "cycling.db"

    @property
    def fit_cache_dir(self) -> Path:
        return self.resolved_data_dir / "fit_cache"

    @property
    def bearer_token_cache_path(self) -> Path:
        return self.resolved_data_dir / "auth" / "bearer_token.json"

    @property
    def plan_backups_dir(self) -> Path:
        return self.resolved_data_dir / "plan_backups"

    @property
    def resolved_profile_path(self) -> Path:
        if self.profile_path is not None:
            return self.profile_path if self.profile_path.is_absolute() else (self.project_root / self.profile_path)
        local_profile = self.project_root / "athlete_profile.yaml"
        if local_profile.exists():
            return local_profile
        return self.project_root / "athlete_profile.example.yaml"

    @property
    def resolved_plan_path(self) -> Path:
        if self.plan_path is not None:
            return self.plan_path if self.plan_path.is_absolute() else (self.project_root / self.plan_path)
        local_plan = self.project_root / "training_plan.md"
        if local_plan.exists():
            return local_plan
        return self.project_root / "training_plan.example.md"

    def ensure_runtime_dirs(self) -> None:
        self.resolved_data_dir.mkdir(parents=True, exist_ok=True)
        self.fit_cache_dir.mkdir(parents=True, exist_ok=True)
        self.bearer_token_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.plan_backups_dir.mkdir(parents=True, exist_ok=True)


def format_activity_title(
    raw_title: str,
    *,
    sport: str,
    sub_sport: str | None,
    is_indoor: bool,
    local_date: str | date,
    redact: bool,
) -> str:
    """Return `raw_title` or a location-free generic label when title redaction is enabled."""
    if not redact:
        return raw_title
    base = (sub_sport or sport or "activity").replace("_", " ").title()
    if is_indoor and "Indoor" not in base and "Virtual" not in base:
        base = f"Indoor {base}"
    date_str = local_date.isoformat() if isinstance(local_date, date) else str(local_date)
    return f"{base} ({date_str})"


def load_athlete_profile(path: Path) -> AthleteProfile:
    """Load and strictly validate ``athlete_profile.yaml``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return AthleteProfile.model_validate(raw)
