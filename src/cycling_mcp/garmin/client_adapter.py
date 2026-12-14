"""Resilient read-only adapter over Garmin's official `garmin-connect-personal-api-python`."""

from __future__ import annotations

import contextlib
import logging
import os
import time
from collections.abc import Callable, Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any, TypeVar

from garmin_personal_api import (
    BearerToken,
    GarminPersonalApiClient,
    GarminPersonalApiError,
    HttpError,
    PersonalApiAuthenticator,
    resolve_api_key,
)

from ..config import AppSettings

_LOGGER = logging.getLogger(__name__)
T = TypeVar("T")

RETRYABLE_HTTP_STATUSES = frozenset({429, 502, 503, 504})


def iter_date_chunks(start_date: date, end_date: date, *, max_days: int = 28) -> Iterator[tuple[date, date]]:
    """Yield inclusive `(chunk_start, chunk_end)` windows never exceeding `max_days`."""
    if max_days < 1:
        raise ValueError("max_days must be >= 1")
    cur = start_date
    while cur <= end_date:
        chunk_end = min(end_date, cur + timedelta(days=max_days - 1))
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


class GarminPersonalClientAdapter:
    """Handles token lifecycle, 401 forced refresh, 429 exponential backoff, and chunking."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        fit_download_delay_sec: float = 0.65,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.fit_download_delay_sec = fit_download_delay_sec
        self.max_retries = max_retries
        self._sleep = sleep_fn

        self._api_key = self._resolve_key(settings)
        settings.ensure_runtime_dirs()
        self._authenticator = PersonalApiAuthenticator(
            bearer_token_cache_file=settings.bearer_token_cache_path,
        )
        self._token: BearerToken = self._authenticator.obtain_token(self._api_key)
        self._harden_token_file_permissions(settings.bearer_token_cache_path)
        self._client = GarminPersonalApiClient(self._token.access_token)
        self._last_fit_download_ts: float = 0.0

    @staticmethod
    def _harden_token_file_permissions(path: Path) -> None:
        if os.name != "nt" and path.exists():
            with contextlib.suppress(OSError):
                os.chmod(path, 0o600)

    @staticmethod
    def _resolve_key(settings: AppSettings) -> str:
        if settings.garmin_personal_api_key is not None:
            raw = settings.garmin_personal_api_key.get_secret_value().strip()
            if raw and raw != "your_personal_api_key_here":
                return raw
        return resolve_api_key()

    @property
    def token_expires_in_hours(self) -> float:
        remaining_sec = max(0.0, float(self._token.expires_at) - time.time())
        return round(remaining_sec / 3600.0, 2)

    def close(self) -> None:
        self._client.close()
        self._authenticator.close()

    def __enter__(self) -> GarminPersonalClientAdapter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _call_with_resilience(self, fn: Callable[[GarminPersonalApiClient], T]) -> T:
        refreshed_on_401 = False
        attempt = 0
        while True:
            try:
                return fn(self._client)
            except HttpError as err:
                if err.status_code == 401 and not refreshed_on_401:
                    refreshed_on_401 = True
                    _LOGGER.warning("Garmin Personal API returned 401; forcing bearer token refresh once.")
                    self._token = self._authenticator.obtain_token(self._api_key, force_refresh=True)
                    self._harden_token_file_permissions(self.settings.bearer_token_cache_path)
                    self._client.update_bearer_token(self._token.access_token)
                    continue

                if err.status_code in RETRYABLE_HTTP_STATUSES and attempt < self.max_retries:
                    backoff_sec = 1.5 * (2**attempt)
                    attempt += 1
                    _LOGGER.warning(
                        "Garmin API throttled/transient HTTP %s; sleeping %.1fs before retry %d/%d.",
                        err.status_code,
                        backoff_sec,
                        attempt,
                        self.max_retries,
                    )
                    self._sleep(backoff_sec)
                    continue
                raise

    def fetch_daily_summaries(self, start_date: date, end_date: date) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for c_start, c_end in iter_date_chunks(start_date, end_date, max_days=180):
            resp = self._call_with_resilience(lambda c, s=c_start, e=c_end: c.get_daily_summaries(s, e))
            if isinstance(resp, dict) and isinstance(resp.get("data"), list):
                out.extend(item for item in resp["data"] if isinstance(item, dict))
            elif isinstance(resp, list):
                out.extend(item for item in resp if isinstance(item, dict))
        return out

    def fetch_hrv_summaries(self, start_date: date, end_date: date) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for c_start, c_end in iter_date_chunks(start_date, end_date, max_days=28):
            resp = self._call_with_resilience(lambda c, s=c_start, e=c_end: c.get_daily_hrv_summaries(s, e))
            if isinstance(resp, dict) and isinstance(resp.get("hrvSummaries"), list):
                out.extend(item for item in resp["hrvSummaries"] if isinstance(item, dict))
            elif isinstance(resp, list):
                out.extend(item for item in resp if isinstance(item, dict))
        return out

    def fetch_sleep_respiration_only(self, start_date: date, end_date: date) -> list[dict[str, Any]]:
        """Fetch DailySleepDTO summaries in <=28d chunks and immediately strip all sleep stages/scores."""
        sanitized: list[dict[str, Any]] = []
        for c_start, c_end in iter_date_chunks(start_date, end_date, max_days=28):
            resp = self._call_with_resilience(lambda c, s=c_start, e=c_end: c.get_daily_sleep_summaries(s, e))
            items = resp if isinstance(resp, list) else (resp.get("data", []) if isinstance(resp, dict) else [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                cdate = item.get("calendarDate")
                if not cdate:
                    continue
                # Extract ONLY nocturnal respiration fields; discard sleepScores, sleepTimeSeconds, stages!
                sanitized.append(
                    {
                        "calendarDate": str(cdate),
                        "resp_sleep_avg_brpm": item.get("averageRespirationValue"),
                        "resp_sleep_low_brpm": item.get("lowestRespirationValue"),
                        "resp_sleep_high_brpm": item.get("highestRespirationValue"),
                    }
                )
        return sanitized

    def fetch_weight_measurements(self, start_date: date, end_date: date) -> dict[str, float]:
        """Return `{YYYY-MM-DD: weight_kg}` normalized to kilograms."""
        weights: dict[str, float] = {}
        for c_start, c_end in iter_date_chunks(start_date, end_date, max_days=180):
            resp = self._call_with_resilience(lambda c, s=c_start, e=c_end: c.get_weight_measurements(s, e))
            if not isinstance(resp, dict):
                continue
            for summary in resp.get("dailyWeightSummaries") or []:
                if not isinstance(summary, dict):
                    continue
                sdate = summary.get("summaryDate")
                latest = summary.get("latestWeight")
                raw_w = latest.get("weight") if isinstance(latest, dict) else summary.get("maxWeight")
                if sdate and isinstance(raw_w, (int, float)) and raw_w > 0:
                    # Garmin weight endpoints sometimes report grams (>300) vs kilograms
                    w_kg = float(raw_w) / 1000.0 if float(raw_w) > 300.0 else float(raw_w)
                    if 25.0 < w_kg < 200.0:
                        weights[str(sdate)] = round(w_kg, 2)
        return weights

    def fetch_activities_in_range(
        self,
        start_date: date,
        end_date: date,
        *,
        page_size: int = 50,
    ) -> list[dict[str, Any]]:
        """Paginate through `search_activities` and strip GPS/location fields immediately at ingest."""
        activities: list[dict[str, Any]] = []
        offset = 0
        while True:
            batch = self._call_with_resilience(
                lambda c, st=offset: c.search_activities(
                    start=st,
                    limit=page_size,
                    start_date=start_date,
                    end_date=end_date,
                )
            )
            if not isinstance(batch, list) or not batch:
                break
            for raw_act in batch:
                if isinstance(raw_act, dict):
                    activities.append(strip_gps_from_api_activity(raw_act))
            if len(batch) < page_size:
                break
            offset += page_size
        return activities

    def download_activity_zip(self, activity_id: int) -> bytes | None:
        """Download original activity ZIP bytes with polite rate-limit pacing."""
        elapsed_since_last = time.monotonic() - self._last_fit_download_ts
        if self._last_fit_download_ts > 0 and elapsed_since_last < self.fit_download_delay_sec:
            self._sleep(self.fit_download_delay_sec - elapsed_since_last)

        try:
            data = self._call_with_resilience(lambda c: c.download_activity(activity_id))
            self._last_fit_download_ts = time.monotonic()
            return data
        except HttpError as err:
            if err.status_code == 404:
                return None
            raise
        except GarminPersonalApiError:
            return None


FORBIDDEN_API_ACTIVITY_KEYS = frozenset(
    {
        "startLatitude",
        "startLongitude",
        "endLatitude",
        "endLongitude",
        "hasPolyline",
        "polyline",
        "locationName",
    }
)


def strip_gps_from_api_activity(raw: dict[str, Any]) -> dict[str, Any]:
    """Ingest Coordinate Firewall for Garmin `SummarizedActivityDTO` JSON dictionaries."""
    cleaned = {k: v for k, v in raw.items() if k not in FORBIDDEN_API_ACTIVITY_KEYS}
    if isinstance(cleaned.get("splitSummaries"), list):
        cleaned["splitSummaries"] = [
            {sk: sv for sk, sv in split.items() if sk not in FORBIDDEN_API_ACTIVITY_KEYS}
            for split in cleaned["splitSummaries"]
            if isinstance(split, dict)
        ]
    return cleaned
