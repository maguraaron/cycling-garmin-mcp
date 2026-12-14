# Roadmap & Future Ideas (`ROADMAP.md`)

This document tracks planned `v2+` ideas beyond the current `v1.1` implementation of `cycling-garmin-mcp`. For the current architecture and formulas, see [`SPEC.md`](./SPEC.md).

---

## 1. Data Model & MCP Tool Enhancements (`v2`)

### 1.1. Structured In-Ride Nutrition & Hydration Tracking
- **Current state (v1):** Logged as free text and tags via `save_activity_note`.
- **Planned:**
  - Add structured numeric columns to `activity_notes` (`carbs_g_total`, `carbs_g_per_hr`, `fluid_ml_per_hr`, `sodium_mg`).
  - Optionally parse `.FIT` nutrition/hydration events when recorded by the head unit.
  - Support correlation summaries in `compare_periods_macro` (e.g., comparing `Pw:Hr` decoupling and `15 kJ/kg` durability across low vs. high carbohydrate intake).

### 1.2. Daily Context & Illness Log (`daily_notes`)
- **Current state (v1):** Notes attach only to existing activities (`activity_id`); non-training days (illness, injury, travel) are tracked manually in `training_plan.md`.
- **Planned:**
  - Add a `daily_notes` SQLite table (`calendar_date`, `status` [`illness` | `injury` | `travel` | `high_stress` | `other`], `note_text`) and a `save_daily_note` MCP tool.
  - Surface these annotations automatically in `get_wellness_trends` and `compare_periods_macro` so HRV drops and CTL dips remain distinguishable from overreaching months later.

### 1.3. Chat-Managed Athlete Thresholds (`athlete_thresholds`)
- **Current state (v1):** Threshold history lives in `athlete_profile.yaml` (`threshold_history`), and retroactive edits are applied via `uv run cycling-mcp recompute`.
- **Planned:**
  - Optional `athlete_thresholds` DB table (or bidirectional YAML sync) and a `save_threshold_snapshot` MCP tool so a new FTP/LTHR test can be recorded directly from chat and recomputed for the affected date range.

### 1.4. Targeted 1 Hz Window Query (`get_activity_window`)
- **Current state (v1):** All calculations run at 1 Hz, while MCP responses expose precomputed metrics, `blocks`, and a ~60-point downsampled profile.
- **Planned:**
  - A GPS-free tool returning a bounded 1 Hz slice (e.g., 1–5 minutes, max ~300 points) from the local `.FIT` cache for microscopic interval or climb inspection without bloating the LLM context window.

### 1.5. Tag-Based Activity Filtering (`list_recent_activities`)
- **Current state (v1):** `save_activity_note` stores tags (e.g., `race`, `ftp_test`, `post_illness`), but `list_recent_activities` cannot filter by tag yet.
- **Planned:**
  - Add an optional `tag` filter parameter to `list_recent_activities` to list all past races (`tag="race"`) or FTP tests chronologically alongside saved notes and W/kg peaks in a single call.

### 1.6. Automatic Race Detection & Metadata Refresh (`Event Type = Race`)
- **Current state (v1):** `classifier.py` only inspects `garmin_event_type` for commutes (`transportation` / `commuting`); races are tagged manually via `save_activity_note`.
- **Planned:**
  - Automatically detect races from Garmin Connect `Event Type = Race` (`garmin_event_type == "race"`) into an `is_race` flag on `activities`, with optional manual override.
  - Add a fast metadata-only refresh path (zero `.FIT` re-downloads or re-parsing) so past races retroactively tagged in Garmin Connect can be synced in seconds.
  - Support race filtering and season-over-season race comparisons (W/kg peaks, durability, taper/recovery context).

### 1.7. Optional GPS-Free / Opt-Out Local `.FIT` Disk Cache
- **Current state (v1):** Raw `.FIT` files are cached locally in `data/fit_cache/` so `recompute` works offline with zero API calls (while SQLite and MCP outputs contain zero GPS data).
- **Planned:**
  - Optional configuration mode to either skip writing raw `.FIT` files to disk or persist GPS-stripped binary/compressed stream caches for users who want zero GPS coordinates even in local cache directories.

---

## 2. Coaching Workflow Skills (Private Workspace)

Dedicated on-demand skills in the private coaching workspace for recurring routines:
- **`weekly-review`:** Sunday/Monday summary (`sync` → `plan_status` → `wellness` → `pmc`) and next-week plan proposal.
- **`post-ride-debrief`:** Consistent short post-ride review and optional RPE/nutrition logging (`save_activity_note`).
- **`illness-return`:** Gradual return-to-training protocol after illness or extended time off (checking HRV, RHR, and nocturnal respiration rate).

---

## 3. CLI & User Experience (`v2`)
- **Progress Indicator (`recompute` / `backfill`):** Continuous progress bar or periodic status output (e.g., `[100/500]...`) during long local `.FIT` recomputation and historical backfills.

---

## 4. Optional Local Web Dashboard (`v2+`)
- Lightweight local web UI deferred from v1 ([`SPEC.md`](./SPEC.md) Section 2):
  - Interactive `CTL / ATL / TSB` (PMC), `Z2 EF`, `HRV/RHR`, and zone-distribution charts.
  - Browser interface for maintaining `athlete_profile` thresholds, `daily_notes`, and `training_plan.md`.
