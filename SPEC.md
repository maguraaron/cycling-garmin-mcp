# Cycling Garmin MCP – Technical Specification (`SPEC.md`)

**Status:** v1.1 – Implemented (two-folder code repo + private coaching workspace separation)  
**Target Runtime:** Local Python 3.12+ (`stdio` MCP server + CLI), managed via **`uv`** (`.venv`)  
**Data Source:** Official **Garmin Connect Personal API** (`garmin-connect-personal-api-python`), resumable multi-year historical backfill (configurable via `history_start_date` / `--since`) + local `.FIT` processing  
**Local Storage:** SQLite (`WAL` mode), local `.FIT` cache (`data/fit_cache/`), `athlete_profile.yaml`, `training_plan.md`  
**Privacy Model:** **Zero-GPS SQLite & MCP/LLM Output** (all GPS coordinates, bounding boxes, and polylines are stripped before database storage and MCP responses; raw `.FIT` files remain strictly local on disk for offline recomputation; optional `CYCLING_MCP_REDACT_TITLES` redacts city names from activity titles)

---

## Table of Contents
1. [Garmin Connect Personal API Audit & Integration](#1-garmin-connect-personal-api-audit--integration)
2. [System Architecture, `uv` Environment & Project Structure](#2-system-architecture-uv-environment--project-structure)
3. [Local Data Model: SQLite Schema, `.FIT` Cache & `athlete_profile.yaml`](#3-local-data-model-sqlite-schema-fit-cache--athlete_profileyaml)
4. [Privacy Layer (Ingest Coordinate Firewall)](#4-privacy-layer-ingest-coordinate-firewall)
5. [MCP Tool Specifications (9 Tools)](#5-mcp-tool-specifications-9-tools)
6. [Cycling Physiology Formulas, Commute Isolation & Validation](#6-cycling-physiology-formulas-commute-isolation--validation)
7. [Adaptive Training Plan (`training_plan.md`) Workflow](#7-adaptive-training-plan-training_planmd-workflow)
8. [Verification & Test Architecture](#8-verification--test-architecture)

---

## 1. Garmin Connect Personal API Audit & Integration

Built directly on Garmin's official **Garmin Connect Personal API** (`OpenAPI 3.0.1`, base URL: `https://personal.connectapi.garmin.com`) and official Python client (**`garmin-connect-personal-api-python`**, module: `garmin_personal_api`, Apache-2.0):

### 1.1. Authentication & Read-Only Scope
- **Python Version:** Requires **Python >= 3.12** (tested through Python 3.14).
- **API Key & 24-Hour JWT Exchange:**
  - The user-generated key from Garmin Connect Web (`Account Settings -> Personal API Token`) lives in `.env` (`GARMIN_PERSONAL_API_KEY`, typed as `SecretStr`).
  - `PersonalApiAuthenticator` exchanges it for a 24-hour JWT Bearer token cached locally at `data/auth/bearer_token.json` (`chmod 600` on POSIX) and automatically renews it when `< 1 hour` remains.
  - **HTTP 401 Recovery:** Because the base client does not retry unexpected early token invalidation (`HTTP 401`), `GarminPersonalClientAdapter` catches `401` once, forces token refresh (`force_refresh=True`), and retries the request.
  - **HTTP 429 / 502–504 Backoff:** Transient throttling or upstream errors retry up to 3 times using exponential backoff (`1.5s * 2^attempt`).
- **100% Read-Only Toward Garmin:** The Personal API exposes only `GET` data endpoints; modifying or deleting data in the user's Garmin account is impossible at the protocol level.

### 1.2. Endpoints & Date-Window Limits

| Domain | `GarminPersonalApiClient` Method | HTTP Endpoint (`GET`) | Window Limit / Call | Extracted Fields & Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Daily Summary (RHR, Stress, Body Battery)** | `get_daily_summaries(start, end)` | `/usersummary-service/v2/dailysummaries` | **Max 365 days** (chunked at 180d) | `heartRate.restingValue` (RHR), `stress` (`avgLevel`, `maxLevel`, proportions), optional secondary `bodyBattery`. |
| **Daily HRV Summaries** | `get_daily_hrv_summaries(start, end)` | `/hrv-service/hrv/daily/{fromDate}/{toDate}` | **<= 28–31 days** | `lastNightAvg`, `lastNight5MinHigh`, `weeklyAvg`, `status`, personal `baseline` bands. |
| **Nocturnal Respiration** | `get_daily_sleep_summaries(start, end)` | `/sleep-service/sleep/dailySleepSummariesByDate` | **Max 31 days** | **Only respiration rate is extracted** (`averageRespirationValue`, `lowestRespirationValue`, `highestRespirationValue`). |
| **Body Weight (optional)** | `get_weight_measurements(start, end)` | `/weight-service/weight/range/{startDate}/{endDate}` | **Max 364 days** (chunked at 180d) | Updates effective activity weight when measured; otherwise `athlete_profile.yaml` snapshot weight applies. |
| **Activity List Search** | `search_activities(start, limit, start_date, end_date)` | `/activitylist-service/activities/search/activities` | Paginated (`limit=100`) | Retrieves multi-year activity metadata across any configured date range in a handful of lightweight JSON calls. |
| **Original `.FIT` Download** | `download_activity(activity_id)` | `/download-service/files/activity/{activityId}` | Single (`activityId`) | Returns an in-memory `.ZIP` byte stream; validated against zip-slip and size limits before saving `.fit` to `data/fit_cache/`. |

### 1.3. Key API Data Decisions
1. **Sleep Stages & Sleep Duration Excluded:**
   - Wrist-movement-based sleep staging and awake-time deductions are noisy for restless sleepers. Therefore only **nocturnal respiration rate** is extracted from `DailySleepDTO`; Sleep Score, sleep stages, and sleep duration are never stored in SQLite or sent to LLMs.
2. **Resumable Historical Backfill (Configurable Start Date):**
   - `uv run cycling-mcp backfill --since YYYY-MM-DD` (defaulting to `history_start_date` from `athlete_profile.yaml`, e.g. `2024-01-01`) fetches multi-year wellness in <=28-day chunks and downloads `.FIT` files with polite pacing (`~0.65s` delay per download) and exponential backoff on `HTTP 429`. If interrupted, re-running resumes cleanly from the already-cached `.FIT` files.
3. **Virtual Indoor Elevation (Zwift / MyWhoosh) Excluded From Real Climbing:**
   - For all indoor activities (`is_indoor = 1`), `elevation_gain_m` is strictly **`0.0`**, so weekly, monthly, and seasonal climbing totals reflect **real outdoor climbing only**. Virtual elevation is preserved separately in `virtual_elev_gain_m` for reference.

---

## 2. System Architecture, `uv` Environment & Project Structure

*Scope note:* An optional lightweight local web dashboard is intentionally deferred to `v2+` (see [`ROADMAP.md`](./ROADMAP.md)) to keep `v1` lean, auditable, and low-overhead.

### 2.1. Data Flow

```mermaid
flowchart LR
    GAPI["Garmin Personal API\n(Read-Only, Multi-Year)"] -->|"JSON + .ZIP(.FIT)"| SYNC["Sync & Backfill Adapter\n(28d chunking, 401/429 backoff)"]
    ENV[".env\n(API key & options)"] --> SYNC
    PROF["athlete_profile.yaml\n(FTP, LTHR, weight,\ncommute rules)"] --> PARSER["FIT & Physiology Engine\n(1 Hz stream, sensor detection,\nNP, Z2-EF, Pw:Hr, HRR, PMC)"]
    SYNC -->|"Raw .FIT (local only)"| CACHE[("data/fit_cache/\nYear-partitioned .FIT cache")]
    CACHE --> PARSER
    SYNC --> FIREWALL["Ingest Coordinate Firewall\n(Drops all lat/lon, polylines, locationName)"]
    PARSER --> FIREWALL
    FIREWALL --> DB[("data/cycling.db\nZero-GPS SQLite (WAL)")]
    DB --> MCP["MCP Server (stdio)\n9 token-efficient tools"]
    PLAN["training_plan.md\n(+ automatic backups)"] <--> MCP
    MCP -->|"Compact JSON (~300-600 tokens)"| LLM["MCP Client / LLM"]
```

### 2.2. Environment Management (`uv`)
The project uses **`uv`** with a deterministic `uv.lock` and isolated `.venv`:

```bash
uv sync --all-extras
uv run cycling-mcp backfill --since 2024-01-01
uv run pytest
```

**Dependencies (`pyproject.toml`):**
- Runtime: `garmin-connect-personal-api-python`, `mcp` (`MCPServer`), `fitdecode`, `numpy`, `pydantic>=2.7`, `pydantic-settings`, `PyYAML`
- Dev: `pytest`, `ruff`, `pyright`

### 2.3. Two-Folder Project Layout

```text
workspace_root/
├── cycling-garmin-mcp/               # 1. CODE REPOSITORY (Git)
│   ├── .env                          # GARMIN_PERSONAL_API_KEY & optional paths (gitignored & geminiignored)
│   ├── .env.example                  # Public environment template
│   ├── .gitignore                    # Excludes .venv/, .env*, data/, personal profile/plan files
│   ├── .geminiignore                 # Hides .env and data/ from AI IDE indexers
│   ├── LICENSE                       # MIT License
│   ├── pyproject.toml & uv.lock
│   ├── README.md, SPEC.md, ROADMAP.md
│   ├── athlete_profile.example.yaml  # Example athlete profile template
│   ├── training_plan.example.md      # Example training plan template
│   ├── coach_instructions.example.md # Example LLM-agnostic coach prompt (GEMINI.md/CLAUDE.md/AGENTS.md)
│   ├── data/                         # Local runtime directory (gitignored, auto-created)
│   │   ├── cycling.db                # Zero-GPS SQLite WAL database
│   │   ├── auth/bearer_token.json    # Cached 24h Garmin JWT (0600 on POSIX)
│   │   ├── fit_cache/                # Local raw .FIT archive by year (for offline recompute)
│   │   └── plan_backups/             # Timestamped training_plan.md backups
│   ├── src/cycling_mcp/
│   │   ├── config.py                 # .env, athlete profile, and title redaction helper
│   │   ├── cli.py                    # CLI: init-db, serve, sync, backfill, recompute
│   │   ├── server.py                 # MCPServer (stdio), 9 tools, stderr-only redacted logging
│   │   ├── garmin/                   # client_adapter.py, zip_extractor.py, sync_service.py
│   │   ├── fit_parser/               # stream.py (1 Hz), blocks.py, classifier.py
│   │   ├── metrics/                  # power_hr.py, load_pmc.py, wellness.py
│   │   ├── storage/                  # schema.sql, repository.py, macro_queries.py
│   │   └── plan/                     # plan_manager.py
│   └── tests/
│       ├── test_m1_foundation.py
│       ├── test_m2_physiology_and_privacy.py
│       └── test_m3_m4_sync_plan_and_mcp.py
│
└── coach_workspace/                  # 2. OPTIONAL PRIVATE COACHING WORKSPACE
    ├── AGENTS.md (or GEMINI.md / CLAUDE.md) # Coaching persona & strict MCP-only security rules
    ├── athlete_profile.yaml          # Personal thresholds & zones
    └── training_plan.md              # Living week-by-week training plan
```

---

## 3. Local Data Model: SQLite Schema, `.FIT` Cache & `athlete_profile.yaml`

### 3.1. SQLite Schema (`src/cycling_mcp/storage/schema.sql`)

No latitude, longitude, coordinate, or polyline columns exist anywhere in `data/cycling.db`.

```sql
-- 1. Sync state & backfill cursors
CREATE TABLE IF NOT EXISTS sync_state (
    domain              TEXT PRIMARY KEY,
    cursor_value        TEXT,
    last_run_utc        TEXT NOT NULL,
    status              TEXT NOT NULL,
    details_json        TEXT
);

-- 2. Daily wellness (no sleep stages, sleep score, or sleep duration)
CREATE TABLE IF NOT EXISTS daily_wellness (
    calendar_date               TEXT PRIMARY KEY,
    rhr_bpm                     INTEGER,
    hrv_last_night_avg          INTEGER,
    hrv_last_night_5min_high    INTEGER,
    hrv_weekly_avg              INTEGER,
    hrv_status                  TEXT,
    hrv_base_low_upper          INTEGER,
    hrv_base_balanced_low       INTEGER,
    hrv_base_balanced_upper     INTEGER,
    resp_sleep_avg_brpm         REAL,
    resp_sleep_low_brpm         REAL,
    resp_sleep_high_brpm        REAL,
    stress_avg                  INTEGER,
    stress_max                  INTEGER,
    stress_qualifier            TEXT,
    stress_rest_pct             REAL,
    stress_high_pct             REAL,
    body_battery_wake           INTEGER,
    body_battery_max            INTEGER,
    body_battery_min            INTEGER,
    weight_kg                   REAL,
    updated_at_utc              TEXT NOT NULL
);

-- 3. Activities (workout vs. commute vs. other_sport, zero GPS columns)
CREATE TABLE IF NOT EXISTS activities (
    activity_id                 INTEGER PRIMARY KEY,
    start_time_utc              TEXT NOT NULL,
    start_time_local            TEXT NOT NULL,
    local_date                  TEXT NOT NULL,
    iso_year                    INTEGER NOT NULL,
    iso_week                    INTEGER NOT NULL,
    year_month                  TEXT NOT NULL,

    title                       TEXT NOT NULL,
    sport                       TEXT NOT NULL,
    sub_sport                   TEXT,
    activity_category           TEXT NOT NULL CHECK (activity_category IN ('workout', 'commute', 'other_sport')),
    category_source             TEXT NOT NULL CHECK (category_source IN ('garmin_type', 'auto_rule', 'manual_override')),
    is_cycling                  INTEGER NOT NULL CHECK (is_cycling IN (0, 1)),
    is_indoor                   INTEGER NOT NULL CHECK (is_indoor IN (0, 1)),

    recording_device            TEXT,
    has_power                   INTEGER NOT NULL CHECK (has_power IN (0, 1)),
    has_hr                      INTEGER NOT NULL CHECK (has_hr IN (0, 1)),
    hr_sensor_source            TEXT,
    hr_quality_reliable         INTEGER NOT NULL DEFAULT 1 CHECK (hr_quality_reliable IN (0, 1)),
    has_fit_parsed              INTEGER NOT NULL CHECK (has_fit_parsed IN (0, 1)),

    elapsed_time_sec            REAL NOT NULL,
    moving_time_sec             REAL NOT NULL,
    stop_ratio_pct              REAL NOT NULL,
    stop_count                  INTEGER,
    distance_m                  REAL,
    elevation_gain_m            REAL NOT NULL,
    elevation_loss_m            REAL,
    virtual_elev_gain_m         REAL,
    vam_m_per_h                 REAL,
    avg_speed_kmh               REAL,
    work_kj                     REAL,
    kj_per_kg                   REAL,
    avg_temp_c                  REAL,
    max_temp_c                  REAL,

    avg_hr_bpm                  REAL,
    max_hr_bpm                  INTEGER,
    avg_cadence_rpm             REAL,
    max_cadence_rpm             INTEGER,
    low_cadence_grind_pct       REAL,

    avg_power_w                 REAL,
    max_power_w                 INTEGER,
    normalized_power_w          REAL,
    w_per_kg_np                 REAL,
    intensity_factor            REAL,
    variability_index           REAL,
    avg_torque_nm               REAL,

    mmp_5s_w                    REAL,
    mmp_60s_w                   REAL,
    mmp_300s_w                  REAL,
    mmp_1200s_w                 REAL,
    mmp_3600s_w                 REAL,
    mmp_300s_after_15kj_kg_w    REAL,

    ef_overall                  REAL,
    ef_steady_z2                REAL,
    z2_steady_duration_sec      REAL,
    aerobic_decoupling_pct      REAL,
    decoupling_valid            INTEGER NOT NULL DEFAULT 0 CHECK (decoupling_valid IN (0, 1)),
    decoupling_note             TEXT,
    hrr_60s_bpm                 INTEGER,
    hrr_120s_bpm                INTEGER,
    hrr_start_bpm               INTEGER,
    hrr_method                  TEXT,

    hr_zones_sec_json           TEXT,
    power_zones_sec_json        TEXT,
    grade_dist_sec_json         TEXT,

    load_tss                    REAL NOT NULL,
    load_method                 TEXT NOT NULL,
    raw_banister_trimp          REAL,
    garmin_ref_np_w             REAL,
    garmin_ref_tss              REAL,
    applied_weight_kg           REAL NOT NULL,
    applied_ftp_w               REAL,
    applied_lthr_bpm            INTEGER,
    applied_hrmax_bpm           INTEGER,
    applied_rhr_bpm             INTEGER,

    downsampled_profile_json    TEXT,
    created_at_utc              TEXT NOT NULL
);

-- 4. Laps, steady-Z2 segments, and outdoor climbs (GPS-free)
CREATE TABLE IF NOT EXISTS activity_blocks (
    activity_id         INTEGER NOT NULL REFERENCES activities(activity_id) ON DELETE CASCADE,
    block_index         INTEGER NOT NULL,
    block_source        TEXT NOT NULL,
    block_label         TEXT NOT NULL,
    start_offset_sec    REAL NOT NULL,
    duration_sec        REAL NOT NULL,
    distance_m          REAL,
    elev_gain_m         REAL,
    avg_grade_pct       REAL,
    vam_m_per_h         REAL,
    avg_power_w         REAL,
    np_w                REAL,
    w_per_kg            REAL,
    avg_hr_bpm          REAL,
    max_hr_bpm          INTEGER,
    avg_cadence_rpm     REAL,
    ef                  REAL,
    decoupling_pct      REAL,
    end_hrr_60s_bpm     INTEGER,
    avg_temp_c          REAL,
    PRIMARY KEY (activity_id, block_source, block_index)
);

-- 5. Daily rolling Performance Management Chart (PMC)
CREATE TABLE IF NOT EXISTS daily_training_load (
    calendar_date       TEXT PRIMARY KEY,
    daily_tss_total     REAL NOT NULL,
    daily_tss_workout   REAL NOT NULL,
    daily_tss_commute   REAL NOT NULL,
    daily_tss_other     REAL NOT NULL,
    workout_count       INTEGER NOT NULL,
    commute_count       INTEGER NOT NULL,
    ctl                 REAL NOT NULL,
    atl                 REAL NOT NULL,
    tsb_pre_activity    REAL NOT NULL,
    tsb_end_of_day      REAL NOT NULL,
    ctl_cycling_workout REAL NOT NULL,
    ramp_rate_7d        REAL,
    ramp_rate_28d       REAL,
    monotony_7d         REAL,
    strain_7d           REAL
);

-- 6. Subjective notes, RPE, tags & manual category overrides
CREATE TABLE IF NOT EXISTS activity_notes (
    activity_id         INTEGER PRIMARY KEY REFERENCES activities(activity_id) ON DELETE CASCADE,
    rpe                 REAL CHECK (rpe IS NULL OR (rpe >= 1.0 AND rpe <= 10.0)),
    tags_json           TEXT,
    note_text           TEXT,
    category_override   TEXT CHECK (category_override IS NULL OR category_override IN ('workout', 'commute', 'other_sport')),
    updated_at_utc      TEXT NOT NULL
);

-- 7. Training plan changelog & backup audit trail
CREATE TABLE IF NOT EXISTS plan_changelog (
    change_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    changed_at_utc      TEXT NOT NULL,
    backup_filename     TEXT NOT NULL,
    prev_sha256         TEXT NOT NULL,
    new_sha256          TEXT NOT NULL,
    reason_summary      TEXT NOT NULL
);
```

### 3.2. `athlete_profile.example.yaml` (Effective-Dated Thresholds)
See [`athlete_profile.example.yaml`](./athlete_profile.example.yaml). Each activity resolves the latest `threshold_history` snapshot with `effective_from <= activity_date` (and uses Garmin measured weight on or before `activity_date` when available).

---

## 4. Privacy Layer (Ingest Coordinate Firewall)

1. **Local `.FIT` Cache vs. SQLite & MCP Output:**
   - Raw `.FIT` files downloaded from Garmin are cached strictly locally in `data/fit_cache/` (gitignored & geminiignored) so `recompute` works offline with zero API calls.
   - During `.FIT` parsing (`fitdecode`), `_get_allowed_record_fields` immediately discards every field outside `{timestamp, distance, enhanced_altitude, altitude, heart_rate, power, cadence, temperature, enhanced_speed, speed}`. Latitude, longitude, bounding-box semicircles, and course point names never enter Python stream arrays, `data/cycling.db`, or MCP responses.
   - During Garmin API JSON ingest, `strip_gps_from_api_activity` recursively strips all coordinate, polyline, and `locationName` keys.
2. **Optional Title Redaction (`CYCLING_MCP_REDACT_TITLES=true`):**
   - Garmin default titles can include city/region names (e.g., *"Budapest Cycling"*). Enabling `CYCLING_MCP_REDACT_TITLES=true` replaces titles with location-free generic labels (e.g., *"Road Biking (2026-12-15)"*) at ingest and in all MCP tool responses.
3. **Logging & Secret Redaction:**
   - All server logs go strictly to `stderr` (keeping `stdout` clean for MCP JSON-RPC), with regex redaction of `Bearer` and `ApiKey` tokens.
4. **Cloud LLM Notice:**
   - While the server runs locally, physiological and wellness metrics returned by MCP tools are sent by the MCP client to the configured LLM provider (unless using a local LLM).

---

## 5. MCP Tool Specifications (9 Tools)

All 9 tools are exposed via `mcp.server.mcpserver.MCPServer` over `stdio`, with recursive `None` stripping (`_strip_nones`) to minimize token footprint.

### 5.1. `sync_garmin_data`
Synchronizes recent wellness and `.FIT` activities from the Garmin Personal API into local SQLite and updates PMC.
- **Input:** `lookback_days` (default `14`, `1–365`), `max_fit_downloads` (default `25`, `0–100`), `include_wellness`, `include_activities`.
- **Output:** Synced date range, wellness days upserted, activities discovered, `.FIT` files downloaded/parsed, remaining queue count, Garmin reference NP discrepancy count, bearer token remaining hours, and warnings.

### 5.2. `get_wellness_trends`
Returns daily HRV, RHR, nocturnal respiration rate, and daytime stress alongside 7d/14d/28d rolling baselines, raw `hrv_cv_pct`, log-transformed `hrv_ln_mean`, `hrv_ln_sd`, and `hrv_ln_cv_pct` (`ln(rMSSD)`, *Plews et al., 2013*), and readiness flags (note: the 12% `high_7d_hrv_variability_cv` flag is a heuristic on raw ms CV%).
- **Baseline isolation:** Readiness deltas and z-scores compare `latest` against the **prior-28d baseline** strictly excluding `ref_date` (falling back to the inclusive window only when zero prior days exist).
- **Input:** `as_of_date`, `daily_history_days` (default `14`, max `60`), `include_body_battery` (default `false`).

### 5.3. `list_recent_activities`
Compact activity list excluding commutes by default (`include_commutes=False`, `only_commutes=False`), filterable by `start_date`, `end_date`, `limit` (`1–50`), `sport`, and `environment` (`all` | `indoor` | `outdoor`).

### 5.4. `get_activity_analysis`
Deep single-activity diagnostic (`activity_id` or `"latest"`): athlete threshold snapshot, sensor provenance (`external_strap` vs. `wrist_optical`), power/HR summary, peak W & W/kg (`5s`, `1m`, `5m`, `20m`, `60m`, `5m_after_15kj_kg`), `ef_overall`, `ef_steady_z2`, validity-gated `aerobic_decoupling_pct`, `60s`/`120s` HRR, power/HR time-in-zones, terrain grade distribution, `blocks` (device laps, steady Z2 segments, outdoor climbs), ~60-point relative-altitude profile, same-day morning wellness context, and user note.

### 5.5. `get_training_load_pmc`
Returns current `CTL`, `ctl_cycling_workout`, `ATL`, `tsb_pre_activity`, `tsb_end_of_day`, `7d`/`28d` Ramp Rate, Foster `Monotony & Strain`, 28d `power_tss` share %, `form_zone` (derived from `tsb_pre_activity`), and daily or weekly series.

### 5.6. `compare_periods_macro`
SQL-powered multi-week, monthly, or multi-season (`named_periods` or `timeline_buckets`) aggregation without dumping raw rows.
- Trims only empty leading/trailing buckets while **preserving internal empty periods** (e.g., injury or off-season months).
- Excludes commutes from main workout metrics while reporting `commute_summary` (`rides`, `hours`, `distance_km`, `elev_gain_m`, `est_tss`) separately.

### 5.7. `get_training_plan_status`
Reads `training_plan.md` and reconciles planned workouts against actual completed workouts in SQLite by ISO date (keeping commutes in `background_commutes` so they never falsely mark planned workouts complete).

### 5.8. `update_training_plan`
Atomically updates `training_plan.md` with optimistic SHA-256 locking, automatic timestamped backups in `data/plan_backups/`, and automatic changelog entries (`## 5. Changelog`). Requires `user_confirmed=True` (prompt-level guard; rely on the MCP client's tool-approval dialog for hard human confirmation).

### 5.9. `save_activity_note`
Saves subjective context notes, optional `rpe` (`1–10`), `tags`, and optional `category_override` (`workout` | `commute` | `other_sport`). Preserves previously saved `rpe`/`tags`/`category_override` when omitted in subsequent updates and preserves 1 Hz `raw_banister_trimp` when recomputing HR-only `hrTSS` and PMC.

---

## 6. Cycling Physiology Formulas, Commute Isolation & Validation

### 6.1. Commute Isolation & Wrist Optical HR Protection
Wrist optical heart rate (OHR) during urban cycling frequently produces false high-HR spikes. Because Banister `TRIMP` weights HR exponentially ($e^{b \cdot \Delta \text{HR}}$), raw OHR commutes would severely distort `hrTSS`, `HRmax`, and HR zones.
- **Deterministic classification:** Native Garmin `commuting` sport/sub-sport or `eventType == 'transportation'` classifies as `commute` (with `manual_override` available via `save_activity_note`). Non-bicycle motorized/equestrian sports (e.g., `motorcycling`, `horseback_riding`) are explicitly excluded from `cycling`.
- **Commute load:** When no power meter is present, commutes use a conservative Z1/low-Z2 factor (`conservative_tss_per_hour`, default `28 TSS/h`, `load_method = 'commute_duration_est'`) and are excluded from HR zones, `HRmax`, `EF`, `Pw:Hr`, and plan adherence.

### 6.2. 1 Hz Stream Processing & Physiological Metrics
- **1 Hz Normalization & Moving Time:**
  - Gaps `<= 15s` without a device timer-stop event (covering Garmin Smart Recording 1–10s intervals) are interpolated; recording pauses (`> 15s` or across device timer-stop events) are excluded from `is_moving`.
  - When auto-pause is disabled on the head unit, `moving_time_sec` is bounded by `min(session_timer_sec, moving_from_stream)` so stopped time (e.g., coffee breaks) never inflates `TSS` or `hrTSS`.
  - Genuine `0 W` coasting records are retained (Coggan standard); `> 15s` moving power-meter dropouts remain `NaN` so they do not drag down average power or `NP` and are properly caught by the 90% sensor-coverage gate in decoupling.
  - Sensor-spike power readings `> 1800 W` are filtered across the full ride; winter cold-strap HR spikes (`> 95% HRmax` while power `< 65% FTP`) are filtered only in the first `180s`.
- **Normalized Power ($\text{NP}$), $\text{IF}$, $\text{VI}$ (*Allen & Coggan, 2010*):**
  $$\text{NP} = \left( \frac{1}{N} \sum_{t=30}^{N} P_{30}(t)^4 \right)^{1/4}, \qquad \text{IF} = \frac{\text{NP}}{\text{FTP}}, \qquad \text{VI} = \frac{\text{NP}}{P_{\text{avg}}}$$
  *(In `.FIT`-less summary-only fallback mode, `avgPower` is never mislabeled as `normalized_power_w` when `normPower` is absent.)*
- **Mean Maximal Power (MMP) & Climber Durability (`15 kJ/kg`):**
  - Exact elapsed-time sliding windows (`5s`, `1m`, `5m`, `20m`, `60m`, paused time = `0 W`).
  - *Durability (*Maunder et al., 2021*):* best `5m` power achieved strictly after cumulative mechanical work exceeds `15 kJ/kg`.
- **Steady-Z2 Efficiency Factor ($\text{EF}_{\text{steady\_z2}}$) & $\text{Pw:Hr}$ Decoupling (*Friel, 2009*):**
  - $\text{EF}_{\text{steady\_z2}}$: $\text{NP} / \text{HR}_{\text{avg}}$ across continuous `>= 10 min` Z2 segments (`56–75% FTP`, `VI <= 1.08`, `rpm >= 50`) after `10 min` warm-up, trimming the first `30s` of each segment for HR lag.
  - $\text{Pw:Hr (\%)}$: $(\text{EF}_1 - \text{EF}_2) / \text{EF}_1 \times 100$ on the core moving ride (trimming `10m` warm-up and `5m` cool-down when `>= 40m`). Marked `decoupling_valid = True` only when `moving_time >= 40m`, `VI <= 1.12`, and sensor coverage `>= 90%`.
- **Heart Rate Recovery ($\text{HRR}_{60\text{s}}, \text{HRR}_{120\text{s}}$; *Daanen et al., 2012*):**
  - Primary: true `post_stop` (`~is_moving` for `>= 60s` following sustained `>= Z3` HR, selecting the last qualifying stop to reflect end-of-workout recovery without matching moving downhill descents).
  - Fallback: `in_ride_post_interval` (easy spinning `<= 55% FTP` after `>= 45s` high effort, selecting the **median** drop across qualifying intervals to avoid upward max-selection bias).
- **Unified Training Load & PMC:**
  - Power workouts (*Allen & Coggan, 2010*): $\text{TSS} = \frac{T_{\text{sec}} \cdot \text{NP} \cdot \text{IF}}{\text{FTP} \cdot 3600} \cdot 100$.
  - HR-only workouts & cross-training: *Banister (1991)* exponential TRIMP (male $a=0.64, b=1.92$; female $a=0.86, b=1.67$, dropout scaling capped at `<= 2.0s/sample`), normalized so `1h @ LTHR = 100 hrTSS`. Missing `cycling` entries in `cross_training_load_multipliers` default to `1.0`.
  - Rolling PMC: `CTL` (42d EWMA), `ATL` (7d EWMA), `TSB_pre = CTL(t-1) - ATL(t-1)`, `7d`/`28d` Ramp Rate, `Monotony & Strain` (*Foster, 1998*), and `ctl_cycling_workout`.

### 6.3. Garmin Session Reference Cross-Check
When a `.FIT` session includes Garmin device `normalized_power` and `training_stress_score`, they are stored as `garmin_ref_np_w` / `garmin_ref_tss` and compared against locally computed `NP` (flagging discrepancies `> 2%` in `sync_garmin_data` diagnostics).

---

## 7. Adaptive Training Plan (`training_plan.md`) Workflow

`training_plan.md` stays in human-editable, Git-friendly Markdown (Profile & Principles → Season Goals → Current Block → Rolling ISO-dated workout tables → Changelog):
- `get_training_plan_status` matches `workout` and `other_sport` activities to ISO dates while keeping commutes isolated in `background_commutes`.
- `update_training_plan` writes atomically via temp file + replace, enforces optional `expected_prev_sha256` optimistic locking, saves a timestamped backup in `data/plan_backups/`, and logs the change to both `plan_changelog` and the Markdown changelog section.

---

## 8. Verification & Test Architecture

Quality is verified via `pytest`, `ruff`, and `pyright` across three test modules:
- **`tests/test_m1_foundation.py`:** Python 3.12+ runtime, `athlete_profile.example.yaml` threshold/zone validation, SQLite WAL schema & zero-GPS column-name verification.
- **`tests/test_m2_physiology_and_privacy.py`:** `1h @ FTP = 100 TSS` / `1h @ LTHR = 100 hrTSS` calibration, auto-pause-off moving time & `>5s` power dropout `NaN` preservation, summary-only missing `normPower`, cycling multiplier fallback, decoupling validity gate, `post_stop` HRR & downhill coasting exclusion, commute wrist-HR isolation, `motorcycling` exclusion, raw SQLite byte-level GPS canary checks, macro empty-middle-month preservation & commute elevation, and wellness prior-28d baseline + `ln(rMSSD)` CV%.
- **`tests/test_m3_m4_sync_plan_and_mcp.py`:** ZIP-slip rejection, date chunking, end-to-end sync & plan reconciliation, real in-memory `mcp.Client(server)` protocol tests across all 9 tools, `save_activity_note` hrTSS/RPE preservation, `form_zone` (`tsb_pre_activity`), `CYCLING_MCP_REDACT_TITLES`, and `## 5. Changelog` header handling.
