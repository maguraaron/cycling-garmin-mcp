-- Zero-GPS SQLite WAL Schema for Cycling Garmin MCP Server (v1.0)
-- Note: Zero latitude, longitude, or polyline columns exist anywhere in this database.

CREATE TABLE IF NOT EXISTS sync_state (
    domain              TEXT PRIMARY KEY,
    cursor_value        TEXT,
    last_run_utc        TEXT NOT NULL,
    status              TEXT NOT NULL,
    details_json        TEXT
);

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

CREATE INDEX IF NOT EXISTS idx_activities_date     ON activities(local_date);
CREATE INDEX IF NOT EXISTS idx_activities_cat_date ON activities(activity_category, sport, local_date);
CREATE INDEX IF NOT EXISTS idx_activities_yw       ON activities(iso_year, iso_week);
CREATE INDEX IF NOT EXISTS idx_activities_ym       ON activities(year_month);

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

CREATE TABLE IF NOT EXISTS activity_notes (
    activity_id         INTEGER PRIMARY KEY REFERENCES activities(activity_id) ON DELETE CASCADE,
    rpe                 REAL CHECK (rpe IS NULL OR (rpe >= 1.0 AND rpe <= 10.0)),
    tags_json           TEXT,
    note_text           TEXT,
    category_override   TEXT CHECK (category_override IS NULL OR category_override IN ('workout', 'commute', 'other_sport')),
    updated_at_utc      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS plan_changelog (
    change_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    changed_at_utc      TEXT NOT NULL,
    backup_filename     TEXT NOT NULL,
    prev_sha256         TEXT NOT NULL,
    new_sha256          TEXT NOT NULL,
    reason_summary      TEXT NOT NULL
);
