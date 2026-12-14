# Cycling Garmin MCP

Local MCP server for cycling analytics and adaptive training plans using the official Garmin Connect Personal API (no GPS data sent to LLMs).

Built with Python 3.12+ (`stdio` MCP server + CLI) and SQLite (`WAL` mode), it syncs activities and wellness metrics from Garmin's read-only Personal API, computes 1 Hz cycling physiology metrics locally from `.FIT` files, and reconciles completed workouts against a human-editable `training_plan.md`.

For full architectural details and physiological formulas, see **[`SPEC.md`](./SPEC.md)** and **[`ROADMAP.md`](./ROADMAP.md)**.

---

## Key Features

- **Official Read-Only Garmin Connect Personal API:** Uses Garmin's official `garmin-connect-personal-api-python` client with a revocable Personal API key (no password scraping, strictly read-only) with resumable multi-year backfill.
- **Local 1 Hz `.FIT` Physiology Engine:** Computes Coggan `NP`, `IF`, `VI`, `TSS`, elapsed-time `MMP` (`5s`–`60m`), `15 kJ/kg` climber durability, `Steady-Z2 EF`, validity-gated `Pw:Hr` aerobic decoupling, `60s`/`120s` Heart Rate Recovery (`HRR`), outdoor climb & steady-Z2 block detection, and LTHR-normalized Banister `hrTSS` for HR-only rides and cross-training.
- **Unified PMC & Effective-Dated Thresholds:** Tracks `CTL`, `ATL`, `TSB`, `7d`/`28d` Ramp Rate, and Foster `Monotony & Strain` using historical `FTP / LTHR / HRmax / weight` snapshots from `athlete_profile.yaml`.
- **Commute & Indoor Elevation Protection:** Separates bicycle commutes from structured workouts so noisy wrist optical HR never inflates training load, HR zones, or plan adherence, and excludes virtual indoor elevation (Zwift / MyWhoosh) from real outdoor climbing totals.
- **Wellness Trends Without Sleep-Stage Noise:** Tracks daily HRV (raw `CV%` and log-transformed `ln(rMSSD) CV%`), resting HR, nocturnal respiration rate, and daytime stress against 7d/14d/28d baselines—intentionally excluding noisy sleep-stage and sleep-duration estimates.
- **Adaptive `training_plan.md` Workflow:** Reconciles planned vs. actual workouts by ISO date and creates automatic timestamped backups (`data/plan_backups/`) on approved updates.

---

## Workspace Separation (Recommended)

For clean version control and isolation in AI IDEs, you can keep the code repository separate from your personal coaching workspace:

- **Code repository (`cycling-garmin-mcp/`):** Python MCP server, test suite, `.venv/`, and local gitignored runtime files (`.env`, `data/cycling.db`, `data/fit_cache/`, `data/auth/`, `data/plan_backups/`).
- **Private coaching workspace (e.g., `../coach_workspace/`):** Contains only your personal `athlete_profile.yaml`, `training_plan.md`, and coaching instructions (`GEMINI.md`, `CLAUDE.md`, or `AGENTS.md`)—no `.env`, no SQLite database, and no raw `.FIT` files.

---

## Quickstart

### 1. Install Dependencies (`uv`, Python 3.12+)
With [`uv`](https://docs.astral.sh/uv/) installed:

```bash
git clone https://github.com/maguraaron/cycling-garmin-mcp.git
cd cycling-garmin-mcp
uv sync
```

### 2. Configure Athlete Profile, Training Plan & Coach Instructions
Copy the example templates either to a separate private coaching folder (recommended) or into the repository root (both `athlete_profile.yaml` and `training_plan.md` are gitignored):

```bash
# Option A: Separate private coaching workspace (recommended for AI IDEs)
mkdir ../coach_workspace
cp athlete_profile.example.yaml ../coach_workspace/athlete_profile.yaml
cp training_plan.example.md ../coach_workspace/training_plan.md
# Copy coach instructions under the filename your AI client reads:
#   Antigravity / Gemini CLI -> GEMINI.md
#   Claude Code              -> CLAUDE.md
#   Codex CLI / Universal    -> AGENTS.md
cp coach_instructions.example.md ../coach_workspace/AGENTS.md

# Option B: Directly in the repository root
# cp athlete_profile.example.yaml athlete_profile.yaml
# cp training_plan.example.md training_plan.md
```

Edit `athlete_profile.yaml` with your own weight, FTP, LTHR, HRmax, resting HR, and zones, and customize the athlete context in your coach instructions file. *(Tip: you can keep your personal coach instructions and `training_plan.md` in your own native language—just preserve ISO `YYYY-MM-DD` dates and `## 5. Changelog`—and let your AI help interview you to fill in your static athlete context.)*

### 3. Set Up Your Garmin Connect Personal API Key (`.env`)
1. Sign in to Garmin Connect Web and generate a personal token at [Garmin Personal API Token](https://connect.garmin.com/app/settings/personalApiToken) *(recommended: 30-day expiry; the API is 100% read-only)*.
2. Copy `.env.example` to `.env` and paste your Garmin Personal API key *(Option A paths `../coach_workspace/...` are pre-configured; comment them out if using Option B)*:
   ```bash
   cp .env.example .env
   ```

### 4. Initialize SQLite and Sync Historical Data
```bash
# 1. Create local data/ directories, SQLite WAL schema, and validate your profile
uv run cycling-mcp init-db

# 2. Quick test sync for the past 14 days
uv run cycling-mcp sync --lookback-days 14

# 3. Full resumable historical backfill (e.g. from 2024-01-01 to today)
uv run cycling-mcp backfill --since 2024-01-01
```

If you later update `athlete_profile.yaml` thresholds or zones, recalculate the entire database offline with **zero API calls**:

```bash
uv run cycling-mcp recompute
```

### Updating
```bash
git pull
uv sync
```

---

## MCP Client Configuration

The server automatically reads `.env` from the repository root (including your `CYCLING_MCP_PROFILE_PATH` and `CYCLING_MCP_PLAN_PATH`), so you only need to point your MCP client to the repository directory. *(You can still override paths via client `env` if needed.)*

### Antigravity / Claude Desktop / Cursor (JSON)
Add the server to your MCP client configuration (e.g., `~/.gemini/config/mcp_config.json`, `claude_desktop_config.json`, or `.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "cycling-garmin": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/cycling-garmin-mcp",
        "run",
        "cycling-mcp",
        "serve"
      ]
    }
  }
}
```

### Claude Code (CLI)
```bash
claude mcp add cycling-garmin -- uv --directory /path/to/cycling-garmin-mcp run cycling-mcp serve
```

### OpenAI Codex CLI (`~/.codex/config.toml`)
```toml
[mcp_servers.cycling-garmin]
command = "uv"
args = ["--directory", "/path/to/cycling-garmin-mcp", "run", "cycling-mcp", "serve"]
```

---

## Available MCP Tools (9)

| Tool | Description |
| :--- | :--- |
| `sync_garmin_data` | Sync recent wellness & `.FIT` activities from Garmin Personal API into SQLite and update PMC |
| `get_wellness_trends` | Daily HRV (raw & `ln(rMSSD)` `CV%`), RHR, nocturnal respiration, and stress with 7d/14d/28d baselines |
| `list_recent_activities` | Compact list of recent workouts (commutes excluded by default, toggleable) |
| `get_activity_analysis` | Deep single-ride analysis: zones, climbs/blocks, W/kg peaks, `15 kJ/kg` durability, Z2 EF, `Pw:Hr` decoupling, `60s`/`120s` HRR, morning wellness context |
| `get_training_load_pmc` | `CTL / ATL / TSB`, 7d/28d Ramp Rate, Monotony & Strain (workouts vs. commutes breakdown) |
| `compare_periods_macro` | SQL-powered weekly, monthly, or multi-season comparison without dumping raw rows |
| `get_training_plan_status` | Read `training_plan.md` and reconcile planned vs. actual completed workouts |
| `update_training_plan` | Update `training_plan.md` with automatic timestamped backup in `data/plan_backups/` |
| `save_activity_note` | Save subjective context note, optional RPE (1–10), tags, or `workout`/`commute`/`other_sport` category override |

---

## Privacy, Data Flow & Security

Please understand exactly how data flows through this tool before connecting it to an LLM:

- **GPS Stripping vs. Local `.FIT` Cache:** Raw `.FIT` files downloaded from Garmin are stored locally on your disk in `data/fit_cache/` (gitignored) so offline `recompute` works with zero API calls; those raw `.FIT` files still contain original device GPS tracks on your own machine. All GPS coordinates (`position_lat`, `position_long`, bounding boxes, polylines, `locationName`) are stripped before writing to `data/cycling.db` (SQLite) and are **never** exposed by any MCP tool.
- **Activity Titles (`CYCLING_MCP_REDACT_TITLES`):** Garmin's default activity titles often include city or municipality names (e.g., *"Budapest Cycling"*). Set `CYCLING_MCP_REDACT_TITLES=true` in `.env` to replace activity titles with generic location-free labels (e.g., *"Road Biking (2026-12-15)"*) across ingest and all MCP outputs.
- **Cloud LLM Providers:** Although this MCP server runs strictly locally on your machine, any wellness and training metrics returned by MCP tools (HRV, RHR, nocturnal respiration, stress, weight, power, HR) are transmitted by your MCP client to whichever LLM provider you connect it to—unless you run a local LLM.
- **Local Auth Token Cache:** `data/auth/bearer_token.json` caches the 24-hour read-only Garmin JWT token on local disk (`0600` permissions on POSIX; excluded from Git) and refreshes automatically when `< 1h` remains or on `HTTP 401`.
- **Indirect Route Characteristics:** Downsampled relative elevation profiles (`rel_alt_m`), ride distances, and local timestamps could theoretically narrow down well-known climbs when combined with external knowledge.
- **Human Approval for Plan Edits:** The `user_confirmed=True` parameter on `update_training_plan` is a prompt-level safeguard—an LLM can still supply it on its own. Rely on your MCP client's built-in tool-execution approval prompt for hard human-in-the-loop confirmation; every write also saves a timestamped backup to `data/plan_backups/`.

---

## Development & Quality Checks

```bash
uv sync --all-extras
uv run pytest
uv run ruff check .
uv run pyright
```

---

## Disclaimers & License

- **Not Medical or Coaching Advice:** This project is an open-source recreational sports analytics tool provided *"as is"* without warranty of any kind. It is not a medical device and does not provide medical, diagnostic, or certified coaching advice. Use all training metrics and AI-generated recommendations at your own discretion.
- **Trademark Notice:** This is an independent, unofficial open-source project and is not affiliated with, endorsed by, or sponsored by Garmin Ltd. or its subsidiaries. Garmin and Garmin Connect are trademarks of Garmin Ltd.
- **License:** [MIT License](./LICENSE).
