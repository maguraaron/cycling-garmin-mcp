"""Command-line entry point for Cycling Garmin MCP Server (`serve`, `sync`, `backfill`, `recompute`)."""

from __future__ import annotations

import argparse
import json
from datetime import date

from .config import AppSettings, load_athlete_profile
from .garmin.client_adapter import GarminPersonalClientAdapter
from .garmin.sync_service import recompute_all_from_local_cache, sync_from_garmin
from .server import run_stdio_server
from .storage.repository import CyclingRepository


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cycling-mcp",
        description="Local Garmin Connect Personal API MCP server & CLI tools",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Initialize SQLite WAL database and verify athlete profile")
    sub.add_parser("serve", help="Run the MCP server over stdio")

    p_sync = sub.add_parser("sync", help="Incremental sync of recent Garmin wellness and activities")
    p_sync.add_argument("--lookback-days", type=int, default=14, help="Days to look back (default: 14)")
    p_sync.add_argument("--max-fit", type=int, default=25, help="Max .FIT downloads in this run (default: 25)")

    p_bf = sub.add_parser("backfill", help="Historical backfill from Garmin Personal API (default since 2024-01-01)")
    p_bf.add_argument("--since", type=str, default="2024-01-01", help="Start date YYYY-MM-DD (default: 2024-01-01)")
    p_bf.add_argument("--until", type=str, default=None, help="Optional end date YYYY-MM-DD (default: today)")
    p_bf.add_argument("--batch-fit", type=int, default=50, help=".FIT downloads per batch (default: 50)")
    p_bf.add_argument(
        "--one-batch",
        action="store_true",
        help="Run a single batch and exit instead of looping until all historical .FIT files are downloaded",
    )

    sub.add_parser("recompute", help="Recompute all metrics and PMC from local .FIT cache (0 API calls)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = AppSettings()

    if args.command == "serve":
        run_stdio_server()
        return 0

    settings.ensure_runtime_dirs()
    profile = load_athlete_profile(settings.resolved_profile_path)
    repo = CyclingRepository(settings.db_path)
    repo.init_schema()

    if args.command == "init-db":
        tables = repo.list_all_columns()
        latest_snap = profile.threshold_history[-1]
        print(
            f"Initialized SQLite database at {settings.db_path} ({len(tables)} tables). "
            f"Loaded athlete profile: FTP={latest_snap.ftp_outdoor_w}W, "
            f"LTHR={latest_snap.lthr_bpm}bpm, weight={latest_snap.weight_kg}kg."
        )
        return 0

    if args.command == "sync":
        with GarminPersonalClientAdapter(settings) as client:
            res = sync_from_garmin(
                settings=settings,
                profile=profile,
                repo=repo,
                client=client,
                lookback_days=args.lookback_days,
                max_fit_downloads=args.max_fit,
            )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "backfill":
        since_d = max(profile.athlete.history_start_date, date.fromisoformat(args.since))
        until_d = date.fromisoformat(args.until) if args.until else date.today()
        batch_num = 1
        with GarminPersonalClientAdapter(settings) as client:
            while True:
                print(f"[Backfill batch #{batch_num}] Syncing {since_d} .. {until_d} (max_fit={args.batch_fit})...")
                res = sync_from_garmin(
                    settings=settings,
                    profile=profile,
                    repo=repo,
                    client=client,
                    start_date=since_d,
                    end_date=until_d,
                    max_fit_downloads=args.batch_fit,
                    include_wellness=(batch_num == 1),
                    include_activities=True,
                )
                print(json.dumps(res, indent=2, ensure_ascii=False))
                remaining = int(res.get("fit_downloads_remaining_in_queue") or 0)
                downloaded = int(res.get("fit_files_downloaded_and_parsed") or 0)
                if args.one_batch or remaining == 0 or downloaded == 0:
                    break
                batch_num += 1
        return 0

    if args.command == "recompute":
        res = recompute_all_from_local_cache(settings=settings, profile=profile, repo=repo)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
