"""Command line:

    python -m talash run              fetch + filter + score once
    python -m talash run --no-score   fetch + filter only (no LLM calls)
    python -m talash score            score whatever is waiting, no fetching
    python -m talash serve            dashboard on http://localhost:8000 (+ scheduled runs)
    python -m talash check-boards     check every Greenhouse/Lever/Ashby company token
    python -m talash top              print today's best matches in the terminal
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_settings
from .db import DB
from .sources import SOURCE_CLASSES


def _setup_logging(verbose: bool):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "JobSpy", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="talash", description="Talash: your job search agent")
    ap.add_argument("-c", "--config", default="config.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="fetch, filter and score once")
    r.add_argument("--no-score", action="store_true", help="skip the LLM step")
    r.add_argument("--only", nargs="*", choices=list(SOURCE_CLASSES), metavar="SOURCE",
                   help=f"only these sources ({', '.join(SOURCE_CLASSES)}), e.g. --only internshala lever")
    sub.add_parser("score", help="score jobs already fetched but not yet scored")
    s = sub.add_parser("serve", help="run the dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--no-schedule", action="store_true", help="don't run the agent on a timer")
    sub.add_parser("check-boards", help="check company tokens for Greenhouse/Lever/Ashby")
    t = sub.add_parser("top", help="print the best unseen matches")
    t.add_argument("-n", type=int, default=15)

    args = ap.parse_args(argv)
    _setup_logging(args.verbose)
    settings = load_settings(args.config)

    if args.cmd == "serve":
        from .web.app import serve
        serve(settings, args.host, args.port, schedule=not args.no_schedule)
        return 0

    db = DB(settings.db_path)
    if args.cmd == "run":
        from .pipeline import run_once
        summary = run_once(settings, db, score=not args.no_score, only_sources=args.only)
        print(json.dumps(summary, indent=2, default=str))
        return 0 if summary.get("ok") else 1

    if args.cmd == "score":
        from .pipeline import run_once
        summary = run_once(settings, db, fetcher=lambda: ([], {}, {}))
        keys = ("ok", "scored", "models_used", "model_switches", "scoring_stopped", "error")
        print(json.dumps({k: summary[k] for k in keys if k in summary}, indent=2))
        return 0 if summary.get("ok") else 1

    if args.cmd == "check-boards":
        from .sources import build_sources, make_client
        client = make_client()
        for src in build_sources(settings.cfg.get("sources") or {}, client, settings.env,
                                 only=["greenhouse", "lever", "ashby"]):
            for company in src.companies():
                ok, msg = src.check(company)
                print(f"{'✓' if ok else '✗'} {src.name:<10} {company:<22} {msg}")
        return 0

    if args.cmd == "top":
        min_score = int(settings.scoring.get("min_score", 60))
        rows, total = db.query(min_score=min_score, status="new", limit=args.n)
        if not rows:
            print("No matches yet. Run `python -m talash run` first.")
        for j in rows:
            kind = "INTERN" if j["kind"] == "internship" else "FULL  "
            print(f"{j['score']:>3}  {kind}  {j['title'][:48]:<48}  {j['company'][:22]:<22}  {j['url']}")
        print(f"\n{total} matches ≥ {min_score}. Open the dashboard with `python -m talash serve`.")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
