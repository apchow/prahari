"""Command line: python -m prahari <command> ...

  demo        offline run on a SYNTHETIC catalogue with a planted conjunction
  fetch       download CelesTrak GP / SupGP element sets (OMM JSON) into data/cache
  screen      screen one protected satellite against a catalogue for N days
  verify-log  check the hash chain of an audit log
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from .audit import AuditLog
from .catalog import Catalog, fetch_gp, fetch_supgp, load_omm_json, merge
from .screening import screen
from .socrates import compare, load_socrates
from .report import write_run
from .timeutil import UTC, add_seconds, iso, now_utc, parse_utc

DEFAULT_LOG = Path("runs") / "audit.jsonl"


def _run_dir(base: str, primary_id: int) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path(base) / f"{stamp}_{primary_id}"


def _do_screen(cat: Catalog, primary_id: int, start: datetime, args, log: AuditLog,
               socrates_path: str | None = None) -> int:
    primary = cat.get(primary_id)
    print(f"Screening {primary.name} (NORAD {primary_id}) against {len(cat)} objects, "
          f"{iso(start)} + {args.days:g} days ...")
    events, stats = screen(cat, primary_id, start, days=args.days, step_s=args.step,
                           threshold_km=args.threshold, hbr_km=args.hbr)
    comparison = None
    if socrates_path:
        soc = load_socrates(socrates_path)
        comparison = compare(events, soc, primary_id, start, add_seconds(start, args.days * 86400.0),
                             threshold_km=args.threshold)
    out = _run_dir(args.out, primary_id)
    jpath, mpath = write_run(out, events, stats, primary_id=primary_id, primary_name=primary.name,
                             start=start, days=args.days, step_s=args.step, threshold_km=args.threshold,
                             sources=cat.sources, synthetic=cat.is_synthetic, comparison=comparison,
                             hbr_km=args.hbr)
    log.append("prahari.screen", "screening_run", {
        "primary_id": primary_id, "window_start": iso(start), "days": args.days,
        "threshold_km": args.threshold, "sources": cat.sources, "synthetic": cat.is_synthetic,
        "conjunctions": stats.conjunctions, "report": str(mpath),
    })
    print(f"{stats.conjunctions} conjunction(s) under {args.threshold:g} km "
          f"({stats.after_altitude_filter} objects after altitude filter, {stats.seconds:.1f} s).")
    for c in sorted(events, key=lambda c: -(c.probability.pc if c.probability else 0))[:10]:
        p = c.probability
        print(f"  {iso(c.tca)}  {c.secondary.name[:28]:28s}  miss {c.miss_km:7.3f} km  "
              f"Pc {p.pc:.2e} [{p.pc_low:.1e}..{p.pc_high:.1e}] {p.confidence}")
    if comparison:
        print(comparison.summary())
    print(f"Report: {mpath}\nJSON:   {jpath}")
    return 0


def cmd_demo(args) -> int:
    from .synthetic import demo_catalog
    start = parse_utc(args.start) if args.start else now_utc().replace(microsecond=0)
    cat, truth = demo_catalog(start, n_background=args.objects)
    print("SYNTHETIC DEMO: all objects are generated, not real.")
    print(f"Planted: NORAD {truth['planted_id']} passes {truth['planted_miss_km']} km from "
          f"NORAD {truth['primary_id']} at {truth['encounter_utc']}")
    return _do_screen(cat, truth["primary_id"], start, args, AuditLog(args.log))


def cmd_fetch(args) -> int:
    cats = []
    for g in args.group or []:
        c = fetch_gp(group=g, cache_dir=args.cache, force=args.force)
        print(f"GP group {g}: {len(c)} objects ({len(c.rejected)} rejected)")
        cats.append(c)
    for n in args.catnr or []:
        c = fetch_gp(catnr=n, cache_dir=args.cache, force=args.force)
        print(f"GP CATNR {n}: {len(c)} objects")
        cats.append(c)
    for f in args.supgp or []:
        c = fetch_supgp(f, cache_dir=args.cache, force=args.force)
        print(f"SupGP {f}: {len(c)} objects")
        cats.append(c)
    if not cats:
        print("Nothing to fetch: pass --group, --catnr or --supgp", file=sys.stderr)
        return 2
    AuditLog(args.log).append("prahari.fetch", "catalogue_fetch", {
        "groups": args.group, "catnr": args.catnr, "supgp": args.supgp,
        "objects": sum(len(c) for c in cats)})
    print(f"Cached under {args.cache}")
    return 0


def cmd_screen(args) -> int:
    cats = [load_omm_json(p) for p in args.catalog]
    cat = merge(*cats) if len(cats) > 1 else cats[0]
    if cat.rejected:
        print(f"Note: {len(cat.rejected)} element sets rejected (first: {cat.rejected[0]})")
    start = parse_utc(args.start) if args.start else now_utc().replace(microsecond=0)
    return _do_screen(cat, args.primary, start, args, AuditLog(args.log), args.socrates)


def cmd_verify(args) -> int:
    ok, msg = AuditLog(args.log).verify()
    print(("OK: " if ok else "TAMPERED: ") + msg)
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="prahari", description="PRAHARI baseline tools")
    sub = p.add_subparsers(dest="cmd", required=True)

    def screening_opts(sp):
        sp.add_argument("--start", help="window start UTC, e.g. 2026-12-05T00:00:00 (default: now)")
        sp.add_argument("--days", type=float, default=7.0)
        sp.add_argument("--step", type=float, default=60.0, help="coarse grid step, seconds")
        sp.add_argument("--threshold", type=float, default=5.0, help="miss-distance threshold, km")
        sp.add_argument("--hbr", type=float, default=0.020, help="combined hard-body radius, km")
        sp.add_argument("--out", default="runs")
        sp.add_argument("--log", default=str(DEFAULT_LOG))

    d = sub.add_parser("demo", help="offline run on a SYNTHETIC catalogue")
    screening_opts(d)
    d.add_argument("--objects", type=int, default=300, help="number of synthetic background objects")
    d.set_defaults(func=cmd_demo)

    f = sub.add_parser("fetch", help="download CelesTrak element sets")
    f.add_argument("--group", action="append", help="GP group, e.g. active, stations, cosmos-1408-debris")
    f.add_argument("--catnr", action="append", type=int, help="single NORAD id")
    f.add_argument("--supgp", action="append", help="SupGP file name, e.g. starlink")
    f.add_argument("--cache", default="data/cache")
    f.add_argument("--force", action="store_true", help="ignore the 2-hour cache")
    f.add_argument("--log", default=str(DEFAULT_LOG))
    f.set_defaults(func=cmd_fetch)

    s = sub.add_parser("screen", help="screen a protected satellite")
    s.add_argument("--catalog", action="append", required=True, help="OMM JSON file (repeatable)")
    s.add_argument("--primary", type=int, required=True, help="NORAD id of the protected satellite")
    s.add_argument("--socrates", help="SOCRATES CSV to compare against")
    screening_opts(s)
    s.set_defaults(func=cmd_screen)

    v = sub.add_parser("verify-log", help="verify the audit log hash chain")
    v.add_argument("--log", default=str(DEFAULT_LOG))
    v.set_defaults(func=cmd_verify)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
