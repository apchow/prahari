"""Write screening results as JSON (for machines) and Markdown (for people)."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from . import __version__
from .probability import DEFAULT_HBR_KM, SIGMA_MODEL
from .screening import Conjunction, ScreeningStats
from .socrates import Comparison
from .timeutil import iso


def _fmt_pc(p: float) -> str:
    if p <= 0:
        return "0"
    if p >= 1e-3:
        return f"{p:.4f} (1 in {1 / p:,.0f})"
    return f"{p:.2e} (1 in {1 / p:,.0f})"


def write_run(out_dir: str | Path, events: list[Conjunction], stats: ScreeningStats, *,
              primary_id: int, primary_name: str, start: datetime, days: float, step_s: float,
              threshold_km: float, sources: list[str], synthetic: bool,
              comparison: Comparison | None = None, hbr_km: float = DEFAULT_HBR_KM) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "prahari_version": __version__,
        "generated_utc": iso(datetime.now(start.tzinfo)),
        "data_sources": sources,
        "synthetic_data": synthetic,
        "primary_id": primary_id,
        "primary_name": primary_name,
        "window_start_utc": iso(start),
        "window_days": days,
        "grid_step_s": step_s,
        "threshold_km": threshold_km,
        "hard_body_radius_km": hbr_km,
        "covariance_model": "ASSUMED placeholder (sigma = a + b * element age in days, RIC frame)",
        "covariance_parameters_km": SIGMA_MODEL,
        "propagator": "SGP4 (sgp4 library), TEME frame",
        "stats": asdict(stats),
    }
    payload = {"meta": meta, "conjunctions": [c.to_dict() for c in events]}
    if comparison is not None:
        payload["socrates_comparison"] = {
            "summary": comparison.summary(), "socrates_events": comparison.socrates_events,
            "matched": comparison.matched, "recall": comparison.recall,
            "median_tca_diff_s": comparison.median_tca_diff_s,
            "median_range_diff_km": comparison.median_range_diff_km,
            "matched_rows": comparison.rows, "missed": comparison.missed, "extra": comparison.extra,
        }
    jpath = out / "conjunctions.json"
    jpath.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    L = []
    L.append(f"# PRAHARI screening report: {primary_name} (NORAD {primary_id})\n")
    if synthetic:
        L.append("> **SYNTHETIC DATA.** Every object in this run is generated for testing. "
                 "None of these results describe real objects.\n")
    L.append(f"- Window: {iso(start)} + {days:g} days, grid step {step_s:g} s, threshold {threshold_km:g} km")
    L.append(f"- Data: {', '.join(sources)}")
    L.append("- Propagator: SGP4 on public mean elements. Public elements have no covariance, so "
             "probabilities use an **assumed** uncertainty model (see JSON meta) and are shown with a band.")
    L.append(f"- Catalogue {stats.catalogue_size} objects; {stats.after_altitude_filter} after altitude filter; "
             f"{stats.coarse_candidates} coarse candidates; {stats.conjunctions} conjunctions; "
             f"{stats.propagation_failures} propagation failures; {stats.seconds:.1f} s\n")

    if not events:
        L.append("No close approaches under the threshold in this window.\n")
    else:
        ranked = sorted(events, key=lambda c: -(c.probability.pc if c.probability else 0.0))
        L.append("## Conjunctions, highest probability first\n")
        L.append("| # | Other object | TCA (UTC) | Miss km | R / I / C km | Rel. speed km/s | Pc (assumed cov.) | Pc band | Confidence |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for i, c in enumerate(ranked, 1):
            p = c.probability
            ric = " / ".join(f"{x:+.3f}" for x in c.miss_ric_km)
            band = f"{p.pc_low:.1e} to {p.pc_high:.1e}" if p else "-"
            L.append(f"| {i} | {c.secondary.name} ({c.secondary.norad_id}) | {iso(c.tca)} | {c.miss_km:.3f} | {ric} | "
                     f"{c.rel_speed_kms:.2f} | {_fmt_pc(p.pc) if p else '-'} | {band} | {p.confidence if p else '-'} |")
        L.append("")
        notes = {c.probability.note for c in ranked if c.probability}
        if notes:
            L.append("Notes: " + " ".join(sorted(notes)) + "\n")

    if comparison is not None:
        L.append("## Baseline: CelesTrak SOCRATES\n")
        L.append(comparison.summary() + "\n")
        L.append("SOCRATES also uses SGP4 on public data, so this checks consistency, not truth.\n")
        if comparison.rows:
            L.append("| Other object | SOCRATES TCA | PRAHARI TCA | dTCA s | SOCRATES km | PRAHARI km | d km |")
            L.append("|---|---|---|---|---|---|---|")
            for r in comparison.rows:
                L.append(f"| {r['other_name']} ({r['other_id']}) | {r['socrates_tca']} | {r['prahari_tca']} | "
                         f"{r['dtca_s']:+.2f} | {r['socrates_range_km']:.3f} | {r['prahari_range_km']:.3f} | {r['drange_km']:+.3f} |")
            L.append("")
        if comparison.missed:
            L.append("**Missed (in SOCRATES, not found by PRAHARI):** " + ", ".join(
                f"{m['other_name']} ({m['other_id']}) at {m['socrates_tca']}" for m in comparison.missed) + "\n")
            L.append("A miss usually means the object is not in the catalogue groups we loaded, "
                     "or element sets differ in epoch. Each one should be explained in the evaluation report.\n")

    mpath = out / "report.md"
    mpath.write_text("\n".join(L), encoding="utf-8")
    return jpath, mpath
