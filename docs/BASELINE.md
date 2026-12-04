# Baseline status (4 December 2026)

## What is verified

All checks run offline on SYNTHETIC data with known answers (`python -m pytest -q`, 26 tests).

| Check | Result |
|---|---|
| Our OMM parser vs the sgp4 library's own OMM parser | Positions identical to 1 mm at 0 h, 6 h, 48 h, 160 h |
| Planted conjunction (0.4 km, 30 h ahead) | Found; TCA within 1 s, miss within 10 m |
| Refined TCA vs 10 ms brute-force scan | TCA within 0.02 s, miss within 2 m, for every event |
| Grid step 30 / 60 / 120 s | Same answer |
| Recall vs 1 s brute-force scan (200 objects, 12 h, 100 km threshold) | No missed pass |
| Pc quadrature vs closed form (head-on, isotropic) | Equal to 1e-6 relative |
| Pc quadrature vs 2 million-sample Monte Carlo (3 cases) | Within 4 standard errors |
| SOCRATES comparison logic | Matches by pair and TCA, ignores out-of-window events, lists misses |
| Audit log | Editing any past entry is detected at the right line |
| Scale | 12,000-object synthetic catalogue: 4,421 overlapping objects screened over 7 days in about 21 s |

Not yet verified: anything on real CelesTrak data. CelesTrak was not reachable from the build environment, so the first real run (fetch, screen ISS, compare with SOCRATES) must be done on a team laptop. That run is the first item below.

## Known limits (say these before a judge does)

1. **Covariance is assumed.** `SIGMA_MODEL` grows along-track uncertainty from 0.6 km at epoch by 2 km/day. It is a placeholder, labelled in every report.
2. **Truth = SGP4.** Screening and the SOCRATES baseline both use SGP4 on public elements. Scoring against a different, higher-fidelity "truth" propagator comes with the simulation work.
3. **Catalogue coverage.** We only see the groups we download. SOCRATES events with objects outside those groups will show as misses until we load them.
4. **SOCRATES CSV.** The parser reads columns by name and fails with a clear message if names change. The download URL is not hard-coded: take the CSV from the SOCRATES page.
5. **Hard-body radius** defaults to 20 m combined when object sizes are unknown.
6. Positions are in the TEME frame (SGP4's native frame). That is fine for relative geometry; convert before mixing with other frames.

## Next steps (build plan)

| When | Owner | Task |
|---|---|---|
| 5 Dec | D (data/eval) | First real run on a laptop: fetch `active` + debris groups, screen ISS and one Indian satellite, download SOCRATES CSV, save both reports |
| 5-7 Dec | A (physics) | Calibrated covariance: compare successive GP / SupGP element sets for the same object, fit sigma vs age per orbit regime, replace `SIGMA_MODEL`, report 95% coverage |
| 5-7 Dec | C (visual) | Globe (CesiumJS) reading `conjunctions.json`; orbits of the protected satellite and each secondary around TCA |
| 8-10 Dec | A | Higher-fidelity truth propagator (Orekit or a numerical J2 + drag integrator), simulated LiDAR / radar / optical stations with labelled noise, EKF fusion with before/after error |
| 8-10 Dec | A + D | Anomaly detection: manoeuvre / decay / breakup from element-set jumps (CuSum, consistency check), tested on injected events |
| 8-10 Dec | B (agents) | FastAPI + MCP tool servers wrapping `screen`, `collision_probability`, `fetch`; three-tier policy gate writing to `audit.py` |
| 8-10 Dec | D | Alert triage: raw alerts vs escalated, true high-risk events dropped (target 0) |
| 11 Dec | B | Manoeuvre options with domino re-screen (reuse `screen` on the new orbit), LLM briefings that only quote tool outputs, optional voice call |
| 11 Dec | all | Rehearse Round 2; record a backup video of the demo |

## Rules reminder

Pre-existing projects are not allowed. This code was written on 4 December 2026 for this track and is new; keep the commit history so dates are visible. Confirm with the organisers if you are unsure whether building may start before 5 December.
