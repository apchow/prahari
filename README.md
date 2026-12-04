# PRAHARI: baseline

Team BOB THE BUILDERS, CodeRed'26 Startup Track (Sahasranshu Technologies, PS 01 Space Domain Awareness).

This folder is the **baseline**: the physics core everything else sits on. It can:

1. Download public orbit data from CelesTrak (GP and SupGP, **OMM JSON**, cached for 2 hours).
2. Propagate every object with SGP4.
3. Screen one protected satellite against the catalogue for 7 days and find every close approach under 5 km, with the time of closest approach (TCA) refined to milliseconds.
4. Estimate collision probability with an explicit uncertainty band and a confidence flag.
5. Compare our results with CelesTrak SOCRATES and report matches, misses and differences.
6. Record every run in a tamper-evident (hash-chained) audit log.

The LLM, voice call, LiDAR simulation, EKF fusion, anomaly detection and the dashboard come next (see `docs/BASELINE.md`).

## Setup (Windows)

```bat
cd C:\Users\Lenovo\Desktop\folderAp\PRAHARI
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

On macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

## 1. Offline demo (no internet needed)

```bat
python -m prahari demo
```

This builds a **SYNTHETIC** catalogue: one protected satellite, 300 random objects, and one object planted to pass 0.4 km from the satellite 30 hours after the start. The screener should find it. Every name starts with `SYNTHETIC-` and the report says so at the top.

## 2. Real data

```bat
:: download element sets (repeat --group for more groups)
python -m prahari fetch --group active --group stations --group cosmos-1408-debris

:: screen a protected satellite (NORAD id) against everything you downloaded
python -m prahari screen --primary 25544 --catalog data\cache\GROUP-active_FORMAT-json.json --catalog data\cache\GROUP-stations_FORMAT-json.json --catalog data\cache\GROUP-cosmos-1408-debris_FORMAT-json.json
```

- `25544` is the ISS, a good first test. For an Indian satellite, look up its NORAD id on CelesTrak's SATCAT search and make sure the group you downloaded contains it.
- `GROUP=active` has active satellites only. Debris lives in other groups (for example the `*-debris` groups). The more groups you load, the closer you get to what SOCRATES screens. CelesTrak lists the groups at https://celestrak.org/NORAD/elements/.
- Options: `--days 7`, `--step 60` (coarse grid seconds), `--threshold 5` (km), `--hbr 0.02` (combined hard-body radius km), `--start 2026-12-06T00:00:00`.
- A 7-day screen of about 4,400 overlapping objects takes roughly 20 seconds on a laptop.

## 3. Compare with SOCRATES

Open https://celestrak.org/SOCRATES/, search for your protected satellite, download the results as CSV, then:

```bat
python -m prahari screen --primary 25544 --catalog data\cache\GROUP-active_FORMAT-json.json --socrates socrates.csv
```

The report shows recall (share of SOCRATES events we also found), the TCA and miss-distance differences, every SOCRATES event we missed, and the extra events we found. SOCRATES also runs SGP4 on public data, so this checks **consistency, not truth**.

## Outputs

Each run writes `runs\<time>_<norad>\report.md` (for people) and `conjunctions.json` (for the dashboard and evaluation scripts), and appends an entry to `runs\audit.jsonl`. Check the log with:

```bat
python -m prahari verify-log
```

## Honesty rules built into the code

- **Simulated data is labelled.** Synthetic catalogues say so in every object name and at the top of every report.
- **Uncertainty is always shown.** Public element sets have no covariance. Until we calibrate one from GP/SupGP residuals, probabilities use an **assumed** model (`prahari/probability.py`, `SIGMA_MODEL`) and every Pc comes with a band (covariance x0.25 to x4) and a confidence flag.
- **Dilution is flagged.** When the uncertainty is much larger than the miss distance, a low Pc may only mean "we don't know". The report marks those events `low` confidence instead of calling them safe.
- **Misses are reported.** The SOCRATES comparison lists every event we did not find.
- **No LLM computes anything.** Every number comes from these physics tools.

## Layout

```
prahari/
  catalog.py      OMM JSON ingest, CelesTrak download + cache, 6-digit catalogue numbers
  propagate.py    vectorised SGP4, radial/in-track/cross-track frame
  screening.py    altitude filter, coarse grid, Newton TCA refinement
  probability.py  assumed covariance, 2-D Pc, Monte Carlo check, dilution flag
  socrates.py     SOCRATES CSV parser and comparison
  audit.py        hash-chained audit log
  report.py       Markdown + JSON reports
  synthetic.py    SYNTHETIC catalogues and planted conjunctions for tests and demos
  cli.py          python -m prahari demo | fetch | screen | verify-log
tests/            26 tests, including brute-force checks of TCA, miss distance and recall
docs/BASELINE.md  what is verified, known limits, next steps by role
```
