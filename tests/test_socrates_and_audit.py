import json
from datetime import timedelta

import pytest

from prahari.audit import AuditLog
from prahari.cli import main
from prahari.screening import screen
from prahari.socrates import compare, parse_socrates_csv
from prahari.timeutil import parse_utc


def _csv(rows):
    head = "NORAD_CAT_ID_1,OBJECT_NAME_1,DSE_1,NORAD_CAT_ID_2,OBJECT_NAME_2,DSE_2,TCA,TCA_RANGE,TCA_RELATIVE_SPEED,MAX_PROB,DILUTION"
    return "\n".join([head] + rows) + "\n"


def test_parse_by_header_name():
    ev = parse_socrates_csv(_csv(["1,A,0.1,2,B,0.2,2026-12-06 06:00:00.123,0.412,7.6,1.2E-04,0.01"]))
    assert len(ev) == 1 and ev[0].id1 == 1 and ev[0].id2 == 2
    assert ev[0].range_km == pytest.approx(0.412) and ev[0].max_prob == pytest.approx(1.2e-4)


def test_missing_columns_explained():
    with pytest.raises(ValueError, match="missing columns"):
        parse_socrates_csv("A,B,C\n1,2,3\n")


def test_compare_matches_and_reports_misses(demo, epoch):
    cat, truth = demo
    events, _ = screen(cat, truth["primary_id"], epoch, days=2, with_probability=False)
    enc = parse_utc(truth["encounter_utc"])
    rows = [
        # the planted event, listed with the protected object second and a slightly different TCA
        f"90002,SYNTHETIC-DEBRIS-PLANTED,1,90001,SYNTHETIC-PROTECTED-SAT,1,{(enc + timedelta(seconds=2)).strftime('%Y-%m-%d %H:%M:%S.%f')},0.45,7.6,1E-4,0.1",
        # an event PRAHARI cannot have found (object not in catalogue)
        f"90001,SYNTHETIC-PROTECTED-SAT,1,12345,UNKNOWN,1,{(enc + timedelta(hours=5)).strftime('%Y-%m-%d %H:%M:%S')},2.0,10.0,1E-6,0.1",
        # outside the window: ignored
        f"90001,SYNTHETIC-PROTECTED-SAT,1,90002,X,1,2027-01-30 00:00:00,1.0,7,1E-6,0.1",
    ]
    cmp_ = compare(events, parse_socrates_csv(_csv(rows)), 90001, epoch, epoch + timedelta(days=2))
    assert cmp_.socrates_events == 2 and cmp_.matched == 1 and cmp_.recall == pytest.approx(0.5)
    assert cmp_.rows[0]["dtca_s"] == pytest.approx(-2.0, abs=0.05)
    assert cmp_.missed[0]["other_id"] == 12345
    assert "recall 50%" in cmp_.summary()


def test_audit_chain_detects_tampering(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    for i in range(3):
        log.append("tester", "step", {"i": i})
    assert log.verify()[0]
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    e = json.loads(lines[1])
    e["payload"]["i"] = 99
    lines[1] = json.dumps(e, sort_keys=True)
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n")
    ok, msg = log.verify()
    assert not ok and "line 2" in msg


def test_cli_demo_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["demo", "--start", "2026-12-05T00:00:00", "--days", "2", "--objects", "50"]) == 0
    reports = list((tmp_path / "runs").glob("*/report.md"))
    assert reports and "SYNTHETIC DATA" in reports[0].read_text()
    data = json.loads(next((tmp_path / "runs").glob("*/conjunctions.json")).read_text())
    assert data["meta"]["synthetic_data"] is True and data["conjunctions"]
    assert main(["verify-log"]) == 0
