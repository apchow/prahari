from datetime import timedelta

import numpy as np
import pytest

from prahari.catalog import build_catalog
from prahari.propagate import propagate_many
from prahari.screening import screen
from prahari.synthetic import make_omm
from prahari.timeutil import parse_utc, time_grid


def _brute_force_min(primary, secondary, center, half_window_s=120.0, step_s=0.01):
    start = center - timedelta(seconds=half_window_s)
    offs, jd, fr = time_grid(start, 2 * half_window_s, step_s)
    _, r, _ = propagate_many([primary, secondary], jd, fr)
    d = np.linalg.norm(r[1] - r[0], axis=-1)
    i = int(np.argmin(d))
    return start + timedelta(seconds=float(offs[i])), float(d[i])


def test_finds_planted_conjunction(demo, epoch):
    cat, truth = demo
    events, stats = screen(cat, truth["primary_id"], epoch, days=7)
    planted = [c for c in events if c.secondary.norad_id == truth["planted_id"]]
    assert planted, "planted conjunction was not found"
    enc = parse_utc(truth["encounter_utc"])
    best = min(planted, key=lambda c: abs((c.tca - enc).total_seconds()))
    assert abs((best.tca - enc).total_seconds()) < 1.0
    assert abs(best.miss_km - truth["planted_miss_km"]) < 0.01
    assert stats.propagation_failures == 0


def test_tca_and_miss_match_brute_force(demo, epoch):
    cat, truth = demo
    events, _ = screen(cat, truth["primary_id"], epoch, days=2)
    assert events
    for c in events:
        t_bf, d_bf = _brute_force_min(c.primary, c.secondary, c.tca)
        assert abs((t_bf - c.tca).total_seconds()) <= 0.02
        assert c.miss_km <= d_bf + 1e-6          # refined minimum is at least as good as the 10 ms grid
        assert d_bf - c.miss_km < 0.002          # and agrees with it to 2 m


@pytest.mark.parametrize("step", [30.0, 60.0, 120.0])
def test_grid_step_does_not_change_answer(demo, epoch, step):
    cat, truth = demo
    events, _ = screen(cat, truth["primary_id"], epoch, days=2, step_s=step)
    planted = sorted((c for c in events if c.secondary.norad_id == truth["planted_id"]), key=lambda c: c.tca)
    assert planted and abs(planted[0].miss_km - truth["planted_miss_km"]) < 0.01


def test_threshold_respected(demo, epoch):
    cat, truth = demo
    events, _ = screen(cat, truth["primary_id"], epoch, days=2, threshold_km=0.1)
    assert all(c.miss_km <= 0.1 for c in events)
    assert not [c for c in events if c.secondary.norad_id == truth["planted_id"]]


def test_no_missed_events_against_dense_brute_force(epoch):
    """Recall check: a 1 s brute-force scan must not find any pass the screener missed."""
    rng = np.random.default_rng(11)
    prim = make_omm(70001, "SYNTHETIC-P", epoch, 550, 53, 40, 0)
    recs = [prim] + [make_omm(71000 + k, f"SYNTHETIC-{k}", epoch, float(rng.uniform(530, 570)),
                              float(rng.uniform(40, 100)), float(rng.uniform(0, 360)),
                              float(rng.uniform(0, 360)), ecc=1e-4) for k in range(200)]
    cat = build_catalog(recs, "SYNTHETIC recall test")
    threshold = 100.0  # large threshold so random objects produce many passes to check
    hours = 12.0
    events, _ = screen(cat, 70001, epoch, days=hours / 24, threshold_km=threshold, with_probability=False)

    offs, jd, fr = time_grid(epoch, hours * 3600, 1.0)
    objs = [cat.get(70001)] + [o for o in cat.objects.values() if o.norad_id != 70001]
    _, r, _ = propagate_many(objs, jd, fr)
    d = np.linalg.norm(r[1:] - r[0][None], axis=-1)
    brute = []
    for k in range(d.shape[0]):
        dk = d[k]
        mins = np.nonzero((dk[1:-1] <= dk[:-2]) & (dk[1:-1] <= dk[2:]) & (dk[1:-1] < threshold - 0.5))[0] + 1
        for i in mins:
            brute.append((objs[k + 1].norad_id, float(offs[i])))
    assert len(brute) >= 3, "test catalogue should produce several passes"
    for nid, t in brute:
        assert any(c.secondary.norad_id == nid and abs((c.tca - epoch).total_seconds() - t) < 2.0
                   for c in events), f"screener missed NORAD {nid} at +{t:.0f} s"
