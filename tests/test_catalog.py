from datetime import timedelta

import numpy as np
import pytest
from sgp4 import omm
from sgp4.api import Satrec

from prahari.catalog import CatalogError, build_catalog, merge, object_from_omm
from prahari.propagate import state_at
from prahari.synthetic import make_omm
from prahari.timeutil import to_jd


def test_matches_sgp4_reference_omm_parser(epoch):
    rec = make_omm(90501, "SYNTHETIC-REF", epoch, alt_km=600, inc_deg=97.8, raan_deg=200,
                   mean_anomaly_deg=33, ecc=0.0012, argp_deg=80, bstar=3.1e-5)
    ours = object_from_omm(rec)
    ref = Satrec()
    omm.initialize(ref, {k: str(v) for k, v in rec.items()})
    for h in (0, 6, 48, 160):
        t = epoch + timedelta(hours=h)
        r, v = state_at(ours, t)
        e, r_ref, v_ref = ref.sgp4(*to_jd(t))
        assert e == 0
        assert np.allclose(r, r_ref, atol=1e-6)
        assert np.allclose(v, v_ref, atol=1e-9)


def test_apsides_and_period(epoch):
    o = object_from_omm(make_omm(90502, "SYNTHETIC-A", epoch, 550, 53, 0, 0, ecc=0.0))
    assert abs(o.perigee_km - 550) < 0.01 and abs(o.apogee_km - 550) < 0.01
    assert 94 < o.period_min < 97


def test_six_digit_catalogue_number(epoch):
    o = object_from_omm(make_omm(412345, "SYNTHETIC-6DIGIT", epoch, 500, 51.6, 10, 20))
    assert o.norad_id == 412345
    state_at(o, epoch + timedelta(hours=1))  # propagates fine


def test_rejects_bad_records_and_keeps_newest(epoch):
    good_old = make_omm(90503, "SYNTHETIC-B", epoch, 700, 98, 0, 0)
    good_new = make_omm(90503, "SYNTHETIC-B", epoch + timedelta(hours=3), 700, 98, 0, 0)
    bad = dict(good_old)
    del bad["MEAN_MOTION"]
    weird = dict(good_old, NORAD_CAT_ID=90504, ECCENTRICITY=1.5)
    cat = build_catalog([good_old, bad, good_new, weird], "SYNTHETIC test")
    assert len(cat) == 1
    assert cat.get(90503).epoch == epoch + timedelta(hours=3)
    assert len(cat.rejected) == 2
    with pytest.raises(CatalogError):
        cat.get(1)


def test_merge_prefers_newer_epoch(epoch):
    a = build_catalog([make_omm(1, "SYNTHETIC-X", epoch, 500, 50, 0, 0)], "SYNTHETIC a")
    b = build_catalog([make_omm(1, "SYNTHETIC-X", epoch + timedelta(days=1), 500, 50, 0, 0)], "SYNTHETIC b")
    m = merge(a, b)
    assert m.get(1).epoch == epoch + timedelta(days=1)
    assert m.is_synthetic
