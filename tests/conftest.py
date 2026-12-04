from datetime import datetime, timezone

import pytest

from prahari.synthetic import demo_catalog

EPOCH = datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="session")
def epoch():
    return EPOCH


@pytest.fixture(scope="session")
def demo():
    """SYNTHETIC catalogue with a planted 0.4 km pass 30 h after epoch."""
    return demo_catalog(EPOCH, n_background=200)
