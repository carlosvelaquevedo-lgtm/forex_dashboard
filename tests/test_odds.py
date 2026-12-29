import numpy as np
import pytest

from odds.engine import first_touch, fit, ranges, simulate


@pytest.fixture(scope="module")
def paths():
    r = np.random.default_rng(1).normal(0, 0.005, 2600)
    v = fit(np.exp(np.cumsum(r)))
    assert np.sqrt(v.longrun) == pytest.approx(0.005, rel=0.1)
    return simulate(v, 126)


def test_no_direction(paths):
    assert paths[0][:, -1].mean() == pytest.approx(0, abs=1e-12)


def test_odds_add_up_and_follow_distance(paths):
    even, far = first_touch(*paths, 0.01, -0.01), first_touch(*paths, 0.02, -0.01)
    assert sum(even.values()) == pytest.approx(1) and even["target"] == pytest.approx(0.5, abs=0.01)
    assert far["target"] == pytest.approx(1 / 3, abs=0.03)


def test_range_widens(paths):
    w = ranges(paths[0], 0.8)
    assert w[62] > w[20] > w[4]


def test_bad_inputs(paths):
    with pytest.raises(ValueError):
        first_touch(*paths, 0.01, 0.02)
    with pytest.raises(ValueError):
        fit(np.ones(50))
