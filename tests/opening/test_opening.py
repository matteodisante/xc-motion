import numpy as np

from src.opening.opening import distances, opening


def test_distances_from_the_takeoff():
    x, y = np.array([10., 10, 40, 13]), np.array([5., 25, 45, 9])
    assert distances(x, y) == (5, 50)


def test_opening_uses_the_thresholds():
    assert [opening(r) for r in (0, 0.19, 0.2, 0.8, 0.81, 1)] == ["closed", "closed", "between", "between", "open", "open"]
