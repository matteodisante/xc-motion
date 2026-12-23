import numpy as np
import pandas as pd
import pytest

from src.motion import msd
from src.motion.survival import mean_duration, phase_table, survival, terrain_phases


def test_flight_msd_is_the_mean_over_all_the_pairs():
    x, y = np.random.default_rng(1).normal(size=(2, 200)).cumsum(axis=1)
    lags = np.array([1, 7, 50, 99, 100])
    pairs = [np.mean([(x[i + lag] - x[i]) ** 2 + (y[i + lag] - y[i]) ** 2 for i in range(200 - lag)]) for lag in lags]
    found = msd.flight_msd(x, y, lags)
    np.testing.assert_allclose(found[:4], pairs[:4])
    assert np.isnan(found[4])  # the flight lasts 199 s, less than twice the lag


def test_a_missing_second_lies_on_the_line_between_its_neighbours(tmp_path):
    t = np.delete(np.arange(41), [5, 6, 30])
    pd.DataFrame({"flight_id": 7, "t": t, "x": 3. * t, "y": 4. * t}).to_parquet(tmp_path / "part.parquet")
    [row] = msd.file_msd((tmp_path / "part.parquet", [7]))
    assert row[:4] == pytest.approx([7, 50 ** 2, 65 ** 2, 90 ** 2])  # 5 m/s for 10, 13 and 18 s
    assert np.isnan(row[4:]).all()


def two_straight_flights():
    """Two straight flights, on two days: at 10 m/s, too short for the last lag, and at 20 m/s."""
    lags = np.array([500, 1000, 2000])
    return lags, np.array([(10. * lags) ** 2, (20. * lags) ** 2]) * [[1, 1, np.nan], [1, 1, 1]]


def test_chained_msd_of_straight_flights_has_slope_2():
    lags, flights = two_straight_flights()
    found = msd.curves(msd.day_sums(flights, np.array([0, 1])), np.ones(2))
    step = {name: np.diff(np.log(m)) / np.diff(np.log(lags)) for name, m in found.items()}
    np.testing.assert_allclose(step["chained"], [2, 2])
    assert step["plain"][0] == pytest.approx(2) and step["plain"][1] > 2.6  # the slow flight leaves the mean


def test_a_day_taken_twice_counts_as_two_days():
    flights = two_straight_flights()[1]
    drawn = msd.curves(msd.day_sums(flights, np.array([0, 1])), np.array([1, 2]))
    twice = msd.curves(msd.day_sums(flights[[0, 1, 1]], np.array([0, 1, 2])), np.ones(3))
    for name in drawn:
        np.testing.assert_allclose(drawn[name], twice[name])


def test_law_finds_alpha_and_k():
    found = msd.law(msd.LAGS, 90 * msd.LAGS ** 1.8)
    assert np.isnan(found["alpha"][[0, -1]]).all()
    np.testing.assert_allclose(found["alpha"][1:-1], 1.8)
    assert (found["alpha_bar"], found["k_bar"]) == pytest.approx((1.8, 90))
    np.testing.assert_allclose(found["error"], 0, atol=1e-9)


def test_survival_uses_the_phases_cut_by_the_landing():
    """Phases of 10, 20, 30 (cut) and 40 s: 2 of the 4 last longer than 20 s, and the cut one says nothing after 30 s."""
    ended, seen = np.zeros(41), np.zeros(41)
    ended[[10, 20, 40]] = 1
    seen[[10, 20, 30, 40]] = 1
    s = survival(ended, seen)
    np.testing.assert_allclose(s[[0, 9, 10, 19, 20, 39, 40]], [1, 1, 3 / 4, 3 / 4, 1 / 2, 1 / 2, 0])
    assert mean_duration(s) == pytest.approx(10 + 10 * 3 / 4 + 20 / 2)
    assert mean_duration(survival(ended, ended)) == pytest.approx((10 + 20 + 40) / 3)  # none cut: the plain mean


def test_terrain_phases():
    """Two equal days: climbs of 60 s, and of the 2 searches a day followed by another phase one leads to a climb."""
    day = pd.DataFrame({"flight_id": 1, "phase": ["search", "climb", "search", "transition", "climb", "search"],
                        "t_start": [0, 20, 80, 100, 150, 210], "t_end": [19, 79, 99, 149, 209, 229]})
    table = phase_table(pd.concat([day.assign(day=0), day.assign(flight_id=2, day=1)]))
    found = terrain_phases(table, np.array([[1, 1], [2, 0]], dtype=np.float32))
    assert found["climb"]["mean"] == pytest.approx([60, 60, 60])
    assert (found["search"]["phases"], found["search"]["cut"]) == (4, 2)  # the first one of each flight is left out
    assert (found["searches"], found["success"]) == (4, pytest.approx([50, 50, 50]))


def test_phase_table():
    runs = pd.DataFrame({"flight_id": [1, 1, 1, 2, 2], "phase": ["search", "climb", "search", "search", "transition"],
                         "t_start": [18, 40, 100, 18, 30], "t_end": [39, 99, 120, 29, 60]})
    table = phase_table(runs.sample(frac=1, random_state=0))  # the order of the rows does not matter
    assert table["duration"].tolist() == [22, 60, 21, 12, 31]
    assert table["first"].tolist() == [True, False, False, True, False]
    assert table["cut"].tolist() == [False, False, True, False, True]
    assert table["next"].fillna("-").tolist() == ["climb", "search", "-", "transition", "-"]
