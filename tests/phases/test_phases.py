"""Tests of the phases on invented tracks and small models, no data needed."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.phases import compare, label, thresholds, variables
from src.phases.hmm import check
from src.phases.hmm.model import best_path, expected_counts, new_model


def track(turns, climb, speed=10.0):
    """A track at 1 Hz from its turn (rad/s) and climb rate (m/s) at every second."""
    direction = np.cumsum(turns)
    return np.cumsum(speed * np.cos(direction)), np.cumsum(speed * np.sin(direction)), np.cumsum(climb)


def answers(turns, climb):
    straight, rising, one_way = variables.three_variables(*track(turns, climb))
    return straight.mean(), rising.mean(), one_way.mean()


def test_turn_rate_of_a_circle():
    x, y, _ = track(np.full(100, 2 * np.pi / 25), np.zeros(100))
    assert np.allclose(variables.turn_rate(x, y), 2 * np.pi / 25)
    assert np.allclose(variables.turn_rate(x, -y), -2 * np.pi / 25)


def test_variables_of_each_phase():
    n = 300
    rng = np.random.default_rng(0)
    circling = np.full(n, 2 * np.pi / 25)
    both_sides = np.where(np.arange(n) // 12 % 2 == 0, 0.35, -0.35)  # S-turns of 12 s
    assert answers(circling, np.full(n, 1.5)) == (0, 1, 1)
    assert answers(both_sides, np.full(n, -0.2)) == (0, 0, 0)
    straight, rising, one_way = answers(rng.normal(0, 0.05, n), np.full(n, -1.0))
    assert (straight, rising) == (1, 0) and one_way < 0.5


def test_window_is_centred():
    """A pilot who sinks until second 100 and climbs as fast after it is higher after 30 s from second 101 on."""
    z = np.abs(np.arange(201) - 100.0)
    _, rising, _ = variables.three_variables(10.0 * np.arange(201), np.zeros(201), z)
    assert variables.FIRST + np.argmax(rising) == 101


def test_flight_symbols_seconds_and_gaps():
    t = np.arange(200.0)
    x, y, z = track(np.full(200, 0.25), np.full(200, 1.0))
    seconds, symbols = variables.flight_symbols(t, x, y, z)
    assert seconds[0] == variables.FIRST == 18 and seconds[-1] == 199 - 18
    assert set(symbols) == {3}  # not straight, rising, one way
    keep = np.ones(200, bool)
    keep[[50, 90, 91]] = False  # missing seconds still get a symbol
    again, filled = variables.flight_symbols(t[keep], x[keep], y[keep], z[keep])
    assert np.array_equal(seconds, again) and np.array_equal(symbols, filled)
    assert len(variables.flight_symbols(t[:20], x[:20], y[:20], z[:20])[1]) == 0


def test_flights_too_short_write_no_file(tmp_path, monkeypatch):
    """A file of fixes with no flight long enough leaves no file of symbols, which would stop the next step."""
    (tmp_path / "symbols").mkdir()
    monkeypatch.setattr(variables, "OUT", tmp_path)
    for name, seconds in (("short.parquet", 30), ("long.parquet", 100)):
        t = np.arange(seconds)
        pd.DataFrame({"flight_id": 1, "t": t, "x": 10 * t, "y": 0, "z": t}).to_parquet(tmp_path / name)
        variables.symbols_of_part((tmp_path / name, {1}))
    assert [p.name for p in (tmp_path / "symbols").iterdir()] == ["long.parquet"]


@pytest.fixture
def small():
    """A random model and a short flight, small enough to list all the sequences of phases."""
    rng = np.random.default_rng(1)
    model = rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3), 3), rng.dirichlet(np.ones(8), 3)
    symbols = rng.integers(0, 8, 7).astype(np.uint8)
    start, move, emit = model
    probability = {}
    for path in product(range(3), repeat=7):
        p = start[path[0]] * emit[path[0], symbols[0]]
        for t in range(1, 7):
            p *= move[path[t - 1], path[t]] * emit[path[t], symbols[t]]
        probability[path] = p
    return model, symbols, probability


def test_best_path_against_all_sequences(small):
    model, symbols, probability = small
    assert tuple(best_path(symbols, *model)) == max(probability, key=probability.get)


def test_expected_counts_against_all_sequences(small):
    model, symbols, probability = small
    total = sum(probability.values())
    n_start, n_move, n_emit = np.zeros(3), np.zeros((3, 3)), np.zeros((3, 8))
    for path, p in probability.items():
        n_start[path[0]] += p / total
        for t in range(7):
            n_emit[path[t], symbols[t]] += p / total
            if t:
                n_move[path[t - 1], path[t]] += p / total
    got = expected_counts(symbols, *model)
    for a, b in zip(got, (n_start, n_move, n_emit, np.log(total))):
        assert np.allclose(a, b)


def test_first_model_is_made_of_probabilities():
    start, move, emit = check.first_model()
    assert np.allclose([start.sum(), *move.sum(axis=1), *emit.sum(axis=1)], 1)
    assert np.allclose(check.yes_shares(emit), check.ANSWERS)


def invented_flights(model, flights, seconds):
    """Flights drawn from a known model: their phases and symbols."""
    rng = np.random.default_rng(2)
    start, move, emit = model
    out = []
    for _ in range(flights):
        path = [rng.choice(3, p=start)]
        for _ in range(seconds - 1):
            path.append(rng.choice(3, p=move[path[-1]]))
        out.append((np.array(path), np.array([rng.choice(8, p=emit[i]) for i in path], np.uint8)))
    return out


def test_training_on_invented_flights(tmp_path):
    """The training finds a model it did not start from."""
    true = (np.array([0.2, 0.5, 0.3]), np.array([[0.98, 0.015, 0.005], [0.03, 0.95, 0.02], [0.002, 0.018, 0.98]]),
            np.array([[0.01, 0.04, 0.1, 0.8, 0.01, 0.01, 0.01, 0.02], [0.3, 0.2, 0.35, 0.05, 0.02, 0.02, 0.04, 0.02],
                      [0.03, 0.01, 0.01, 0.01, 0.7, 0.08, 0.12, 0.04]]))
    flights = invented_flights(true, 20, 2000)
    table = pd.concat([pd.DataFrame({"flight_id": i, "t": np.arange(18, 2018), "symbol": symbols})
                       for i, (_, symbols) in enumerate(flights)])
    table.to_parquet(tmp_path / "part-00000.parquet", index=False)

    class OneProcess:
        def map(self, function, jobs, chunksize):
            return [function(job) for job in jobs]

    (start, move, emit), history, n, seconds = check.train([tmp_path / "part-00000.parquet"], OneProcess())
    assert (n, seconds) == (20, 40000)
    assert np.all(np.diff(history) > -1e-12)  # the log-likelihood never goes down
    assert np.abs(move - true[1]).max() < 0.01 and np.abs(emit - true[2]).max() < 0.03


def test_new_model_rows_sum_to_one():
    rng = np.random.default_rng(3)
    start, move, emit = new_model(rng.random(3), rng.random((3, 3)), rng.random((3, 8)))
    assert np.allclose([start.sum(), *move.sum(axis=1), *emit.sum(axis=1)], 1)


def test_rule_for_the_eight_symbols():
    """Symbols 0 to 7 are 4 * straight + 2 * rising + one_way."""
    phases = [label.PHASES[i] for i in label.rule(np.arange(8, dtype=np.uint8))]
    assert phases == ["search", "search", "search", "climb", "transition", "transition", "transition", "climb"]


def test_phases_of_a_file(tmp_path):
    """Two flights of 1000 s: their phases cover every second, follow each other and are never equal to the next."""
    symbols = np.repeat([4, 1, 3, 0, 6], 200).astype(np.uint8)
    pd.concat([pd.DataFrame({"flight_id": i, "t": np.arange(18, 1018), "symbol": symbols}) for i in (1, 2)]
              ).to_parquet(tmp_path / "part.parquet", index=False)
    rows = label.phases_of_part(tmp_path / "part.parquet")
    for i in (1, 2):
        f = rows[rows["flight_id"] == i]
        assert f["phase"].tolist() == ["transition", "search", "climb", "search", "transition"]
        assert f["t_start"].tolist() == [18, 218, 418, 618, 818] and f["t_end"].tolist() == [217, 417, 617, 817, 1017]


def test_majority_removes_a_flicker_and_keeps_a_long_phase():
    path = np.repeat([2, 0, 2, 0, 2], [200, 20, 200, 150, 200])
    first, last, phase = label.runs(label.majority(path))
    assert list(phase) == [2, 0, 2]
    assert list(first) == [0, 420, 570] and list(last) == [419, 569, 769]


def test_circle_time_and_turn_threshold():
    """Straight flight with a small wobble, then circles of 25 s."""
    rng = np.random.default_rng(4)
    circle = 2 * np.pi / 25
    turn = np.concatenate([rng.normal(0, 0.04, 6000), rng.normal(circle, 0.05, 4000)])
    times = thresholds.circle_times(turn)
    assert abs(np.median(times) - 25) <= 1
    bins = np.minimum((np.abs(turn) / thresholds.BIN).astype(int), thresholds.BINS)
    found = thresholds.turn_threshold(np.bincount(bins, minlength=thresholds.BINS + 1))
    assert 0.12 < found < circle  # between the wobble and the circles
    assert thresholds.circle_time(np.bincount([20, 20, 25, 30, 30])) == 25


def test_threshold_counts_of_a_circling_flight():
    x, y, _ = track(np.full(300, 2 * np.pi / 25), np.zeros(300))
    _, circle, straight, same_side = thresholds.flight_counts(np.arange(300.0), x, y)
    assert thresholds.circle_time(circle) == 25
    assert straight[0] == straight.sum() and same_side[-1] == same_side.sum()


def test_agreement_and_confusion_by_hand():
    a = np.array([0, 0, 1, 1, 2, 2, 2, -1])
    b = np.array([0, 1, 1, 1, 2, 0, -1, 2])  # the last two seconds are labelled by one path only
    table = compare.confusion(a, b)
    assert table.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]  # rows a, columns b
    assert compare.shares(np.r_[0, table.ravel()][None]).tolist() == [4 / 6]  # 4 of the 6 seconds both label


def test_phase_stats_leave_out_first_and_last_phase():
    path = np.array([-1, 0, 0, 1, 1, 1, 2, 2, 0, -1])  # climb 2 s, search 3 s, transition 2 s, climb 1 s
    table = compare.run_table(path)
    assert table["phase"].tolist() == [0, 1, 2, 0] and table["duration"].tolist() == [2, 3, 2, 1]
    assert table["inside"].tolist() == [False, True, True, False]  # both climbs are the first or last phase
    stats = compare.describe(table)
    assert stats["share"] == {"climb": 3 / 8, "search": 3 / 8, "transition": 2 / 8}
    assert stats["median_duration_s"]["search"] == 3 and np.isnan(stats["median_duration_s"]["climb"])
    # climbs of 1 and 3 s inside the flight: the median is 2
    assert compare.describe(compare.run_table(np.array([1, 0, 2, 0, 0, 0, 2, 1])))["median_duration_s"]["climb"] == 2


def test_his_labels_are_moved_to_our_clock(monkeypatch):
    """His seconds 0-9 are climb and 10-19 transition; with t_his = t_ours + 5, our seconds 3 to 8 are his 8 to 13."""
    his = np.array([1, 1]), np.array([0, 2], np.int8), np.array([0, 10]), np.array([9, 19])
    monkeypatch.setitem(compare._cache, "runs", his)
    assert compare.his_path(1, 5, 3, 6).tolist() == [0, 0, 2, 2, 2, 2]
