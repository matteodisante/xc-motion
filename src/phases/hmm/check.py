"""Does a hidden Markov model like Vilpellet's give the same phases as the fixed rule of src/phases/label.py?

The model (src/phases/hmm/model.py) is trained on the symbols of all the study flights. Nobody has labelled the flights
by hand, so the training only looks for the model that makes the symbols most probable. It starts from what we mean by
the three phases (ANSWERS) and climbs to the nearest best model: another start can end elsewhere. Then each flight gets
its most probable sequence of phases (Viterbi) and the same vote as in label.py.

Input: the symbols of src/phases/variables.py.
Output, in /Volumes/SSD_DATA/xc-motion/phases/hmm/:
  model.json    phases (order of rows and columns), start (3), move (3 x 3, one second), emit (3 x 8 symbols), flights,
                seconds, loglik_per_second (at each round of the training; it must never go down)
  compare.json  same_before_vote, same_after_vote (share of the seconds with the same phase as the rule), flight_p01
                (99% of the flights agree at least this much, after the vote), labelling (phases per hour, share of the
                time and median durations, as in ../compare.json)

Run: ../xc-lab/common/memguard.sh 8 uv run python -m src.phases.hmm.check
"""
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from src.phases.compare import describe, run_table
from src.phases.hmm.model import best_path, expected_counts, new_model
from src.phases.label import PHASES, majority, rule
from src.phases.variables import OUT, read_symbols

#            straight  rising  one_way
ANSWERS = [[0.05, 0.95, 0.95],  # climb: turns to one side and goes up
           [0.05, 0.50, 0.20],  # search: turns to both sides, up or down
           [0.95, 0.20, 0.20]]  # transition: straight and down
"""Where the training starts: the probability of a yes to each variable (straight, rising, one_way), in each phase."""
STAY = 0.99
"""where the training starts: probability of being in the same phase one second later"""
TOLERANCE = 1e-4
"""stop when no probability of the model changes by more than this in a round"""
MAX_ROUNDS = 100


def first_model():
    """The model the training starts from. To begin with, the three answers are taken as independent: the
    probability of a symbol is the product of its three answers. The training is then free to change every number."""
    start = np.full(3, 1 / 3)
    move = np.full((3, 3), (1 - STAY) / 2)
    np.fill_diagonal(move, STAY)
    emit = np.ones((3, 8))
    for i in range(3):
        for symbol in range(8):
            answers = [symbol // 4, symbol // 2 % 2, symbol % 2]  # straight, rising, one_way
            for p_yes, yes in zip(ANSWERS[i], answers):
                emit[i, symbol] *= p_yes if yes else 1 - p_yes
    return start, move, emit


def yes_shares(emit):
    """Back from the 8 symbols to the three variables: probability of a yes to each one, in each phase."""
    symbols = np.arange(8)
    return np.column_stack([emit[:, symbols // 4 == 1].sum(axis=1),
                            emit[:, symbols // 2 % 2 == 1].sum(axis=1),
                            emit[:, symbols % 2 == 1].sum(axis=1)])


def counts_of_part(job):
    """Expected counts of all the flights of one file, added up; then flights, seconds and log-likelihood."""
    path, model = job
    n_start, n_move, n_emit = np.zeros(3), np.zeros((3, 3)), np.zeros((3, 8))
    flights, seconds, loglik = 0, 0, 0.0
    for _, _, symbols in read_symbols(path):
        a, b, c, ll = expected_counts(symbols, *model)
        n_start += a
        n_move += b
        n_emit += c
        flights += 1
        seconds += len(symbols)
        loglik += ll
    return n_start, n_move, n_emit, flights, seconds, loglik


def train(paths, pool):
    """Baum-Welch rounds from first_model() until the model stops changing."""
    model, history = first_model(), []
    for round_ in range(1, MAX_ROUNDS + 1):
        parts = pool.map(counts_of_part, [(path, model) for path in paths], chunksize=1)
        n_start, n_move, n_emit, flights, seconds, loglik = (sum(values) for values in zip(*parts))
        updated = new_model(n_start, n_move, n_emit)
        change = max(np.abs(new - old).max() for new, old in zip(updated, model))
        model = updated
        history.append(loglik / seconds)
        print(f"round {round_}: log-likelihood per second {history[-1]:.6f}, largest change {change:.6f}", flush=True)
        if change < TOLERANCE:
            return model, history, flights, seconds
    raise RuntimeError(f"the model still changes after {MAX_ROUNDS} rounds")


def compare_part(job):
    """For each flight of one file: its seconds, those with the same phase as the rule before the vote, and after it.
    Then the phases of the model after the vote (run_table)."""
    path, model = job
    same, tables = [], []
    for _, _, symbols in read_symbols(path):
        ours, his = rule(symbols), best_path(symbols, *model)
        voted = majority(his)
        same.append((len(symbols), np.sum(ours == his), np.sum(majority(ours) == voted)))
        tables.append(run_table(voted))
    return np.array(same), pd.concat(tables)


def main():
    paths = sorted((OUT / "symbols").glob("part-*.parquet"))
    with Pool(8) as pool:
        model, history, flights, seconds = train(paths, pool)
        parts = pool.map(compare_part, [(path, model) for path in paths], chunksize=1)
    n, before, after = np.concatenate([same for same, _ in parts]).T
    model_record = {"phases": PHASES, **{name: table.tolist() for name, table in zip(["start", "move", "emit"], model)},
                    "flights": int(flights), "seconds": int(seconds), "loglik_per_second": history}
    compare_record = {"same_before_vote": before.sum() / n.sum(), "same_after_vote": after.sum() / n.sum(),
                      "flight_p01": float(np.quantile(after / n, 0.01)),
                      "labelling": describe(pd.concat([table for _, table in parts]))}
    (OUT / "hmm").mkdir(exist_ok=True)
    (OUT / "hmm/model.json").write_text(json.dumps(model_record, indent=1))
    (OUT / "hmm/compare.json").write_text(json.dumps(compare_record, indent=1))
    print("probability of a yes (straight, rising, one_way): the phases must still look like ANSWERS")
    for phase, shares in zip(PHASES, yes_shares(model[2])):
        print(f"  {phase:10s}", shares.round(2))
    print(json.dumps(compare_record, indent=1))


if __name__ == "__main__":
    main()
