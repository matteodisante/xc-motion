"""Step 2 of the phases: find the model (training, Baum-Welch).

Nobody has labelled the flights by hand, so there is nothing to imitate: the training looks for the model that makes
the symbols of all the study flights most probable. It uses every flight, it needs no separate test set.

It starts from what we mean by the three phases (ANSWERS). The start matters: it decides which phase is which, and
the training only climbs to the nearest best model.

Input: the symbols written by src/phases/variables.py.
Output: /Volumes/SSD_DATA/xc-motion/phases/model.json with the three tables (phases in the order of PHASES), the
number of flights and seconds, and the log-likelihood per second at each round (it must never go down).
While it runs, phases/train_checkpoint.json holds the model of the last round: a run stopped by hand starts again
from there, and the file is deleted at the end.

Run: ../xc-lab/common/memguard.sh 8 uv run python -m src.phases.train
"""
import json
from multiprocessing import Pool

import numpy as np

from src.phases.hmm import expected_counts, new_model
from src.phases.variables import OUT, read_symbols

PHASES = ["climb", "search", "transition"]

#            straight  rising  one_way
ANSWERS = [[0.05, 0.95, 0.95],  # climb: turns to one side and goes up
           [0.05, 0.50, 0.20],  # search: turns to both sides, up or down
           [0.95, 0.20, 0.20]]  # transition: straight and down
"""Where the training starts: the probability of a yes to each variable (straight, rising, one_way), in each phase.
climb turns to one side and goes up, search turns to both sides, up or down, transition goes straight and down."""
STAY = 0.99
"""probability of being in the same phase one second later"""

TOLERANCE = 1e-4
"""stop when no probability of the model changes by more than this in a round"""
MAX_ROUNDS = 100
CHECKPOINT = OUT / "train_checkpoint.json"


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


def train(paths, pool, checkpoint=None):
    """Baum-Welch rounds from first_model() until the model stops changing. With a checkpoint file, the model is saved
    there after each round, so a run stopped by hand (or by unplugging the disk) starts again from the last round done."""
    model, history = first_model(), []
    if checkpoint and checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        model, history = tuple(np.array(saved[name]) for name in ["start", "move", "emit"]), saved["history"]
        print(f"resuming after round {len(history)}", flush=True)
    for round_ in range(len(history) + 1, MAX_ROUNDS + 1):
        parts = pool.map(counts_of_part, [(path, model) for path in paths], chunksize=1)
        n_start, n_move, n_emit, flights, seconds, loglik = (sum(values) for values in zip(*parts))
        updated = new_model(n_start, n_move, n_emit)
        change = max(np.abs(new - old).max() for new, old in zip(updated, model))
        model = updated
        history.append(loglik / seconds)
        if checkpoint:
            saved = {"start": model[0].tolist(), "move": model[1].tolist(), "emit": model[2].tolist(), "history": history}
            checkpoint.with_suffix(".tmp").write_text(json.dumps(saved))
            checkpoint.with_suffix(".tmp").replace(checkpoint)  # a stop while writing never leaves half a file
        print(f"round {round_}: log-likelihood per second {history[-1]:.6f}, largest change {change:.6f}", flush=True)
        if change < TOLERANCE:
            return model, history, flights, seconds
    raise RuntimeError(f"the model still changes after {MAX_ROUNDS} rounds")


def main():
    paths = sorted((OUT / "symbols").glob("part-*.parquet"))
    with Pool(8) as pool:
        (start, move, emit), history, flights, seconds = train(paths, pool, CHECKPOINT)
    record = {"phases": PHASES, "start": start.tolist(), "move": move.tolist(), "emit": emit.tolist(),
              "flights": int(flights), "seconds": int(seconds), "loglik_per_second": history}
    (OUT / "model.json").write_text(json.dumps(record, indent=1))
    CHECKPOINT.unlink()
    print("probability of a yes (straight, rising, one_way): the phases must still look like ANSWERS")
    for phase, shares in zip(PHASES, yes_shares(emit)):
        print(f"  {phase:10s}", shares.round(2))


if __name__ == "__main__":
    main()
