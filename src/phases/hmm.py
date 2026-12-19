"""The hidden Markov model, as in methods_pdfs/phase_labelling: no data are read here.

A model is three tables of probabilities (K phases, 8 symbols):
  start[i]    probability that a flight starts in phase i
  move[i, j]  probability that the phase is j at the next second, if it is i now
  emit[i, s]  probability of seeing symbol s in phase i

Training (Baum-Welch) repeats two moves until the model stops changing:
  expected_counts  with the current model, how probable is each phase at each second? Add these up over the flight
  new_model        turn the counts into probabilities
Labelling is best_path (Viterbi): the most probable sequence of phases of a flight.

The loops are compiled by numba (@njit), which makes them about as fast as C.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def forward(symbols, start, move, emit):
    """ahead[t, i]: probability of phase i at second t, given the symbols up to t.
    scale[t]: probability of the symbol at t, given the ones before it."""
    n, K = len(symbols), len(start)
    ahead = np.zeros((n, K))
    scale = np.zeros(n)
    for t in range(n):
        for j in range(K):
            if t == 0:
                arrive = start[j]
            else:
                arrive = 0.0
                for i in range(K):
                    arrive += ahead[t - 1, i] * move[i, j]
            ahead[t, j] = arrive * emit[j, symbols[t]]
        scale[t] = ahead[t].sum()
        ahead[t] /= scale[t]
    return ahead, scale


@njit(cache=True)
def backward(symbols, scale, move, emit):
    """back[t, i]: how much the symbols after t favour phase i at t (1 = not at all for or against)."""
    n, K = len(symbols), len(move)
    back = np.ones((n, K))
    for t in range(n - 2, -1, -1):
        for i in range(K):
            total = 0.0
            for j in range(K):
                total += move[i, j] * emit[j, symbols[t + 1]] * back[t + 1, j]
            back[t, i] = total / scale[t + 1]
    return back


@njit(cache=True)
def expected_counts(symbols, start, move, emit):
    """Expected counts of one flight: how often it starts in i, moves from i to j, shows s while in i.
    Also the log-likelihood: the log of the probability that the model gives to its symbols."""
    n, K = len(symbols), len(start)
    ahead, scale = forward(symbols, start, move, emit)
    back = backward(symbols, scale, move, emit)
    n_start, n_move, n_emit = np.zeros(K), np.zeros((K, K)), np.zeros((K, emit.shape[1]))
    for t in range(n):
        for i in range(K):
            p_phase = ahead[t, i] * back[t, i]  # probability of phase i at t
            n_emit[i, symbols[t]] += p_phase
            if t == 0:
                n_start[i] += p_phase
            if t < n - 1:
                for j in range(K):
                    after = emit[j, symbols[t + 1]] * back[t + 1, j] / scale[t + 1]
                    n_move[i, j] += ahead[t, i] * move[i, j] * after
    return n_start, n_move, n_emit, np.log(scale).sum()


def new_model(n_start, n_move, n_emit):
    """Each row of counts divided by its sum."""
    start = n_start / n_start.sum()
    move = n_move / n_move.sum(axis=1, keepdims=True)
    emit = n_emit / n_emit.sum(axis=1, keepdims=True)
    return start, move, emit


@njit(cache=True)
def best_path_log(symbols, log_start, log_move, log_emit):
    """The loops of best_path, on the logs of the three tables."""
    n, K = len(symbols), len(log_start)
    best = np.zeros((n, K))  # log-probability of the best sequence that is in phase j at t
    came_from = np.zeros((n, K), np.int8)  # the phase at t - 1 in that sequence
    for j in range(K):
        best[0, j] = log_start[j] + log_emit[j, symbols[0]]
    for t in range(1, n):
        for j in range(K):
            arrive = best[t - 1] + log_move[:, j]
            came_from[t, j] = np.argmax(arrive)
            best[t, j] = arrive[came_from[t, j]] + log_emit[j, symbols[t]]
    path = np.zeros(n, np.int8)
    path[-1] = np.argmax(best[-1])
    for t in range(n - 1, 0, -1):  # walk back from the end
        path[t - 1] = came_from[t, path[t]]
    return path


def best_path(symbols, start, move, emit):
    """The most probable sequence of phases of one flight (Viterbi). Sums of logs instead of products, because
    the product of thousands of probabilities is too small for a computer."""
    with np.errstate(divide="ignore"):  # log(0) = -inf: an impossible move or symbol, as it should be
        return best_path_log(symbols, np.log(start), np.log(move), np.log(emit))
