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
