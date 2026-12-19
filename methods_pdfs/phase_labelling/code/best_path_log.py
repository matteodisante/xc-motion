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
