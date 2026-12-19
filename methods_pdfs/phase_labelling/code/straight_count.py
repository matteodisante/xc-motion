def straight_count(turns):
    """How many turns of each window are weak."""
    return np.sum(np.abs(turns) < TURN_MAX, axis=1)
