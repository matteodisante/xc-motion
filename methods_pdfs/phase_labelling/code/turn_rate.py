def turn_rate(x, y):
    """Turn at each second in rad/s, positive to the left. The first and last TURN_STEP seconds
    have none: turn[i] belongs to second i + TURN_STEP."""
    dx = x[TURN_STEP:] - x[:-TURN_STEP]
    dy = y[TURN_STEP:] - y[:-TURN_STEP]
    direction = np.arctan2(dy, dx)
    change = direction[TURN_STEP:] - direction[:-TURN_STEP]
    change = (change + np.pi) % (2 * np.pi) - np.pi  # the short way round, between -pi and pi
    return change / TURN_STEP
