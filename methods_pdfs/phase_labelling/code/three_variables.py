def three_variables(x, y, z):
    """straight, rising, one_way at the seconds FIRST, FIRST + 1, ... The window of second s goes
    from s - 15 to s + 15 for the altitude, and holds the 30 turns from s - 15 to s + 14."""
    turns = sliding_window_view(turn_rate(x, y), WINDOW)  # one row of 30 turns per second
    n = len(x) - SHORTEST
    turns = turns[:n]

    straight = straight_count(turns) >= STRAIGHT_SHARE * WINDOW
    start = TURN_STEP
    rising = z[start + WINDOW:start + WINDOW + n] > z[start:start + n]
    one_way = same_side_count(turns) >= ONE_WAY_SHARE * STRONGEST
    return straight, rising, one_way
