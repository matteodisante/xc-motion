def same_side_count(turns):
    """Of the STRONGEST turns of each window, how many go to the more frequent side."""
    order = np.argsort(-np.abs(turns), axis=1)[:, :STRONGEST]
    strongest = np.take_along_axis(turns, order, axis=1)
    return np.maximum(np.sum(strongest > 0, axis=1), np.sum(strongest < 0, axis=1))
