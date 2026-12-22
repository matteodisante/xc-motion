def majority(path, vote=VOTE):
    """Each second takes the most frequent phase from `vote` seconds before to `vote` seconds
    after it (fewer at the ends of the flight). A tie goes to the first phase in the order of PHASES."""
    n = len(path)
    first = np.maximum(np.arange(n) - vote, 0)
    last = np.minimum(np.arange(n) + vote + 1, n)  # not included
    votes = []
    for phase in range(len(PHASES)):
        so_far = np.r_[0, np.cumsum(path == phase)]  # so_far[k]: seconds in this phase among the first k
        votes.append(so_far[last] - so_far[first])
    return np.argmax(votes, axis=0)
