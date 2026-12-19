def new_model(n_start, n_move, n_emit):
    """Each row of counts divided by its sum."""
    start = n_start / n_start.sum()
    move = n_move / n_move.sum(axis=1, keepdims=True)
    emit = n_emit / n_emit.sum(axis=1, keepdims=True)
    return start, move, emit
