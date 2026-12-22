def rule(symbols):
    """The phase of each second from its symbol."""
    straight, rising, one_way = symbols // 4 == 1, symbols // 2 % 2 == 1, symbols % 2 == 1
    phase = np.full(len(symbols), PHASES.index("search"))
    phase[straight] = PHASES.index("transition")
    phase[rising & one_way] = PHASES.index("climb")
    return phase
