"""Phases: cut every flight into transition, search and climb with a fixed rule and a vote.

  thresholds  before step 1: the thresholds of the variables, read from the flights
  variables   step 1: every second of a flight becomes one symbol from 0 to 7, the answers to three questions
  label       step 2: the rule and the vote turn the symbols into phases
  compare     check: the phases with other votes, and against Vilpellet's
  hmm         check: a hidden Markov model gives the same phases as the rule
"""
