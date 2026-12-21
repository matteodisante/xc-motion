"""Phases: cut every flight into transition, search and climb with a hidden Markov model.

  thresholds  before step 1: the thresholds of the variables, read from the flights
  variables   step 1: every second of a flight becomes one symbol from 0 to 7
  train       step 2: find the model (Baum-Welch)
  label       step 3: cut every flight into phases with the trained model
  hmm         the model itself, used by train and label
  compare     check: the labels with other votes, and against Vilpellet's
"""
