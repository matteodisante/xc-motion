"""Check of the phases, used by no other step: a hidden Markov model like Vilpellet's gives the same phases as the
fixed rule of src/phases/label.py.

  model  the model itself: training (Baum-Welch) and labelling (Viterbi) of one flight
  check  trains it on all the study flights and compares its phases with those of the rule
"""
