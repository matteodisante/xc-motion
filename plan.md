# Plan

How paraglider motion changes with terrain, and alone vs in a group. One pipeline, one short report.

1. **Raw data** (done). FFVL flights, paragliders only.
2. **Cleaning** (done). We study the flights from mainland France logged at 1 Hz, with no gap over 10 s.
3. **Terrain** (done). Plains, hills, low and high mountains; a flight has a terrain if 80% of it is there (to confirm).
4. **Phases** (done). Transition, search, climb: an HMM in the style of Vilpellet, trained on our flights.
   Method in `methods_pdfs/phase_labelling/`.
5. **Motion per terrain.** MSD, alpha(tau), K(tau), and how long each phase lasts.
6. **Ridges.** Alpha is lowest in high mountains: do routes follow the crests? Alps and Pyrenees.
7. **Groups.** Grouping rule as in November, simplified: no glide-heading condition, time lag 30 min, no null model.
8. **Alone vs group, lowlands.** Alone = nobody within 10 km for the whole flight. Same quantities as in step 5.

## Later, only if needed

- Phases: a fixed symbol-to-phase table plus the vote, instead of the HMM, if it gives the same phases.

## Rules

- Simplest route that works. A step or a check stays only if a result depends on it.
- Code in `src/<step>/`, tests in `tests/<step>/`, run as `uv run python -m src.<step>.<file>`. Nothing copied from other repos.
