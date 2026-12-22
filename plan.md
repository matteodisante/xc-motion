# Plan

How paraglider motion changes with terrain, and alone vs in a group. One pipeline, one short report.

1. **Raw data** (done). FFVL flights, paragliders only.
2. **Cleaning** (done). We study the flights from mainland France logged at 1 Hz, with no gap over 10 s.
3. **Terrain** (done). Flatlands, middle lands, highlands; a flight has a terrain if 95% of it is there.
4. **Open flights** (done). Terrain and groups are studied only on the flights that land far from the takeoff (rho > 0.8).
5. **Phases** (done). Transition, search, climb: Vilpellet's three questions every second, a fixed rule, a vote.
   Method in `methods_pdfs/phase_labelling/`.
6. **Motion per terrain** (written, to be reviewed). MSD, alpha and K above 500 s, how long each phase lasts, how often a search finds a climb.
7. **Ridges.** Alpha is lowest in high mountains: do routes follow the crests? Alps and Pyrenees.
8. **Groups.** Grouping rule as in November, simplified: no glide-heading condition, time lag 30 min, no null model.
9. **Alone vs group, lowlands.** Alone = nobody within 10 km for the whole flight. Same quantities as in step 6.

## Rules

- Simplest route that works. A step or a check stays only if a result depends on it.
- Code in `src/<step>/`, tests in `tests/<step>/`, run as `uv run python -m src.<step>.<file>`. Nothing copied from other repos.
