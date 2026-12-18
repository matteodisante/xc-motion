# Plan

How paraglider motion changes with terrain, and alone vs in a group. One pipeline, one short report
(Italian, at most 20 pages with everything). Built step by step; each step is done when its code has tests
and its numbers are in the report.

Status: step 3 (terrain) done, 2026-12-18. Next: step 4 (phases).

1. **Raw data.** FFVL IGC files (186,052 paraglider flights) and their catalogue. Paragliders only, no hang gliders.
2. **Cleaning** (done). As few steps as possible, only those that change a result. Keeps the flights that take
   off in mainland France, of every logging rate. Positions in absolute Lambert-93 metres (one plane for all
   pilots, same frame as the IGN DEM); GPS altitude, plus pressure altitude where the file has it; UTC start
   time of each flight. Missing seconds stay missing.
   - Order: mainland France (from the catalogue), then the rules on the fixes, then the rules on the flights, which judge
     the cleaned track.
   - Flights to study = logged at 1 Hz (at least 90% of the seconds, `(n_kept - 1) / duration_s >= 0.9`) and no gap longer
     than 60 s between two kept fixes: 104,547, picked by `study_flights()` in `src/clean/clean.py`. Steps 3 to 8 use these.
   - The other cleaned flights stay in the data and serve only as possible neighbours in the alone test of step 8. For the
     same reason the flights that take off outside mainland France are cleaned too, in files of their own.
3. **Terrain** (done). Every 25 m cell of the IGN elevation model gets a class from the mean elevation of the 10 km x 10 km
   square centred on it, with the thresholds of Hernandez-Aguayo et al. 2026 (Eq. 1): plains < 300 m, hills 300-800,
   low mountains 800-1500, high mountains >= 1500. The mean uses the cells with an
   elevation; a cell has no class if they are less than half of its square. A fix gets the class of its cell;
   a flight gets the class held by at least 80% of its kept fixes (threshold to confirm), else "mixed". Mixed flights are
   not used when terrains are compared.
4. **Phases.** HMM in the style of Vilpellet, trained on our flights: transition, search, climb. First
   define the variables he uses, then compute them from the cleaned flights (vertical speed, heading, turn rate), then train. A missing
   second is a missing observation (emission probability 1), with no interpolation and no splitting.
5. **Motion per terrain.** MSD and alpha(tau) for all flights to study; the thinning of the sample at large tau;
   the chained MSD* and alpha*(tau) (name to settle); alpha fitted from 500 s, one per terrain; K(tau).
   Clock: empirical survival of each phase (log-log), Hill tail exponent per phase and terrain; mean duration
   per phase; share of searches that become climbs.
6. **Ridges.** Alpha is lowest in high mountains: do routes follow the crests? Crests of Alps and Pyrenees;
   Alps vs Pyrenees alike (alpha, heading autocorrelation, fractal dimension); heading autocorrelation of
   routes vs crests.
7. **Groups.** Grouping rule as in November, simplified (drop the glide-heading condition); time lag fixed
   at 30 min, no null model. Groups are formed among the flights to study only, since the rule uses the HMM phases.
   First drop duplicate tracks: two flights with the same positions at the same seconds are one track
   (66 pairs of byte-identical tracks among the France flights, 19 of them under two different pilots).
8. **Alone vs group, lowlands (plains + hills).** Alone = no other pilot within 10 km for the whole flight,
   tested against all cleaned flights, of every logging rate, with any gap, and also those that take off outside mainland
   France (a distance needs no phases, and a neighbour with a 5 s logger is still a neighbour). We only see the flights
   uploaded to the FFVL site, and the report says so;
   group = the group time of a flight. chained MSD*, alpha*(tau), mean alpha*, K(tau), mean K, clock statistics.

## Rules

- Simplest route that works. A step or a check stays only if a result depends on it.
- Code of the steps in `src/<step>/`, their tests in `tests/<step>/`. Run from the repository folder, as `uv run python -m src.<step>.<file>`.
- Code written here from scratch; nothing copied from xc-lab or xc-dynamics.
- Cite only the papers we take something concrete from (now: Vilpellet; Hill 1975; Hernandez-Aguayo et al. 2026, arXiv:2608.00241).
- Data: raw read-only; everything we produce goes to `/Volumes/SSD_DATA/xc-motion/`, one folder per step.
