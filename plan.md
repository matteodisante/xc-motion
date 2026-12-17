# Plan

How paraglider motion changes with terrain, and alone vs in a group. One pipeline, one short report
(Italian, at most 20 pages with everything). Built step by step; each step is done when its code has tests
and its numbers are in the report.

Status: step 2 (cleaning) done, 2026-12-17. Next: step 3 (terrain).

1. **Raw data.** FFVL IGC files (186,052 paraglider flights) and their catalogue. Paragliders only, no hang gliders.
2. **Cleaning** (done). As few steps as possible, only those that change a result. Keeps the flights that take
   off in mainland France, of every logging rate. Positions in absolute Lambert-93 metres (one plane for all
   pilots, same frame as the IGN DEM); GPS altitude, plus pressure altitude where the file has it; UTC start
   time of each flight. Missing seconds stay missing.
   - 1 Hz flights = at least 90% of the seconds logged, `(n_kept - 1) / duration_s >= 0.9`. Steps 3 to 8 use
     these (105,847); the other flights serve only the alone test of step 8.
3. **Terrain.** Each fix of the 1 Hz flights gets a class (plains, hills, low mountains, high mountains); a flight gets the class
   held by at least 80% of its kept fixes, else "mixed".
   - Study: two rules side by side, flight counts per class under each.
     (a) Hammond on a 200 m grid (relief and gentle-slope share in a ~10 km window);
     (b) mean altitude of the 10 km x 10 km cell: plains < 300 m, hills 300-800, low mountains 800-1500,
     high mountains >= 1500.
   - Rule used afterwards: Hammond.
   - To settle first: Hammond window and thresholds; what to do with fixes outside the DEM (across the border).
4. **Phases.** HMM in the style of Vilpellet, trained on our flights: transition, search, climb. A missing
   second is a missing observation (emission probability 1), with no interpolation and no splitting.
5. **Motion per terrain.** MSD and alpha(tau) for all 1 Hz flights; the thinning of the sample at large tau;
   the chained MSD* and alpha*(tau) (name to settle); alpha fitted from 500 s, one per terrain; K(tau).
   Clock: empirical survival of each phase (log-log), Hill tail exponent per phase and terrain; mean duration
   per phase; share of searches that become climbs.
6. **Ridges.** Alpha is lowest in high mountains: do routes follow the crests? Crests of Alps and Pyrenees;
   Alps vs Pyrenees alike (alpha, heading autocorrelation, fractal dimension); heading autocorrelation of
   routes vs crests.
7. **Groups.** Grouping rule as in November, simplified (drop the glide-heading condition); time lag fixed
   at 30 min, no null model. Groups are formed among 1 Hz flights only, since the rule uses the HMM phases.
   First drop duplicate tracks: two flights with the same positions at the same seconds are one track
   (66 pairs of byte-identical tracks among the France flights, 19 of them under two different pilots).
8. **Alone vs group, lowlands (plains + hills).** Alone = no other pilot within 10 km for the whole flight,
   tested against all cleaned flights in France of every logging rate (a distance needs no phases, and a
   neighbour with a 5 s logger is still a neighbour);
   group = the group time of a flight. chained MSD*, alpha*(tau), mean alpha*, K(tau), mean K, clock statistics.

## Rules

- Simplest route that works. A step or a check stays only if a result depends on it.
- Code written here from scratch; nothing copied from xc-lab or xc-dynamics.
- Cite only the papers we take something concrete from (now: Vilpellet; Hill 1975; Hammond 1964 / Dikau 1991).
- Data: raw read-only; everything we produce goes to `/Volumes/SSD_DATA/xc-motion/`, one folder per step.
