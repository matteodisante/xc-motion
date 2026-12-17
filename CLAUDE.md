# xc-motion

Terrain and company in paraglider motion: one pipeline and one short report. The steps and their status are in
`plan.md`; read it first, then the newest entry of `logbook/` (Italian, newest day on top, a handover note for
the next session: Fatto / Trovato / Non va / Prossimo).

- Simplicity first: the fewest steps, the plainest code (loops are fine), and still fast enough to run.
- Code is written here; nothing is copied from xc-lab or xc-dynamics.
- The report is in Italian, at most 20 pages with everything included. Everything else (code, README, plan) is in English.
- Cite only the papers we take something concrete from.
- Paragliders only; hang gliders are not used.
- Raw data are read-only: IGC files under `/Volumes/SSD_DATA/xc-viewer-data/paragliders/raw/igc/`, DEM IGN 25 m under
  `/Volumes/SSD_DISANTE/IGN_France_Elevation_25m/`. Everything we produce goes to `/Volumes/SSD_DATA/xc-motion/<step>/`.
- When a step writes, renames or deletes a data folder or file, update `/Volumes/SSD_DATA/xc-motion/README.md`
  in the same change.
- Every python run on data goes through `../xc-lab/common/memguard.sh <GB> <cmd>`.
