"""One test per rule of the cleaning that would change a result if it were wrong, then one dirty flight
whose clean version is known."""
import numpy as np
import pandas as pd

from src.clean.clean import clean_flight, cut_ground, drop_jumps, in_france, order_time, read_b, study_flights


def b_record(t, lon, z, zb=0, flag="A"):
    """A B record at latitude 46.5 N, longitude lon (deg E)."""
    minutes = round((lon - int(lon)) * 60000)
    return f"B{t // 3600:02d}{t // 60 % 60:02d}{t % 60:02d}4630000N{int(lon):03d}{minutes:05d}E{flag}{zb:05d}{z:05d}\n"


def test_in_france():
    assert in_france("01") and in_france("38") and in_france("95")
    for dept in ("20", "2A", "2B", "974", "Spain", "nan"):
        assert not in_france(dept)


def test_read_b_decodes_a_known_record_and_skips_bad_ones(tmp_path):
    path = tmp_path / "a.igc"
    path.write_text("HFDTE010120\n"
                    "B1101355206343N00006198WA0058700558\n"  # example record: 52 06.343 N, 0 06.198 W
                    "B1101365206343N00006198WV0058700558\n"  # no GPS position
                    "B1101375206343N0000\n"  # truncated
                    "B11013852x6343N00006198WA0058700558\n")  # unreadable latitude
    t, lat, lon, z, zb, n_b, baro_zero = read_b(path)
    assert list(t) == [11 * 3600 + 1 * 60 + 35]
    assert abs(lat[0] - 52.1057167) < 1e-6 and abs(lon[0] + 0.1033) < 1e-6
    assert z[0] == 558 and zb[0] == 587
    assert n_b == 4 and not baro_zero


def test_order_time_drops_repeats_and_backward_times():
    assert list(order_time(np.array([10.0, 11.0, 11.0, 9.0, 12.0, 11.0, 13.0]))) == [0, 1, 4, 6]


def test_drop_jumps_at_50_m_per_s_from_the_last_kept_fix():
    t = np.array([0.0, 1.0, 2.0, 3.0, 13.0])
    x = np.array([0.0, 45.0, 100.0, 120.0, 600.0])  # 45 m/s kept, 55 dropped, then 37.5 and 48 (after a gap) kept
    assert list(drop_jumps(t, x, np.zeros(5))) == [0, 1, 3, 4]


def test_cut_ground_keeps_the_flight_and_not_the_walk():
    t = np.arange(400.0)
    speed = np.select([t < 100, t < 300], [1.0, 3.0], 0.0)  # walks, flies from 100 to 299 s, stands
    a, b = cut_ground(t, np.cumsum(speed), np.zeros(400))
    assert 90 <= a <= 100 and 299 <= b <= 310  # within half a window
    assert cut_ground(t, np.cumsum(np.ones(400)), np.zeros(400)) is None  # only walks


def test_clean_flight_gives_back_the_true_track(tmp_path):
    """Stands 60 s at the Lambert-93 origin (46.5 N, 3 E = 700 km, 6600 km), then flies east at about 7.7 m/s."""
    lon = {s: 3 + max(s - 60, 0) * 1e-4 for s in range(400)}
    recs = {s: b_record(36000 + s, lon[s], 1000 + s, zb=900 + s) for s in range(400) if not 200 <= s < 300}
    recs[100] = b_record(36100, lon[100], 1100, zb=1000, flag="V")  # no GPS position
    recs[120] = b_record(36120, 3.5, 1120, zb=1020)  # a jump of about 38 km
    recs[140] += recs[140]  # repeated fix
    recs[150] += recs[145]  # the clock goes back
    path = tmp_path / "2020-01-01_123.igc"
    path.write_text("".join(recs.values()))
    fixes, row = clean_flight(path)

    assert (row["n_b"], row["n_valid"], row["n_ordered"], row["n_no_jumps"]) == (302, 301, 299, 298)
    assert row["verdict"] == "kept" and row["date"] == "2020-01-01" and fixes["t"][0] == 0
    assert row["max_gap"] == 101  # seconds 200 to 299 are missing
    s = row["start_utc_s"] - 36000 + fixes["t"]  # true second of each kept fix
    assert 40 <= s[0] <= 60  # the first moving window starts less than 20 s before the take-off
    # nothing else is lost, and the 100 missing seconds stay missing
    assert list(s) == [i for i in range(s[0], 400) if i not in (100, 120) and not 200 <= i < 300]
    east = np.maximum(s - 60, 0) * 1e-4 * 76_800  # m; a degree of longitude at 46.5 N is 76.8 km
    assert np.abs(fixes["x"] - 700_000 - east).max() < 10
    assert np.abs(fixes["y"] - 6_600_000).max() < 10
    assert (fixes["z"] == 1000 + s).all() and (fixes["zb"] == 900 + s).all()


def test_no_pressure_altitude_is_nan_not_zero(tmp_path):
    path = tmp_path / "2020-01-01_9.igc"
    path.write_text("".join(b_record(36000 + s, 3 + s * 1e-4, 1000) for s in range(100)))
    fixes, row = clean_flight(path)
    assert row["baro_zero"] and np.isnan(fixes["zb"]).all()


def test_study_flights_needs_1_hz_and_no_gap_over_a_minute():
    flights = pd.DataFrame({
        "flight_id": [1, 2, 3, 4],
        "verdict": ["kept", "kept", "kept", "never moves"],
        "n_kept": [901, 900, 950, np.nan],  # 90% of 1000 s, just less, 95%
        "duration_s": [1000.0, 1000.0, 1000.0, np.nan],
        "max_gap": [60.0, 5.0, 61.0, np.nan],
    })
    assert list(study_flights(flights)["flight_id"]) == [1]
