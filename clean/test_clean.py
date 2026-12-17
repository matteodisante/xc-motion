import numpy as np

from clean.clean import clean_flight, cut_ground, drop_jumps, order_time


def b_record(t, lat, lon, z, flag="A", zb=0):
    h, m, s = t // 3600 % 24, t // 60 % 60, t % 60
    la_d, la_m = int(lat), round((lat - int(lat)) * 60000)
    lo_d, lo_m = int(lon), round((lon - int(lon)) * 60000)
    return f"B{h:02d}{m:02d}{s:02d}{la_d:02d}{la_m:05d}N{lo_d:03d}{lo_m:05d}E{flag}{zb:05d}{z:05d}\n"


def write_igc(path, records):
    path.write_text("AXXX test\nHFDTE010120\n" + "".join(records))


def test_order_time_drops_repeats_and_backward_times():
    t = np.array([10.0, 11.0, 11.0, 9.0, 12.0, 11.5, 13.0])
    assert list(order_time(t)) == [0, 1, 4, 6]


def test_drop_jumps_removes_a_spike_and_keeps_the_rest():
    t = np.arange(5.0)
    x = np.array([0.0, 10.0, 5000.0, 30.0, 40.0])
    y = np.zeros(5)
    assert list(drop_jumps(t, x, y)) == [0, 1, 3, 4]


def test_cut_ground_keeps_only_the_moving_part():
    t = np.arange(300.0)
    x = np.zeros(300)
    x[100:200] = 10.0 * (t[100:200] - 100)  # 10 m/s from 100 s to 199 s
    x[200:] = x[199]
    a, b = cut_ground(t, x, np.zeros(300))
    assert 80 <= a <= 100
    assert 199 <= b <= 220


def test_cut_ground_none_when_never_moving():
    t = np.arange(100.0)
    assert cut_ground(t, np.zeros(100), np.zeros(100)) is None


def test_clean_flight_end_to_end(tmp_path):
    recs = []
    for i in range(400):
        lon = 6.0 + (min(max(i, 50), 350) - 50) * 1e-4  # about 7.5 m/s east at 45 N
        recs.append(b_record(36000 + i, 45.0, lon, 1000))
    recs[200] = b_record(36200, 45.5, 6.0, 1000)  # a jump of about 55 km
    recs[201] = b_record(36201, 45.0, 6.0151, 1000, flag="V")  # invalid
    path = tmp_path / "2020-01-01_123.igc"
    write_igc(path, recs)
    fixes, row = clean_flight(path)
    assert row["verdict"] == "kept"
    assert row["n_valid"] == 399
    assert row["n_no_jumps"] == 398
    assert fixes["t"][0] == 0
    assert row["date"] == "2020-01-01"
    assert 36000 + 30 <= row["start_utc_s"] <= 36000 + 50  # the take-off at 50 s, cut in 20-s windows
    assert 280 <= row["duration_s"] <= 340  # windows of 20 s at each end
    step = np.hypot(np.diff(fixes["x"]), np.diff(fixes["y"]))
    assert (step / np.diff(fixes["t"])).max() < 10  # no jump left, speed about 7.9 m/s


def test_clean_flight_keeps_2s_logging_with_its_rate(tmp_path):
    recs = [b_record(36000 + 2 * i, 45.0, 6.0 + i * 1e-4, 1000, zb=990) for i in range(100)]
    path = tmp_path / "2020-01-01_7.igc"
    write_igc(path, recs)
    fixes, row = clean_flight(path)
    assert row["verdict"] == "kept" and row["median_dt"] == 2
    assert not row["baro_zero"] and (fixes["zb"] == 990).all()


def test_in_france():
    from clean.clean import in_france
    assert in_france("38") and in_france("05")
    assert not in_france("2A") and not in_france("2b") and not in_france("20")
    assert not in_france("974") and not in_france("Spain") and not in_france("0") and not in_france("74?")


def test_counts_of_b_records_and_baro(tmp_path):
    recs = [b_record(36000 + i, 45.0, 6.0 + i * 1e-4, 1000) for i in range(100)]
    recs[10] = b_record(36010, 45.0, 6.001, 1000, flag="V")
    path = tmp_path / "2020-01-01_9.igc"
    write_igc(path, recs)
    fixes, row = clean_flight(path)
    assert row["verdict"] == "kept"
    assert row["n_b"] == 100 and row["n_valid"] == 99
    assert row["baro_zero"] and row["median_dt"] == 1
    assert np.isnan(fixes["zb"]).all()  # no pressure altitude in the file
