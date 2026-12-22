import numpy as np

from src.terrain.terrain import X0, Y0, classify, flight_terrain, look_up


def test_classify_uses_the_thresholds():
    for z, c in [(299, 1), (300, 2), (800, 3), (1500, 4)]:
        assert classify(np.full((500, 500), z, np.float32))[250, 250] == c


def test_a_narrow_valley_takes_the_class_of_the_mountains_around():
    z = np.full((500, 500), 2000, np.float32)
    z[:, 240:260] = 200
    assert classify(z)[250, 250] == 4


def test_missing_cells_have_no_class_and_do_not_lower_the_mean():
    z = np.full((500, 500), 2000, np.float32)
    z[:, 300:] = 0
    c = classify(z)
    assert c[250, 250] == 4
    assert c[250, 350] == 0


def test_no_class_when_less_than_half_of_the_square_has_an_elevation():
    z = np.zeros((500, 500), np.float32)
    z[:, 150:350] = 2000  # 200 of the 401 columns around column 250
    assert classify(z)[250, 250] == 0
    z[:, 350] = 2000  # 201 of 401
    assert classify(z)[250, 250] == 4


def test_look_up_takes_the_nearest_cell_centre():
    cells = np.array([[1, 2], [3, 4]], np.uint8)
    x = X0 + np.array([0, 12, 13, 25, 25, 500, -13])
    y = Y0 - np.array([0, 0, 0, 0, 25, 0, 0])
    assert list(look_up(cells, x, y)) == [1, 1, 2, 2, 4, 0, 0]


def test_flight_terrain_needs_95_percent_of_all_fixes():
    assert flight_terrain([0, 95, 5, 0, 0]) == "flatlands"
    assert flight_terrain([0, 5, 95, 0, 0]) == "middle lands"
    assert flight_terrain([0, 6, 94, 0, 0]) == "mixed"
    assert flight_terrain([6, 94, 0, 0, 0]) == "mixed"


def test_low_and_high_mountains_count_together():
    assert flight_terrain([0, 0, 5, 50, 45]) == "highlands"
    assert flight_terrain([0, 0, 6, 50, 44]) == "mixed"
