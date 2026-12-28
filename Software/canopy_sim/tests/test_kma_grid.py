import pytest

from canopy.weather.kma_grid import grid_to_latlon, in_grid_domain, latlon_to_grid


def test_seoul_city_hall_is_60_127():
    assert latlon_to_grid(37.5665, 126.9780) == (60, 127)


def test_reference_point_38N_126E_is_43_136():
    # 격자 정의의 기준점
    assert latlon_to_grid(38.0, 126.0) == (43, 136)


@pytest.mark.parametrize("nx,ny", [(60, 127), (98, 76), (52, 38), (1, 1), (149, 253), (127, 127)])
def test_grid_roundtrip(nx, ny):
    lat, lon = grid_to_latlon(nx, ny)
    assert latlon_to_grid(lat, lon) == (nx, ny)


def test_domain():
    assert in_grid_domain(60, 127)
    assert not in_grid_domain(0, 127)
    assert not in_grid_domain(60, 254)
