import numpy as np
import pytest

from cfd_python.advanced.riemann import star_state


SOD_LEFT = (1.0, 0.0, 1.0)
SOD_RIGHT = (0.125, 0.0, 0.1)


def test_sod_star_values_match_reference_solution():
    star = star_state(SOD_LEFT, SOD_RIGHT)
    assert star.pressure == pytest.approx(0.303130178, abs=1e-8)
    assert star.velocity == pytest.approx(0.92745262, abs=1e-8)


def test_symmetric_collision_increases_pressure_and_stops_the_center():
    star = star_state((1, 2, 1), (1, -2, 1))
    assert star.pressure > 1
    assert star.velocity == pytest.approx(0)


def test_exact_sampler_reports_vacuum_formation():
    with pytest.raises(ValueError, match="nonvacuum"):
        star_state((1, -10, 1), (1, 10, 1))
