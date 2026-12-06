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


def test_sod_samples_far_states_and_both_contact_densities():
    from cfd_python.advanced.riemann import sample

    points = [-3.0, -0.5, 0.1, 1.1, 2.5]
    rho, u, p = sample(SOD_LEFT, SOD_RIGHT, points)
    np.testing.assert_allclose([rho[0], u[0], p[0]], SOD_LEFT)
    np.testing.assert_allclose([rho[-1], u[-1], p[-1]], SOD_RIGHT)
    assert 0.426 < rho[2] < 0.427
    assert 0.265 < rho[3] < 0.266
    assert rho[2] < rho[1] < rho[0]
    assert p[2] == pytest.approx(p[3])


def test_reversing_the_tube_reflects_the_exact_solution():
    from cfd_python.advanced.riemann import sample

    xi = np.linspace(-2, 2, 20)
    forward = sample(SOD_LEFT, SOD_RIGHT, xi)
    reverse = sample(SOD_RIGHT, SOD_LEFT, -xi)
    np.testing.assert_allclose(reverse, forward * np.array([1, -1, 1])[:, None], atol=1e-13)


def test_near_vacuum_rare_fans_retain_a_positive_star_pressure():
    gamma = 1.4
    acoustic = np.sqrt(gamma)
    speed = 0.995 * 2 * acoustic / (gamma - 1)
    star = star_state((1, -speed, 1), (1, speed, 1), gamma)
    expected = 0.005**(2 * gamma / (gamma - 1))
    assert star.pressure > 0
    assert star.pressure == pytest.approx(expected, rel=1e-10, abs=0)
