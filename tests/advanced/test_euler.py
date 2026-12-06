import numpy as np
import pytest

from cfd_python.advanced.euler import conserved, physical_flux, primitive, sound_speed


def test_primitives_round_trip_for_broadcast_initial_conditions():
    u = np.array([-0.5, 0.0, 0.5])
    state = conserved(1.2, u, 2)
    rho, recovered, pressure = primitive(state)
    np.testing.assert_allclose(rho, 1.2)
    np.testing.assert_allclose(recovered, u)
    np.testing.assert_allclose(pressure, 2)
    assert sound_speed(1.2, 2) == pytest.approx(np.sqrt(1.4 * 2 / 1.2))


def test_gas_at_rest_has_only_a_pressure_momentum_flux():
    np.testing.assert_allclose(physical_flux(conserved(1, 0, 2)), [0, 2, 0])


@pytest.mark.parametrize("state", [[0, 0, 1], [1, 2, 1], [1, np.inf, 1]])
def test_primitive_rejects_nonphysical_temperature_or_density(state):
    with pytest.raises(ValueError):
        primitive(state)


@pytest.mark.parametrize("method", ["hll", "rusanov"])
def test_numerical_euler_flux_is_consistent_for_equal_states(method):
    from cfd_python.advanced.euler import interface_flux

    q = conserved([1, 2], [-3, 2], [1, 4])
    np.testing.assert_allclose(interface_flux(q, q, method=method), physical_flux(q))


def test_periodic_euler_contact_preserves_conserved_integrals():
    from cfd_python.advanced.euler import solve
    from cfd_python.advanced.grid import LineGrid

    grid = LineGrid(64)
    initial = conserved(1.5 + 0.3 * np.sin(2 * np.pi * grid.centers), 0.4, 1)
    result = solve(grid, initial, 0.35, boundary="periodic").values
    np.testing.assert_allclose(result.sum(axis=1), initial.sum(axis=1), atol=1e-12)
    _, u, p = primitive(result)
    np.testing.assert_allclose(u, 0.4, atol=1e-13)
    np.testing.assert_allclose(p, 1, atol=1e-13)


def test_sealed_euler_tube_conserves_mass_and_total_energy():
    from cfd_python.advanced.euler import solve
    from cfd_python.advanced.grid import LineGrid

    grid = LineGrid(30)
    initial = conserved(np.ones(grid.cells), 0.25, 1)
    result = solve(grid, initial, 0.12, boundary="wall").values
    np.testing.assert_allclose(result[[0, 2]].sum(axis=1), initial[[0, 2]].sum(axis=1))
    assert abs(result[1].sum()) < abs(initial[1].sum())


@pytest.mark.parametrize("method", ["hll", "rusanov"])
def test_sod_density_agrees_with_exact_profile_and_boundary_budget(method):
    from cfd_python.advanced.euler import solve
    from cfd_python.advanced.grid import LineGrid
    from cfd_python.advanced.riemann import sample

    grid = LineGrid(240, -0.5, 0.5)
    x = grid.centers
    initial = conserved(np.where(x < 0, 1, 0.125), np.zeros_like(x), np.where(x < 0, 1, 0.1))
    duration = 0.16
    result = solve(grid, initial, duration, method=method).values
    exact = sample((1, 0, 1), (0.125, 0, 0.1), x / duration)
    density, _, pressure = primitive(result)
    assert np.mean(np.abs(density - exact[0])) < 0.019
    assert np.min(pressure) > 0
    change = (result - initial).sum(axis=1) * grid.dx
    np.testing.assert_allclose(change, [0, duration * 0.9, 0], atol=2e-8)


def test_conserved_energy_uses_floating_point_for_integer_primitives():
    state = conserved(np.array([8]), np.array([2_000_000_000]), np.array([2]))
    assert state[2, 0] == pytest.approx(1.6e19)
