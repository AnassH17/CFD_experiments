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
