import numpy as np
import pytest

from cfd_python.advanced import shallow


def test_shallow_flux_includes_hydrostatic_pressure_and_handles_dry_bed():
    state = shallow.conservative([1, 0, 2], [2, 4, 0])
    h, u = shallow.primitive(state)
    np.testing.assert_array_equal(h, [1, 0, 2])
    np.testing.assert_array_equal(u, [2, 0, 0])
    np.testing.assert_array_equal(shallow.physical_flux(state, gravity=2), [[2, 0, 0], [5, 0, 4]])


def test_shallow_state_rejects_negative_depth_and_dry_discharge():
    with pytest.raises(ValueError, match="nonnegative"):
        shallow.primitive([-1, 0])
    with pytest.raises(ValueError, match="zero discharge"):
        shallow.primitive([0, 1])


def test_wet_dry_flux_obeys_reflection_and_all_dry_flux_is_zero():
    water = shallow.conservative(1.0, 0.4)
    dry = shallow.conservative(0.0, 0.0)
    forward = shallow.interface_flux(water, dry, gravity=1)
    reverse = shallow.interface_flux(dry, water * [1, -1], gravity=1)
    assert forward[0] > 0
    np.testing.assert_allclose(reverse, forward * [-1, 1])
    np.testing.assert_array_equal(shallow.interface_flux(dry, dry), 0)


def test_dam_break_wets_dry_cells_and_balances_mass_in_sealed_tank():
    from cfd_python.advanced.grid import LineGrid

    grid = LineGrid(220, -1, 1)
    depth = np.where(grid.centers < 0, 1.0, 0)
    state = shallow.conservative(depth, 0)
    result = shallow.solve(grid, state, 0.2, gravity=1).values
    h, _ = shallow.primitive(result)
    assert h.min() >= 0
    assert h[(grid.centers > 0) & (grid.centers < 0.23)].min() > 0.02
    assert grid.dx * h.sum() == pytest.approx(grid.dx * depth.sum(), abs=2e-14)


def test_hydrostatic_reconstruction_preserves_a_lake_at_rest_with_dry_island():
    from cfd_python.advanced.grid import LineGrid

    grid = LineGrid(90)
    bed = np.where(grid.centers > 0.7, 0.9, 0.3 * np.sin(2 * np.pi * grid.centers))
    initial = shallow.conservative(np.maximum(0.6 - bed, 0), 0)
    result = shallow.solve(grid, initial, 0.4, gravity=1, bed=bed).values
    np.testing.assert_allclose(result, initial, atol=2e-14)


def test_constant_bed_reduces_to_flat_channel_discretization():
    from cfd_python.advanced.grid import LineGrid

    grid = LineGrid(40)
    state = shallow.conservative(1 + 0.15 * np.cos(2 * np.pi * grid.centers), 0.2)
    flat = shallow.solve(grid, state, 0.15, boundary="periodic").values
    lifted = shallow.solve(grid, state, 0.15, boundary="periodic", bed=np.full(grid.cells, 3.0)).values
    np.testing.assert_allclose(flat, lifted, atol=1e-14)


def test_ritter_profile_resolves_the_fan_head_and_wet_front():
    h, u = shallow.dry_dam_reference([-2, -1, 0, 1, 2, 3], 1, gravity=1)
    np.testing.assert_allclose(h, [1, 1, 4 / 9, 1 / 9, 0, 0])
    np.testing.assert_allclose(u, [0, 0, 2 / 3, 4 / 3, 0, 0])


def test_dry_dam_height_converges_towards_analytical_solution():
    from cfd_python.advanced.grid import LineGrid

    def error(n):
        grid = LineGrid(n, -1, 1)
        depth = np.where(grid.centers < 0, 1.0, 0)
        state = shallow.conservative(depth, 0)
        h = shallow.solve(grid, state, 0.2, gravity=1).values[0]
        exact = shallow.dry_dam_reference(grid.centers, 0.2, gravity=1)[0]
        return np.mean(np.abs(h - exact))

    assert error(240) < 0.7 * error(120)
