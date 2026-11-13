import numpy as np
import pytest

from cfd_python.flow import cavity_flow


def test_cavity_lid_drives_recirculation_and_impermeable_walls():
    flow = cavity_flow(nx=24, ny=24, duration=2.0)
    u_center, v_center = flow.grid.cell_velocity(flow.u, flow.v)
    middle = flow.grid.nx // 2

    assert flow.time == pytest.approx(2)
    assert flow.steps > 1
    assert u_center[-1, middle] > 0.5
    assert u_center[flow.grid.ny // 3, middle] < -0.02
    assert v_center[-5, 3] > 0.03
    assert v_center[-5, -4] < -0.03
    np.testing.assert_array_equal(flow.u[:, [0, -1]], 0)
    np.testing.assert_array_equal(flow.v[[0, -1]], 0)
    assert np.max(np.abs(flow.grid.divergence(flow.u, flow.v))) < 1e-11


def test_cavity_reverses_as_a_reflection_when_lid_reverses():
    kwargs = {"nx": 12, "ny": 9, "duration": 0.2}
    right = cavity_flow(**kwargs)
    left = cavity_flow(**kwargs, lid_speed=-1)
    np.testing.assert_allclose(left.u, -right.u[:, ::-1], atol=1e-13)
    np.testing.assert_allclose(left.v, right.v[:, ::-1], atol=1e-13)


def test_cavity_with_stationary_walls_stays_at_rest():
    flow = cavity_flow(nx=6, ny=7, duration=0.1, lid_speed=0)
    np.testing.assert_array_equal(flow.u, 0)
    np.testing.assert_array_equal(flow.v, 0)
    np.testing.assert_array_equal(flow.pressure, 0)
