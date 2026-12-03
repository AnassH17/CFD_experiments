import numpy as np
import pytest

from cfd_python.flow import cavity_flow, channel_flow, poiseuille_profile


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


def test_channel_approaches_the_steady_poiseuille_profile():
    flow = channel_flow(nx=8, ny=24, duration=10, viscosity=0.1, force=0.2)
    _, y = flow.grid.centers
    u, v = flow.grid.cell_velocity(flow.u, flow.v)
    exact = poiseuille_profile(y, flow.grid.ly, viscosity=0.1, force=0.2)
    np.testing.assert_allclose(u, np.broadcast_to(exact[:, None], u.shape), atol=5e-4)
    np.testing.assert_allclose(v, 0, atol=1e-13)
    np.testing.assert_allclose(flow.pressure, 0, atol=1e-13)


def test_channel_handles_signed_forcing_and_zero_duration():
    forward = channel_flow(nx=6, ny=6, duration=0.1, force=0.2)
    reverse = channel_flow(nx=6, ny=6, duration=0.1, force=-0.2)
    np.testing.assert_allclose(reverse.u, -forward.u, atol=1e-14)
    rest = channel_flow(nx=6, ny=6, duration=0)
    assert rest.steps == 0
    np.testing.assert_array_equal(rest.u, 0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"nx": 2}, "nx"),
        ({"viscosity": 0}, "viscosity"),
        ({"duration": -0.1}, "duration"),
        ({"force": np.inf}, "forcing"),
        ({"cfl": 1.1}, "cfl"),
    ],
)
def test_flow_rejects_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        channel_flow(**kwargs)


def test_flow_end_time_does_not_require_a_roundoff_sized_pressure_step():
    n, viscosity, steps = 8, 0.1, 21
    stable_step = 0.8 / (3 * viscosity * (n**2 + n**2))
    duration = stable_step * steps
    flow = cavity_flow(nx=n, ny=n, duration=duration, viscosity=viscosity, lid_speed=0)
    assert flow.steps == steps
    assert flow.time == duration
