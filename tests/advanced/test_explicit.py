import numpy as np
import pytest

from cfd_python.advanced.explicit import forward_euler, integrate, ssp_rk2, ssp_rk3


@pytest.mark.parametrize(("method", "order"), [(forward_euler, 1), (ssp_rk2, 2), (ssp_rk3, 3)])
def test_explicit_integrators_recover_their_temporal_order(method, order):
    def error(dt):
        result = integrate([1.0], 1, dt, lambda q: 1, lambda q: -q, method)
        return abs(result.values[0] - np.exp(-1))

    assert np.log2(error(0.05) / error(0.025)) == pytest.approx(order, abs=0.07)


def test_integrator_reaches_requested_time_and_handles_rest():
    initial = np.array([1.0])
    result = integrate(initial, 0.3, 0.8, lambda q: 0, lambda q: np.zeros_like(q), ssp_rk2)
    assert result.time == 0.3
    assert result.steps == 1
    assert result.values[0] == 1
    assert not np.shares_memory(result.values, initial)
