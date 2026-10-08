import numpy as np
import pytest

from cfd_python import transport


@pytest.mark.parametrize("speed", [0.8, -0.8])
def test_advection_follows_exact_translation_and_conserves_mean(speed):
    n = 160
    x = np.arange(n) / n
    initial = 1 + np.sin(2 * np.pi * x)
    result = transport.advection_1d(initial, 1 / n, 0.2, speed)
    exact = 1 + np.sin(2 * np.pi * (x - 0.2 * speed))
    assert np.max(np.abs(result - exact)) < 0.015
    assert result.mean() == pytest.approx(initial.mean(), abs=1e-14)
    assert np.array_equal(initial, 1 + np.sin(2 * np.pi * x))


def test_advection_with_cfl_one_moves_a_cell_without_smearing():
    initial = np.array([3, 0, 1, 0])
    result = transport.advection_1d(initial, 0.25, 0.25, cfl=1)
    np.testing.assert_array_equal(result, np.roll(initial, 1))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dx": 0}, "dx"),
        ({"duration": -0.2}, "duration"),
        ({"speed": np.inf}, "speed"),
        ({"cfl": 0}, "cfl"),
    ],
)
def test_advection_validates_parameters(kwargs, message):
    parameters = {"dx": 0.25, "duration": 0.1} | kwargs
    with pytest.raises(ValueError, match=message):
        transport.advection_1d([1, 2, 1, 0], **parameters)


def test_zero_duration_returns_an_independent_copy():
    initial = np.arange(5, dtype=float)
    result = transport.advection_1d(initial, 0.25, 0)
    np.testing.assert_array_equal(result, initial)
    assert not np.shares_memory(result, initial)
