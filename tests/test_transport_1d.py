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


def test_diffusion_damps_a_fourier_mode_at_the_expected_rate():
    n = 120
    x = np.arange(n) / n
    diffusivity, duration = 0.02, 0.3
    initial = 2 + np.sin(2 * np.pi * x)
    result = transport.diffusion_1d(initial, 1 / n, duration, diffusivity)
    exact = 2 + np.exp(-diffusivity * (2 * np.pi)**2 * duration) * np.sin(2 * np.pi * x)
    np.testing.assert_allclose(result, exact, atol=1e-4)
    assert result.mean() == pytest.approx(2)


def test_diffusion_refines_at_second_order_with_a_diffusive_time_step():
    def error(n):
        x = np.arange(n) / n
        initial = np.sin(2 * np.pi * x)
        result = transport.diffusion_1d(initial, 1 / n, 0.1, 0.05)
        exact = initial * np.exp(-0.05 * (2 * np.pi)**2 * 0.1)
        return np.linalg.norm(result - exact) / np.sqrt(n)

    assert error(20) / error(40) > 3.8


@pytest.mark.parametrize("viscosity", [0.0, 0.01])
def test_burgers_conserves_mean_and_does_not_create_new_extrema(viscosity):
    initial = np.where(np.arange(100) < 25, 1.0, -0.2)
    result = transport.burgers_1d(initial, 0.01, 0.2, viscosity)
    assert result.mean() == pytest.approx(initial.mean(), abs=1e-14)
    assert result.min() >= initial.min() - 1e-12
    assert result.max() <= initial.max() + 1e-12


def test_inviscid_burgers_propagates_a_jump_at_rankine_hugoniot_speed():
    n = 600
    x = np.arange(n) / n
    initial = np.where((x > 0.2) & (x < 0.5), 1.0, 0.0)
    duration = 0.2
    result = transport.burgers_1d(initial, 1 / n, duration)
    descending_front = x[np.flatnonzero((x > 0.5) & (result < 0.5))[0]]
    assert descending_front == pytest.approx(0.5 + duration / 2, abs=0.006)
