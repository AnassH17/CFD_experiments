import numpy as np
import pytest

from cfd_python.advanced import spectral


def test_spectral_derivatives_resolve_both_axes_of_odd_rectangular_grid():
    box = spectral.PeriodicBox(17, 15, lx=3, ly=2)
    x, y = box.coordinates
    phase = 4 * np.pi * x[None, :] / box.lx + 2 * np.pi * y[:, None] / box.ly
    qx, qy = spectral.derivatives(box, np.sin(phase))
    np.testing.assert_allclose(qx, 4 * np.pi / box.lx * np.cos(phase), atol=2e-14)
    np.testing.assert_allclose(qy, 2 * np.pi / box.ly * np.cos(phase), atol=2e-14)
    assert x[-1] < box.lx and y[-1] < box.ly


def test_streamfunction_velocity_recovers_curl_and_removes_divergence():
    box = spectral.PeriodicBox(32, 24)
    x, y = box.coordinates
    w = np.sin(x) * np.sin(y[:, None]) + 0.3 * np.cos(2 * x + y[:, None])
    u, v = spectral.velocity_from_vorticity(box, w)
    ux, uy = spectral.derivatives(box, u)
    vx, vy = spectral.derivatives(box, v)
    np.testing.assert_allclose(vx - uy, w, atol=1e-14)
    np.testing.assert_allclose(ux + vy, 0, atol=1e-14)
    assert u.mean() == pytest.approx(0, abs=1e-15)


def test_periodic_streamfunction_requires_zero_mean_vorticity():
    box = spectral.PeriodicBox(8, 8)
    with pytest.raises(ValueError, match="zero mean"):
        spectral.velocity_from_vorticity(box, np.ones(box.shape))


def test_dealiasing_excludes_modes_that_fold_back_onto_retained_modes():
    box = spectral.PeriodicBox(12, 14)
    keep = spectral.dealias_mask(box)
    assert keep[4, 3] and keep[-4, -3]
    assert not keep[0, 4]
    assert not keep[-5, 0]
    assert not keep[0, box.nx // 2]
