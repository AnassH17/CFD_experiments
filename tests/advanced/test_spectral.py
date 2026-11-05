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
