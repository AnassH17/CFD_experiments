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
