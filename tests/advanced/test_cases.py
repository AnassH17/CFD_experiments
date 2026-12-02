import numpy as np
import pytest

from cfd_python.advanced.cases import CASES


@pytest.mark.parametrize("name", CASES)
def test_all_advanced_cases_produce_finite_plot_data_and_metrics(name):
    _, model = CASES[name]
    case = model(21)
    shape = (case.x.size,) if case.y is None else (case.y.size, case.x.size)
    used = {name for _, names in case.panels for name in names}
    assert used == set(case.fields)
    assert all(field.shape == shape and np.isfinite(field).all() for field in case.fields.values())
    assert all(np.isfinite(value) for value in case.metrics.values())


def test_advanced_case_metrics_check_key_physical_invariants():
    _, burgers = CASES["burgers-shock"]
    _, lake = CASES["lake-at-rest"]
    _, vortices = CASES["periodic-vortices"]
    assert abs(burgers(45).metrics["mass_budget_error"]) < 1e-14
    assert lake(45).metrics["max_discharge"] < 1e-13
    assert abs(vortices(45).metrics["energy_change"]) < 1e-7
