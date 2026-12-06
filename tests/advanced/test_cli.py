import json

import numpy as np
import pytest

from cfd_python.advanced.__main__ import main
from cfd_python.advanced.cases import CASES


def test_run_all_exports_reproducible_case_data(tmp_path):
    main(["run", "all", "--resolution", "16", "--out", str(tmp_path), "--no-plots"])
    assert {folder.name for folder in tmp_path.iterdir()} == set(CASES)
    folder = tmp_path / "sod-shock-tube"
    report = json.loads((folder / "metrics.json").read_text())
    assert report["resolution"] == 16
    with np.load(folder / "fields.npz") as arrays:
        error = np.mean(np.abs(arrays["HLL density"] - arrays["exact density"]))
    assert report["metrics"]["hll_density_l1_error"] == pytest.approx(error)
    assert not (folder / "solution.png").exists()


@pytest.mark.parametrize("case", ["sod-shock-tube", "taylor-green"])
def test_line_and_field_figures_work_in_headless_mode(case, tmp_path):
    main(["run", case, "--resolution", "12", "--out", str(tmp_path)])
    assert (tmp_path / case / "solution.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
