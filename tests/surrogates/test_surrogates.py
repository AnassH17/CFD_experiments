import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from cfd_python.__main__ import main
from cfd_python.surrogates import ak_vortex, pdebench, poseidon


def test_surrogate_list_exposes_three_workflows(capsys):
    main(["surrogate", "list"])
    lines = capsys.readouterr().out
    assert all(name in lines for name in ("pdebench-burgers", "ak-vortex", "poseidon-t"))


def test_fno_checkpoint_loads_and_runs_with_cpu_torch(tmp_path):
    torch = pytest.importorskip("torch")
    weights = {}
    widths = {"fc0": (1, 3), "fc1": (1, 1), "fc2": (1, 1)}
    for name, shape in widths.items():
        weights[f"{name}.weight"] = torch.zeros(shape)
        weights[f"{name}.bias"] = torch.zeros(shape[0])
    weights["fc2.bias"][0] = 0.125
    for layer in range(4):
        weights[f"conv{layer}.weights1"] = torch.zeros((1, 1, 2), dtype=torch.cfloat)
        weights[f"w{layer}.weight"] = torch.zeros((1, 1, 1))
        weights[f"w{layer}.bias"] = torch.zeros(1)

    path = tmp_path / "1D_Burgers_Sols_Nu1.0_FNO.pt"
    torch.save({"model_state_dict": weights}, path)
    main([
        "surrogate", "pdebench-burgers", "--checkpoint", str(path),
        "--resolution", "16", "--steps", "2", "--out", str(tmp_path), "--no-plots",
    ])
    folder, = (tmp_path / "pdebench-burgers").glob("run-*")
    with np.load(folder / "fields.npz") as data:
        assert data["prediction"].shape == (2, 16)
        np.testing.assert_array_equal(data["prediction"], 0.125)
        error = np.sqrt(np.mean((data["prediction"] - data["reference"])**2))
    report = json.loads((folder / "metrics.json").read_text())
    assert report["metrics"]["rollout_rmse"] == pytest.approx(error)
    assert report["metrics"]["history_steps"] == 2


def test_fourier_block_preserves_constant_mode_and_checks_grid_size():
    torch = pytest.importorskip("torch")
    constant = torch.full((1, 1, 8), 3.0)
    kernel = torch.ones((1, 1, 2), dtype=torch.cfloat)
    torch.testing.assert_close(pdebench._fourier_block(torch, constant, kernel), constant)
    with pytest.raises(ValueError, match="Grid is too small"):
        pdebench._fourier_block(torch, constant, torch.ones((1, 1, 6), dtype=torch.cfloat))


def test_pdebench_reference_reads_one_trajectory_and_spatial_stride(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "benchmark.h5"
    samples = np.arange(2 * 5 * 16).reshape(2, 5, 16)
    with h5py.File(path, "w") as data:
        data["tensor"] = samples
        data["x-coordinate"] = np.arange(16) / 16
        data["t-coordinate"] = np.arange(5) / 100
    x, time, values = pdebench._benchmark_trajectory(path, -1, 2, 3)
    np.testing.assert_array_equal(x, np.arange(0, 16, 2) / 16)
    np.testing.assert_array_equal(time, [0, 0.01, 0.02])
    np.testing.assert_array_equal(values, samples[-1, :3, ::2])


def test_ak_vortex_normalizes_points_and_exports_model_outputs(tmp_path, monkeypatch):
    x, points = ak_vortex.coordinates(8, 400, 0.25)
    np.testing.assert_allclose(points[0], [-0.875, -0.875, 1 / 3, 0.25])
    np.testing.assert_allclose(x, (np.arange(8) + 0.5) / 8)

    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(shape=[None, 4], name="points")],
        get_outputs=lambda: [SimpleNamespace(name="state")],
        run=Mock(return_value=[points[:, :3]]),
    )
    runtime = SimpleNamespace(InferenceSession=Mock(return_value=session))
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    checkpoint = tmp_path / "fixture.onnx"
    checkpoint.touch()
    main([
        "surrogate", "ak-vortex", "--checkpoint", str(checkpoint),
        "--resolution", "8", "--reynolds", "400", "--time-fraction", "0.25",
        "--out", str(tmp_path),
    ])
    assert runtime.InferenceSession.call_args.kwargs["providers"] == ["CPUExecutionProvider"]
    np.testing.assert_array_equal(session.run.call_args.args[1]["points"], points)
    folder, = (tmp_path / "ak-vortex").glob("run-*")
    assert (folder / "solution.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    with np.load(folder / "fields.npz") as data:
        np.testing.assert_array_equal(data["u"], points[:, 0].reshape(8, 8))
        np.testing.assert_array_equal(data["v"], points[:, 1].reshape(8, 8))


def test_poseidon_applies_upstream_normalization_and_exports_reference_error(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    constants = {
        "mean": torch.tensor([0.8, 0.0, 0.0, 0.0])[:, None, None],
        "std": torch.tensor([0.31, 0.391, 0.356, 0.185])[:, None, None],
    }

    def identity_model(*, pixel_values, time, return_dict):
        assert pixel_values.shape == (1, 4, 128, 128)
        assert time.tolist() == pytest.approx([0.1])
        assert pixel_values[0, 0, 0, 0] == pytest.approx(0.2 / 0.31)
        assert return_dict
        return SimpleNamespace(output=pixel_values)

    monkeypatch.setattr(poseidon, "_load_model", lambda path: (torch, identity_model, constants))
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    main(["surrogate", "poseidon-t", "--checkpoint", str(checkpoint), "--out", str(tmp_path), "--no-plots"])
    folder, = (tmp_path / "poseidon-t").glob("run-*")
    with np.load(folder / "fields.npz") as data:
        np.testing.assert_allclose(data["initial"], data["prediction"], atol=1e-7)
        assert data["reference"].shape == (4, 128, 128)
    report = json.loads((folder / "metrics.json").read_text())
    assert report["metrics"]["velocity_rmse"] > 0
