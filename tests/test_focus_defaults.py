"""Scripted and command-line focus defaults are the app's.

The app's Focus page starts on extended depth of field (``edf``) with the
``ensemble`` metric. ``focus.pipeline.Options``, ``mycomorph-focus process``
and ``focus.pick_best_slice`` used to default to whole-field focus scored by
``vollath_f4``, so a script that left the options out focused differently
from the app. These tests keep all four in step, and check that a run that
leaves the options out really writes EDF images.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile
from scipy.ndimage import gaussian_filter

from mycomorph.core.api import FocusOpts
from mycomorph.core.focus import focus
from mycomorph.core.focus.pipeline import DEFAULT_FOCUS_MODE, Options, process_sample

APP_MODE = "edf"
APP_METRIC = "ensemble"
N_Z = 6
LEFT_SHARP_Z, RIGHT_SHARP_Z = 1, 4


def _split_focus_stack() -> np.ndarray:
    """(Z, Y, X) stack whose left half is sharpest at Z=1 and right half at Z=4.

    No single plane is sharp everywhere, so EDF output differs from every
    plane and the two modes can be told apart.
    """
    rng = np.random.default_rng(11)
    blocks = rng.integers(0, 2, size=(16, 16)).astype(np.float64)
    sharp = 500.0 + 3000.0 * np.kron(blocks, np.ones((4, 4)))
    left = np.zeros(sharp.shape, dtype=bool)
    left[:, : sharp.shape[1] // 2] = True
    planes = []
    for z in range(N_Z):
        lo = gaussian_filter(sharp, sigma=1.5 * abs(z - LEFT_SHARP_Z))
        hi = gaussian_filter(sharp, sigma=1.5 * abs(z - RIGHT_SHARP_Z))
        planes.append(np.where(left, lo, hi))
    return np.stack(planes).astype(np.uint16)


def _write_zcyx_tiff(path: Path, phase: np.ndarray) -> Path:
    fluor = np.random.default_rng(1).integers(0, 500, size=phase.shape, dtype=np.uint16)
    tifffile.imwrite(
        str(path), np.stack([phase, fluor], axis=1), imagej=True, metadata={"axes": "ZCYX"}
    )
    return path


def _edf(stack: np.ndarray) -> np.ndarray:
    return focus.assemble_edf_plane(stack, focus.pick_per_pixel_z(stack))


def test_the_test_stack_tells_the_modes_apart():
    stack = _split_focus_stack()
    edf = _edf(stack)
    assert not any(np.array_equal(edf, plane) for plane in stack)


# ───────────────────────────────────────────────────────────── the defaults


def test_python_defaults_are_the_apps():
    assert focus.DEFAULT_METRIC == APP_METRIC
    assert DEFAULT_FOCUS_MODE == APP_MODE

    assert (FocusOpts().mode, FocusOpts().metric) == (APP_MODE, APP_METRIC)
    assert (Options().focus_mode, Options().metric) == (APP_MODE, APP_METRIC)


def test_the_focus_page_starts_on_the_python_defaults(qtbot):
    pytest.importorskip("PyQt6")
    from mycomorph.gui.panels.stage_panels import FocusPanel

    panel = FocusPanel()
    qtbot.addWidget(panel)
    opts = panel.opts()
    assert (opts.mode, opts.metric) == (FocusOpts().mode, FocusOpts().metric)


def test_command_line_defaults_are_the_apps():
    import typer

    from mycomorph.core.focus.cli import app

    process = typer.main.get_command(app).commands["process"]
    defaults = {p.name: p.default for p in process.params}
    assert defaults["focus_mode"] == APP_MODE
    assert defaults["metric"] == APP_METRIC


def test_pick_best_slice_defaults_to_the_ensemble():
    scores = {
        "vollath_f4": np.array([0.0, 1.0, 0.0]),
        "ensemble": np.array([1.0, 0.0, 0.0]),
    }
    assert focus.pick_best_slice(scores) == 0
    assert focus.pick_best_slice(scores, metric="vollath_f4") == 1


# ───────────────────────────────────────────────────────────── what a default run writes


def test_options_left_out_give_edf_output(tmp_path: Path):
    stack = _split_focus_stack()
    src = _write_zcyx_tiff(tmp_path / "stack.tif", stack)

    result = process_sample([src], "S", out_dir=tmp_path / "out", opts=Options(phase_channel=0))

    written = tifffile.imread(str(result.well_results[0].output_path))
    np.testing.assert_array_equal(written[0], _edf(stack))


def test_command_line_with_no_focus_flags_writes_edf(tmp_path: Path):
    from typer.testing import CliRunner

    from mycomorph.core.focus.cli import app

    stack = _split_focus_stack()
    src = _write_zcyx_tiff(tmp_path / "stack.tif", stack)

    result = CliRunner().invoke(
        app, ["process", str(src), "--phase-channel", "0", "--no-archive"]
    )
    assert result.exit_code == 0, result.output
    assert "EDF, mean Z=" in result.output

    (out,) = sorted(tmp_path.rglob("*_focus.tif"))
    written = tifffile.imread(str(out))
    np.testing.assert_array_equal(written[0], _edf(stack))
    assert src.exists(), "--no-archive must leave the source in place"


def test_command_line_can_still_ask_for_the_old_defaults(tmp_path: Path):
    from typer.testing import CliRunner

    from mycomorph.core.focus.cli import app

    stack = _split_focus_stack()
    src = _write_zcyx_tiff(tmp_path / "stack.tif", stack)
    scores = focus.score_stack(stack)
    expected_z = focus.pick_best_slice(scores, metric="vollath_f4")

    result = CliRunner().invoke(
        app,
        ["process", str(src), "--phase-channel", "0", "--no-archive",
         "--focus-mode", "whole", "--metric", "vollath_f4"],
    )
    assert result.exit_code == 0, result.output
    assert f"chose Z={expected_z}" in result.output

    (out,) = sorted(tmp_path.rglob("*_focus.tif"))
    written = tifffile.imread(str(out))
    np.testing.assert_array_equal(written[0], stack[expected_z])
