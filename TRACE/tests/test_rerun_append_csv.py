"""Regression tests: rerun-failed "Append to existing CSV" kept only the new rows.

Background:

Since v0.2.30 every run names its CSV after its own ``run_<stamp>`` folder. A
rerun of the failed images is a fresh run with a fresh folder, so its CSV got a
new name; the in-place merge in ``trace_folder`` only fires when the CSV being
written already exists, so nothing was folded in. The user chose "Append" and
got a CSV holding just the rerun's rows.

The invariants:

- the GUI resolves "Append" to the previous run's actual CSV file;
- naming that same file as ``append_from_csv`` merges in place, whatever the
  skip set is;
- a run that writes no CSV at all leaves the existing CSV where it was.
"""

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    _ROOT,
    _ROOT / "HingeChopper",
    _ROOT / "modelTOjson",
    _ROOT / "identifyFeatures",
    _ROOT / "wingRotator",
    _ROOT / "measurementMaker",
    _ROOT / "scaleEstimator",
    _ROOT / "LandmarkLocator",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from TRACE.pipeline import _finish_csv_append, _stage_csv_append_source  # noqa: E402


def _write(path: Path, specimens: list[str], value: str = "1") -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=["specimen", "length"])
        writer.writeheader()
        for name in specimens:
            writer.writerow({"specimen": name, "length": value})


def _read(path: Path) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return {row["specimen"]: row["length"] for row in csv.DictReader(fh)}


def _rerun(csv_path: Path, new_specimens: list[str], *, merging_slice: bool) -> None:
    """What trace_folder's CSV block does on a rerun-append launch."""
    staged = _stage_csv_append_source(
        csv_path, merging_slice=merging_slice, append_from_csv=csv_path, csv_filename_override=None
    )
    if new_specimens:
        _write(csv_path, new_specimens, value="2")
    _finish_csv_append(csv_path, staged)


def test_rerun_append_keeps_old_rows(tmp_path):
    csv_path = tmp_path / "measurements_run_A.csv"
    _write(csv_path, ["wing1", "wing2"])
    _rerun(csv_path, ["wing3"], merging_slice=True)
    assert _read(csv_path) == {"wing1": "1", "wing2": "1", "wing3": "2"}
    assert not csv_path.with_suffix(".csv.append_source").exists()


def test_rerun_append_merges_even_with_empty_skip_set(tmp_path):
    """Every listed image failed first time round, yet the CSV has rows to keep."""
    csv_path = tmp_path / "measurements_run_A.csv"
    _write(csv_path, ["wing1"])
    _rerun(csv_path, ["wing2"], merging_slice=False)
    assert _read(csv_path) == {"wing1": "1", "wing2": "2"}


def test_rerun_row_replaces_stale_row_for_same_specimen(tmp_path):
    csv_path = tmp_path / "measurements_run_A.csv"
    _write(csv_path, ["wing1", "wing2"])
    _rerun(csv_path, ["wing2"], merging_slice=True)
    assert _read(csv_path) == {"wing1": "1", "wing2": "2"}


def test_rerun_that_writes_nothing_leaves_csv_in_place(tmp_path):
    csv_path = tmp_path / "measurements_run_A.csv"
    _write(csv_path, ["wing1", "wing2"])
    _rerun(csv_path, [], merging_slice=True)
    assert _read(csv_path) == {"wing1": "1", "wing2": "1"}
    assert not csv_path.with_suffix(".csv.append_source").exists()


def test_cross_file_append_still_combines(tmp_path):
    """The output-folder "Append to this CSV" flow: old file folds into the new name."""
    old = tmp_path / "measurements_run_A.csv"
    new = tmp_path / "measurements_run_A_run_B.csv"
    _write(old, ["wing1"])
    staged = _stage_csv_append_source(new, merging_slice=False, append_from_csv=old, csv_filename_override=None)
    _write(new, ["wing2"], value="2")
    _finish_csv_append(new, staged)
    assert _read(new) == {"wing1": "1", "wing2": "2"}
    assert not old.exists()


def test_new_csv_override_touches_nothing(tmp_path):
    csv_path = tmp_path / "measurements_run_A.csv"
    _write(csv_path, ["wing1"])
    staged = _stage_csv_append_source(
        tmp_path / "measurements_rerun_X.csv",
        merging_slice=True,
        append_from_csv=None,
        csv_filename_override="measurements_rerun_X.csv",
    )
    assert staged is None
    assert _read(csv_path) == {"wing1": "1"}


def _target(out_dir: Path, *, last_name=None, run_folder=None):
    from TRACE.gui import TraceWindow

    stub = SimpleNamespace(
        output_edit=SimpleNamespace(text=lambda: str(out_dir)),
        _last_run_csv_name=last_name,
        _run_folder=run_folder,
    )
    return TraceWindow._rerun_append_target(stub)


def test_append_target_is_last_runs_csv_in_session(tmp_path):
    """After a run finishes _run_folder is None — the remembered name must carry it."""
    _write(tmp_path / "measurements_run_A.csv", ["wing1"])
    _write(tmp_path / "measurements_run_OLD.csv", ["other"])
    found = _target(tmp_path, last_name="measurements_run_A.csv")
    assert found == tmp_path / "measurements_run_A.csv"


def test_append_target_after_restart_uses_run_folder(tmp_path):
    _write(tmp_path / "measurements_run_Z_run_A.csv", ["wing1"])
    assert _target(tmp_path, run_folder=tmp_path / "run_A") == tmp_path / "measurements_run_Z_run_A.csv"


def test_append_target_none_when_no_csv(tmp_path):
    assert _target(tmp_path, last_name="measurements_run_A.csv") is None
