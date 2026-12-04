"""The llqm command line: argument checks and the experiment specification it builds.

These tests run no jobs, so they need no simulator or IBM packages.
"""

from pathlib import Path

import pytest

from llqm.interface import TECHNIQUE_PRESETS, TECHNIQUES, _parser, _programs, _resolve_backends, build_spec, main

ROOT = Path(__file__).resolve().parents[1]
VQE_N4 = ROOT / "qem_profiler" / "experiments" / "vqe_n4.qasm"


def _spec(*argv: str) -> dict:
    args = _parser().parse_args(argv)
    return build_spec(args, _programs(args))


def _rejected(capsys, *argv: str) -> str:
    with pytest.raises(SystemExit) as raised:
        main(list(argv))
    assert raised.value.code == 2
    return capsys.readouterr().err


def test_every_technique_has_a_preset():
    assert set(TECHNIQUES) == set(TECHNIQUE_PRESETS)


def test_run_simulates_on_the_fake_snapshot_of_the_named_backend():
    spec = _spec("run", str(VQE_N4), "--technique", "zne", "--backend-name", "ibm_fez")
    assert spec["runtime"]["backends"][2] == {"id": "fake_fez", "kind": "aer", "device": "fake_fez"}
    assert spec["workloads"] == [{"qasm": str(VQE_N4), "mirror": True}]
    (run,) = spec["runs"]
    assert (run["label"], run["technique"], run["backend"]) == ("zne@fake_fez", "zne", "fake_fez")
    assert run["options"]["shots"] == 4096 and run["options"]["optimization_level"] == 0
    assert spec["repetitions"] == 1 and "telemetry" not in spec


def test_real_runs_name_the_qpu_and_the_key_file_but_never_the_key(tmp_path):
    key_file = tmp_path / "apikey.json"
    spec = _spec("run", str(VQE_N4), "--technique", "pec-ibm", "--backend-name", "ibm_fez", "--real",
                 "--api-file", str(key_file), "--api-key", "lab")
    assert spec["runtime"]["backends"][2] == {"id": "ibm_fez", "kind": "ibm", "backend_name": "ibm_fez",
                                              "token_file": str(key_file), "token_name": "lab"}


def test_batch_runs_every_technique_on_every_backend():
    spec = _spec("batch", str(VQE_N4), "--technique", "pna", "pec-optimized", "--backend-name", "ibm_fez",
                 "ibm_kingston", "--repetitions", "3", "--optimization", "--profile")
    assert [r["label"] for r in spec["runs"]] == [
        "pna@fake_fez", "pec-optimized@fake_fez", "pna@fake_kingston", "pec-optimized@fake_kingston"]
    assert all(r["options"]["optimization_level"] == 3 for r in spec["runs"])
    assert spec["repetitions"] == 3
    assert spec["telemetry"] == {"enabled": True, "interval_s": 1.0, "perf": True}


def test_batch_reads_programs_from_a_directory_and_a_path_file(tmp_path):
    (tmp_path / "nested").mkdir()
    for name in ("a.qasm", "nested/b.qasm"):
        (tmp_path / name).write_text(VQE_N4.read_text())
    listing = tmp_path / "programs.txt"
    listing.write_text("a.qasm\nmissing.qasm\n\nnested/b.qasm\n")
    args = _parser().parse_args(["batch", "--qasm-path", str(tmp_path / "nested"), "--path-file", str(listing),
                                 "--technique", "unmitigated"])
    # nested/b.qasm is found twice (directory and path file) but run once.
    assert _programs(args) == [tmp_path / "nested" / "b.qasm", tmp_path / "a.qasm"]


@pytest.mark.parametrize("technique", ["measurement-mitigated", "zne-ibm", "pec-ibm"])
def test_ibm_runtime_mitigation_needs_real_hardware(capsys, technique):
    assert "--real" in _rejected(capsys, "run", str(VQE_N4), "--technique", technique, "--backend-name", "ibm_fez")


@pytest.mark.parametrize("technique", ["zne", "zne-optimized"])
def test_optimization_is_rejected_with_zne(capsys, technique):
    error = _rejected(capsys, "batch", str(VQE_N4), "--technique", "pec", technique, "--optimization")
    assert "--optimization cannot be used with" in error


def test_real_runs_need_an_existing_key_file(capsys, tmp_path):
    error = _rejected(capsys, "run", str(VQE_N4), "--technique", "unmitigated", "--backend-name", "ibm_fez",
                      "--real", "--api-file", str(tmp_path / "absent.json"))
    assert "API key file" in error


def test_bad_program_lists_are_rejected(capsys, tmp_path):
    assert "at least one program" in _rejected(capsys, "batch", "--technique", "pec")
    assert "not found" in _rejected(capsys, "batch", str(tmp_path / "x.qasm"), "--technique", "pec")
    for directory in ("one", "two"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "same.qasm").write_text(VQE_N4.read_text())
    error = _rejected(capsys, "batch", str(tmp_path / "one" / "same.qasm"), str(tmp_path / "two" / "same.qasm"),
                      "--technique", "pec")
    assert "would overwrite" in error


@pytest.fixture
def snapshots(monkeypatch):
    """Pretend the installed qiskit-ibm-runtime has fake snapshots of fez and marrakesh only."""
    monkeypatch.setattr("llqm.backends.ibm.aer.fake_device_names", lambda: ["fake_fez", "fake_marrakesh"])


@pytest.mark.parametrize("name", ["ibm_kingston", "fake_fez"])
def test_named_backends_without_a_fake_snapshot_are_rejected(capsys, snapshots, name):
    error = _rejected(capsys, "run", str(VQE_N4), "--technique", "unmitigated", "--backend-name", name)
    assert f"no fake snapshot simulates {name}" in error and "ibm_fez, ibm_marrakesh" in error
    error = _rejected(capsys, "batch", str(VQE_N4), "--technique", "unmitigated", "--backend-name", "ibm_fez", name)
    assert f"no fake snapshot simulates {name}" in error


def test_default_backends_without_a_fake_snapshot_are_skipped(caplog, snapshots):
    args = _parser().parse_args(["batch", str(VQE_N4), "--technique", "unmitigated"])
    assert _resolve_backends(_parser(), args) == ["ibm_fez", "ibm_marrakesh"]
    assert "ibm_kingston" in caplog.text


def test_real_backends_are_not_checked_against_fake_snapshots(snapshots, tmp_path):
    args = _parser().parse_args(["run", str(VQE_N4), "--technique", "unmitigated", "--backend-name",
                                 "ibm_kingston", "--real", "--api-file", str(tmp_path / "key.json")])
    assert _resolve_backends(_parser(), args) == ["ibm_kingston"]


def test_repetitions_must_be_positive(capsys):
    assert "must be positive" in _rejected(capsys, "batch", str(VQE_N4), "--technique", "pec", "--repetitions", "0")
