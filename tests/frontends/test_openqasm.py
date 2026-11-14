"""OpenQASM conversion into applications without altering the program."""

from pathlib import Path
import time

import pytest

from llqm.core import Constraints, Hints
from llqm.frontends.openqasm import OpenQASMFrontend

ROOT = Path(__file__).resolve().parents[2]
VQE_N4 = ROOT / "qem_profiler" / "experiments" / "vqe_n4.qasm"


def test_file_input_keeps_the_circuit_and_records_its_source():
    # The commented-out measurements stay absent: the frontend does not add
    # measurements or otherwise prepare the circuit for execution.
    hints, constraints = Hints(techniques=("unmitigated",)), Constraints(shot_budget=10)
    app = OpenQASMFrontend().convert(VQE_N4, hints=hints, constraints=constraints)
    assert (app.source_format, app.name, app.program.name) == ("openqasm2", "vqe_n4.qasm", "vqe_n4.qasm")
    assert app.program.num_qubits == 4 and app.program.num_clbits == 0
    assert dict(app.program.count_ops()) == {"rz": 48, "sx": 32, "cx": 9}
    assert app.metadata == {"source_path": str(VQE_N4)}
    assert (app.hints, app.constraints, app.observables) == (hints, constraints, ())


def test_text_input_and_leading_comments_are_accepted():
    app = OpenQASMFrontend().convert('// header\nOPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\n',
                                     name="bell-half")
    assert (app.source_format, app.name, app.program.num_qubits) == ("openqasm2", "bell-half", 2)
    assert "source_path" not in app.metadata


@pytest.mark.parametrize("source, error, match", [
    ("qreg q[1];", FileNotFoundError, "not found"),
    ("OPENQASM 4.0; qubit q;", ValueError, "unsupported OpenQASM version"),
    ('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nfoo q[0];\n', ValueError, "OpenQASM 2 import failed"),
    (3, TypeError, "OpenQASM text or a file path"),
])
def test_invalid_inputs_are_rejected_rather_than_approximated(source, error, match):
    with pytest.raises(error, match=match):
        OpenQASMFrontend().convert(source)


def test_block_and_line_comments_may_precede_the_version():
    # The scan finds the version past any comments; OpenQASM 2 itself only
    # has line comments, so an unsupported version shows the header was read.
    with pytest.raises(ValueError, match="unsupported OpenQASM version: 4"):
        OpenQASMFrontend().convert("/* a */ // b\n/* multi\nline */\nOPENQASM 4.0;\n")


@pytest.mark.parametrize("text", [
    "/* OPENQASM 2.0;",                 # Unterminated comment.
    "// OPENQASM 2.0;",                 # Commented-out version.
    "/* */ " * 20000 + "OPENQASM x;",   # Many comments before a bad header.
])
def test_malformed_headers_are_rejected_in_linear_time(text):
    # Many comments before a bad header once made a backtracking regex take
    # exponential time; the scan is now linear.
    started = time.perf_counter()
    with pytest.raises(ValueError, match="OPENQASM <version>"):
        OpenQASMFrontend().convert(text)
    assert time.perf_counter() - started < 1


def test_file_inputs_may_include_files_next_to_them(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "custom.inc").write_text("gate twice a { h a; h a; }\n")
    program = source / "prog.qasm"
    program.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\ninclude "custom.inc";\nqreg q[1];\ntwice q[0];\n')
    monkeypatch.chdir(tmp_path)  # Not the file's directory.
    assert dict(OpenQASMFrontend().convert(program).program.count_ops()) == {"twice": 1}
    # Text has no directory of its own, so only the working directory is searched.
    with pytest.raises(ValueError, match="unable to find 'custom.inc'"):
        OpenQASMFrontend().convert(program.read_text())


def test_missing_version_statement_is_rejected(tmp_path):
    path = tmp_path / "bare.qasm"
    path.write_text("qreg q[1];\n")
    with pytest.raises(ValueError, match="OPENQASM <version>"):
        OpenQASMFrontend().convert(path)


def test_openqasm3_text_is_parsed_when_the_importer_is_installed():
    pytest.importorskip("qiskit_qasm3_import")
    app = OpenQASMFrontend().convert('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];\n')
    assert (app.source_format, app.program.num_qubits, app.program.num_clbits) == ("openqasm3", 2, 0)
