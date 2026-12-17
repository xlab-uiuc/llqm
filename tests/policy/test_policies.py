"""Built-in layout and placement policies, without executing any job."""

import pickle

import pytest
from qiskit import QuantumCircuit

from llqm.backends.base import QISKIT_SAMPLER, BackendDescription
from llqm.core import Hints
from llqm.core.artifact import CalibrationSnapshot
from llqm.core.layout import Layout, Layouts
from llqm.frontends.qiskit import QiskitFrontend
from llqm.policy.layout import BackendView, EspLayout, TranspilerLayout
from llqm.policy.placement import BestPlacement


def app(layouts=()):
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return QiskitFrontend().convert(qc, hints=Hints(techniques=("unmitigated",), backends=("q",), layouts=layouts))


def view(backend_id="q", calibrated=False):
    description = BackendDescription(backend_id=backend_id, provider="test", task_types=(QISKIT_SAMPLER,), num_qubits=5)
    snapshot = CalibrationSnapshot(backend_id=backend_id, data={"t1": 1}) if calibrated else None
    return BackendView(description, object() if calibrated else None, snapshot)


def layouts(backend_id, log_esp=None, *, candidates=True, choice: int | None = 0):
    metrics = {} if log_esp is None else {"log_esp": log_esp}
    found = [Layout(layout=[0, 1], optimization_level=1, seed_transpiler=0, accepted=True, metrics=metrics)]
    return Layouts(candidate_layouts=found if candidates else [], backend_id=backend_id, calibration_snapshot_id=None,
                   circuit_fingerprint="x", choice=choice if candidates else None)


def test_transpiler_layout_imposes_nothing_and_ignores_hints():
    backend = view(calibrated=True)
    result = TranspilerLayout().select(app(layouts=("esp_best",)), backend)
    assert result.candidate_layouts == [] and result.selected is None and result.usable
    assert backend.calibration is not None
    assert result.backend_id == "q" and result.calibration_snapshot_id == backend.calibration.snapshot_id
    assert TranspilerLayout().admission_problems(app(), view()) == ()
    assert TranspilerLayout().configuration == {"policy": "TranspilerLayout"}


def test_esp_layout_validates_settings_when_built():
    with pytest.raises(ValueError, match="unknown layout strategy 'esp'"):
        EspLayout("esp")
    with pytest.raises(ValueError, match="optimization_level"):
        EspLayout(optimization_level=4)
    with pytest.raises(TypeError):
        EspLayout(max_candidatez=2)  # pyright: ignore[reportCallIssue]  (a misspelled setting fails too)
    policy = EspLayout("esp_worst", max_candidates=2)
    assert policy.configuration == {"policy": "EspLayout", "strategy": "esp_worst", "optimization_level": 3,
                                    "seed_transpiler": 0, "max_coupling_error": 0.1, "max_candidates": 2,
                                    "max_log10_gamma": None}


def test_esp_layout_needs_calibration_and_is_picklable():
    policy = EspLayout()
    (problem,) = policy.admission_problems(app(), view())
    assert "needs calibration data; backend q reports none" in problem
    assert policy.admission_problems(app(), view(calibrated=True)) == ()
    # Policies travel into CPU tasks, which a process-isolated backend pickles.
    assert pickle.loads(pickle.dumps(policy)).configuration == policy.configuration
    pickle.dumps(view(calibrated=True))


def test_best_placement_ranks_by_log_esp_then_order():
    a, b, c = layouts("a", -2.0), layouts("b", -1.0), layouts("c", candidates=False)
    policy = BestPlacement()
    assert policy.select(app(), [a, b, c], {}) is b
    # Without scores, the first usable candidate wins.
    assert policy.select(app(), [c, layouts("d", candidates=False)], {}) is c
    # A candidate with layouts but no choice is unusable; with none usable, the first is returned.
    stuck = layouts("e", -0.5, choice=None)
    assert not stuck.usable and policy.select(app(), [stuck, a], {}) is a
    assert policy.select(app(), [stuck], {}) is stuck
