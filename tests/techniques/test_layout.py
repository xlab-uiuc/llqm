"""Layout metrics and calibration-aware layout selection on a fake device."""

import math

import pytest
from qiskit import QuantumCircuit, transpile

from llqm.backends.ibm.aer import fake_device
from llqm.techniques.layout import candidate_patches, device_errors, layout_error_metrics, select_layout


def circuit():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure_all()
    return qc


def test_metrics_match_a_hand_computation():
    target = fake_device("fake_manila").target
    compiled = transpile(circuit(), target=target, optimization_level=0, initial_layout=[0, 1, 2])
    errors = []
    for inst in compiled.data:
        name = inst.operation.name
        qargs = tuple(compiled.find_bit(q).index for q in inst.qubits)
        props = target[name].get(qargs) if name in target.operation_names else None
        if name not in ("barrier",) and props is not None and props.error is not None:
            errors.append(props.error)
    metrics = layout_error_metrics(target, compiled)
    assert metrics["num_operations"] == len(errors)
    assert metrics["cwa"] == pytest.approx(sum(errors) / len(errors))
    assert metrics["log_esp"] == pytest.approx(sum(math.log1p(-e) for e in errors))


def test_patches_and_selection_rank_by_routed_esp():
    target = fake_device("fake_guadalupe").target
    errors = device_errors(target)
    best = candidate_patches(errors, 3, strategy="best")
    worst = candidate_patches(errors, 3, strategy="worst")
    assert best[0]["proxy_score"] <= best[-1]["proxy_score"] and worst[0]["proxy_score"] >= worst[-1]["proxy_score"]
    program = QuantumCircuit(3)
    program.h(0)
    program.cx(0, 1)
    program.cx(1, 2)
    good = select_layout(program, target=target, strategy="esp_best", optimization_level=1)["decision"]
    bad = select_layout(program, target=target, strategy="esp_worst", optimization_level=1)["decision"]
    assert good["selected"]["log_esp"] >= good["transpiler"]["log_esp"]
    assert good["selected"]["log_esp"] > bad["selected"]["log_esp"]
    assert len(set(good["selected"]["layout"])) == 3
    capped = select_layout(program, target=target, strategy="esp_best", max_log10_gamma=1e-9)["decision"]
    assert capped["selected"] is None and all(not c["accepted"] for c in capped["candidates"])
