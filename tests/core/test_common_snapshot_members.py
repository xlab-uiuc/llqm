"""Common-snapshot checks compare QPU members only."""

from qiskit import QuantumCircuit

from llqm.backends.base import PYTHON_CPU, QISKIT_SAMPLER
from llqm.core import (
    Application,
    Artifact,
    CalibrationSnapshot,
    Continuation,
    JobContext,
    QPUOperation,
    Task,
    TaskResult,
    TaskResultStatus,
)


def test_classical_member_without_execution_snapshot_does_not_warn_or_block():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    job = JobContext(Application(program=QuantumCircuit(1), source_format="qiskit"))
    snapshot = CalibrationSnapshot(backend_id="qpu", data={"t": 1})
    job.register_snapshot(snapshot)
    common = dict(job_id=job.job_id, application_id=job.application.application_id, plan_version=0,
                  continuation_id="fan-in", calibration_snapshot_ids=(snapshot.snapshot_id,))
    qpu = Task(task_id="q", task_type=QISKIT_SAMPLER, operation=QPUOperation(circuit=qc, shots=1), stage="s",
               expected_outputs={"c": "counts"}, backend_id="qpu", **common)
    cpu = Task(task_id="p", task_type=PYTHON_CPU, operation=lambda: {"o": 1}, stage="s",
               expected_outputs={"o": "value"}, **common)
    job.register(tasks=(qpu, cpu), continuations=(Continuation(
        continuation_id="fan-in", job_id=job.job_id, plan_version=0, handler=lambda inputs: None,
        required_task_ids=("q", "p"), requires_common_snapshot=True, stage="s"),))
    for task, outputs, backend, sid in ((qpu, {"c": {"0": 1}}, "qpu", snapshot.snapshot_id),
                                        (cpu, {"o": 1}, "local", None)):
        job.dispatch(task.task_id)
        result = TaskResult(task_id=task.task_id, job_id=job.job_id, plan_version=0, outputs=outputs,
                            status=TaskResultStatus.SUCCEEDED, backend_id=backend,
                            execution_calibration_snapshot_id=sid)
        job.accept_result(result)
        job.publish_task_artifacts(task.task_id, [Artifact(
            kind=kind, output_name=name, data=outputs[name], job_id=job.job_id, plan_version=0,  # pyright: ignore[reportArgumentType]  (expected_outputs kinds are plain strings)
            producer_task_id=task.task_id, backend_id=backend, metadata={},
            calibration_snapshot_ids=tuple(dict.fromkeys((snapshot.snapshot_id,) + ((sid,) if sid else ()))))
            for name, kind in task.expected_outputs.items()])
    assert job.claim_continuation("fan-in") is not None
    assert not [e for e in job.drain_events() if e.kind == "snapshot_assumed"]
