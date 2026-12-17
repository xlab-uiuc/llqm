"""Typed operations, ready-task provenance, and continuation associations."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta

import pytest

from llqm.common.types import ResourceType
from llqm.core import QPUOperation, ResourceRequirements, Task, TaskType

QPU_SAMPLER = TaskType(resource=ResourceType.QPU, interface="qiskit.sampler")


def make_task(**kwargs) -> Task:
    return Task(**{
        "job_id": "job-1", "application_id": "app-1", "plan_version": 0,
        "task_type": TaskType(resource=ResourceType.CPU, interface="python"),
        "operation": lambda: 1, "stage": "sampling", "continuation_id": "next",
        "expected_outputs": {"samples": "samples"}, **kwargs,
    })


def test_python_task_retains_callable_without_executing_it():
    # Recording a task does not execute work or choose a classical backend.
    calls = []
    operation = lambda: calls.append("executed")  # noqa: E731
    task = make_task(operation=operation)

    assert task.operation is operation
    assert calls == []
    assert task.backend_id is None
    assert task.input_refs == {}
    assert task.calibration_snapshot_ids == ()
    assert task.resources == ResourceRequirements()
    assert task.created_at.utcoffset() == timedelta(0)


@pytest.mark.parametrize("missing", ["continuation_id", "expected_outputs"])
def test_downstream_declarations_are_required(missing):
    # Every result must have a downstream handler, including the final step,
    # and the creator must declare which artifacts its outputs become.
    kwargs = {"continuation_id": "next", "expected_outputs": {"samples": "samples"}}
    del kwargs[missing]
    with pytest.raises(TypeError, match=missing):
        Task(
            job_id="job-1", application_id="app-1", plan_version=0, stage="sampling",
            task_type=TaskType(resource=ResourceType.CPU, interface="python"),
            operation=lambda: 1, **kwargs,
        )


def test_native_gpu_payload_is_opaque_and_python_gpu_wrapper_is_supported():
    # Dispatch uses both resource and interface; a CUDA launch description need
    # not be callable, while a Python wrapper can also target a GPU.
    payload = object()
    native = make_task(
        task_type=TaskType(resource=ResourceType.GPU, interface="cuda"),
        operation=payload, resources=ResourceRequirements(gpu_count=1),
    )
    wrapper = make_task(task_type=TaskType(resource=ResourceType.GPU, interface="python"))

    assert native.operation is payload
    assert native.task_type != wrapper.task_type


def test_qpu_task_keeps_execution_request_and_backend_binding():
    # A quantum task retains its circuit request and its exact backend.
    circuit, observable = object(), object()
    operation = QPUOperation(circuit=circuit, shots=4096, observables=[observable])
    task = make_task(
        task_type=TaskType(resource=ResourceType.QPU, interface="qiskit.estimator"),
        operation=operation, backend_id="ibm-qpu", stage="execution",
    )

    assert task.operation.circuit is circuit
    assert task.operation.observables == (observable,)
    assert task.operation.options == {}
    assert task.backend_id == "ibm-qpu"


def test_caller_containers_are_detached_without_copying_payloads():
    # Mutations to supplied references and JSON must not rewrite recorded
    # provenance; SDK values inside shallow-copied operation containers stay
    # shared. Two input names may reference the same artifact.
    payload = object()
    observables, options = [payload], {"provider_option": payload}
    operation = QPUOperation(circuit=payload, shots=10, observables=observables, options=options)
    inputs, snapshots = {"left": "a-1", "right": "a-1"}, ["s-1"]
    expected = {"counts": "counts"}
    configuration, layout, metadata = {"fit": [2]}, {"qubits": [3]}, {"tags": ["pec"]}
    capabilities = ["feature-x"]
    task = make_task(
        task_type=QPU_SAMPLER, operation=operation, backend_id="qpu",
        resources=ResourceRequirements(capabilities=capabilities), input_refs=inputs,
        expected_outputs=expected, calibration_snapshot_ids=snapshots,
        configuration=configuration, layout=layout, metadata=metadata,
    )
    for container in (observables, options, inputs, expected, snapshots, capabilities):
        container.clear()
    configuration["fit"].clear()
    layout["qubits"].clear()
    metadata["tags"].clear()

    assert operation.circuit is operation.observables[0] is operation.options["provider_option"] is payload
    assert task.input_refs == {"left": "a-1", "right": "a-1"}
    assert task.expected_outputs == {"counts": "counts"}
    assert task.calibration_snapshot_ids == ("s-1",)
    assert task.resources.capabilities == ("feature-x",)
    assert task.configuration == {"fit": [2]}
    assert task.layout == {"qubits": [3]}
    assert task.metadata == {"tags": ["pec"]}


def test_operation_objects_are_not_truth_tested_copied_compared_or_called():
    # Sentinels detect accidental payload handling during construction/equality;
    # only the eventual backend adapter may interpret or execute these objects.
    class Payload:
        def __bool__(self):
            raise AssertionError("Payload truth-tested")

        def __deepcopy__(self, memo):
            raise AssertionError("Payload copied")

        def __eq__(self, other):
            raise AssertionError("Payload compared")

        def __call__(self, **kwargs):
            raise AssertionError("Payload executed")

    payload = Payload()
    python = make_task(operation=payload)
    gpu = make_task(task_type=TaskType(resource=ResourceType.GPU, interface="cuda"), operation=payload)
    quantum = QPUOperation(circuit=payload, shots=1, options={"raw": payload})

    assert python.operation is gpu.operation is quantum.circuit is payload
    assert python != make_task(operation=payload)
    assert quantum != QPUOperation(circuit=payload, shots=1)


def test_tasks_receive_distinct_ids():
    # Results correlate to tasks by ID, and every retry or refresh is a new task.
    assert make_task().task_id != make_task().task_id


@pytest.mark.parametrize("record, field", [
    (make_task(), "backend_id"),
    (TaskType(resource=ResourceType.CPU, interface="python"), "interface"),
    (ResourceRequirements(), "memory_bytes"),
    (QPUOperation(circuit=object(), shots=1), "shots"),
])
def test_records_prevent_field_reassignment(record, field):
    # Frozen fields protect declarations and backend bindings from accidental
    # reassignment; nested payloads remain read-only by convention.
    with pytest.raises(FrozenInstanceError):
        setattr(record, field, None)


@pytest.mark.parametrize("kwargs, error, field", [
    ({"resource": "cpu", "interface": "python"}, TypeError, "resource"),
    ({"resource": ResourceType.CPU, "interface": " "}, ValueError, "interface"),
    ({"resource": ResourceType.QPU, "interface": "python"}, ValueError, "interface"),
])
def test_task_type_rejects_invalid_dispatch_contracts(kwargs, error, field):
    # Resource values are explicit enums, interfaces need names, and plain
    # Python calls cannot masquerade as backend-bound quantum submissions.
    with pytest.raises(error, match=field):
        TaskType(**kwargs)


def test_resource_requirements_preserve_zero_and_unspecified_values():
    # Unspecified estimates remain None; explicit zero requests/predictions
    # are retained rather than replaced by guessed allocations or costs.
    unknown = ResourceRequirements()
    explicit = ResourceRequirements(
        cpu_cores=1, gpu_count=0, memory_bytes=0, gpu_memory_bytes=0, estimated_duration_s=0,
    )
    assert unknown.estimated_duration_s is unknown.memory_bytes is unknown.gpu_count is None
    assert explicit.gpu_count == explicit.memory_bytes == explicit.gpu_memory_bytes == 0
    assert explicit.estimated_duration_s == 0


@pytest.mark.parametrize("kwargs, error, field", [
    ({"cpu_cores": 0}, ValueError, "cpu_cores"),
    ({"gpu_count": -1}, ValueError, "gpu_count"),
    ({"memory_bytes": 1.5}, TypeError, "memory_bytes"),
    ({"gpu_memory_bytes": -1}, ValueError, "gpu_memory_bytes"),
    ({"estimated_duration_s": float("nan")}, ValueError, "estimated_duration_s"),
    ({"capabilities": ["cuda", "cuda"]}, ValueError, "capabilities"),
])
def test_resource_requirements_reject_invalid_requests(kwargs, error, field):
    # Provisioning requests use valid counts, sizes, and finite predictions;
    # capability requirements must be unique identifiers.
    with pytest.raises(error, match=field):
        ResourceRequirements(**kwargs)


@pytest.mark.parametrize("kwargs, error, field", [
    ({"circuit": None}, ValueError, "circuit"),
    ({"shots": 0}, ValueError, "shots"),
    ({"shots": 2.5}, TypeError, "shots"),
    ({"observables": "ZZ"}, TypeError, "observables"),
    ({"observables": [None]}, ValueError, "observables"),
    ({"options": []}, TypeError, "options"),
    ({"options": {1: "invalid"}}, TypeError, "option name"),
])
def test_qpu_operation_rejects_invalid_request_shapes(kwargs, error, field):
    # Validate the provider-independent request shape without importing an SDK
    # or interpreting circuit contents and provider-specific option values.
    with pytest.raises(error, match=field):
        QPUOperation(**{"circuit": object(), "shots": 1, **kwargs})


@pytest.mark.parametrize("kwargs, error, field", [
    ({"task_id": " "}, ValueError, "task_id"),
    ({"job_id": None}, TypeError, "job_id"),
    ({"application_id": ""}, ValueError, "application_id"),
    ({"stage": ""}, ValueError, "stage"),
    ({"continuation_id": ""}, ValueError, "continuation_id"),
    ({"plan_version": -1}, ValueError, "plan_version"),
    ({"created_at": datetime(2020, 1, 1)}, ValueError, "created_at"),
    ({"task_type": "cpu"}, TypeError, "task_type"),
    ({"resources": {}}, TypeError, "resources"),
    ({"backend_id": ""}, ValueError, "backend_id"),
    ({"technique": " "}, ValueError, "technique"),
    ({"implementation": 1}, TypeError, "implementation"),
    ({"input_refs": {"model": None}}, TypeError, "input_refs"),
    ({"expected_outputs": {}}, ValueError, "expected_outputs"),
    ({"expected_outputs": {"counts": ""}}, ValueError, "expected_outputs"),
    ({"calibration_snapshot_ids": ["s", "s"]}, ValueError, "calibration_snapshot_ids"),
    ({"configuration": {"order": object()}}, TypeError, "configuration"),
    ({"layout": {"qubits": {1, 2}}}, TypeError, "layout"),
    ({"metadata": {"cost": float("inf")}}, ValueError, "metadata"),
])
def test_task_rejects_invalid_provenance_and_references(kwargs, error, field):
    # Local schema checks reject malformed records and input references;
    # reference existence and plan ownership are intentionally JobContext checks.
    with pytest.raises(error, match=field):
        make_task(**kwargs)


@pytest.mark.parametrize("kwargs, error, field", [
    ({"operation": object()}, TypeError, "callable"),
    ({"operation": QPUOperation(circuit=object(), shots=1)}, TypeError, "QPU task_type"),
    ({"task_type": TaskType(resource=ResourceType.GPU, interface="cuda"),
      "operation": None}, ValueError, "operation"),
    ({"task_type": TaskType(resource=ResourceType.GPU, interface="python"),
      "resources": ResourceRequirements(gpu_count=0)}, ValueError, "zero GPUs"),
    ({"task_type": QPU_SAMPLER, "backend_id": "qpu"}, TypeError, "QPUOperation"),
    ({"task_type": QPU_SAMPLER,
      "operation": QPUOperation(circuit=object(), shots=1)}, ValueError, "backend_id"),
])
def test_task_rejects_mismatched_operations_and_unbound_qpu_work(kwargs, error, field):
    # A task's declared dispatch contract must match its operation and requests;
    # quantum work cannot enter orchestration without a concrete backend binding.
    with pytest.raises(error, match=field):
        make_task(**kwargs)
