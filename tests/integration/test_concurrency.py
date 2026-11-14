"""Several techniques' jobs on one runtime: isolation, accounting, and shutdown."""


import pytest
from qiskit import QuantumCircuit

from llqm.applications.workloads import mirror_application
from llqm.backends.ibm.aer import AerAdapter
from llqm.backends.local import LocalAdapter
from llqm.common.measurement import MeasurementStatus
from llqm.core import Hints, JobStatus
from llqm.frontends.qiskit import QiskitFrontend
from llqm.master import LLQMMaster

pytestmark = pytest.mark.aer
OPTIONS = {"unmitigated": {"shots": 500}, "zne": {"shots": 300}, "pec": {"shots": 100, "max_num_samples": 8},
           "pna": {"shots": 500}, "sqd": {"shots": 300}}


def app(technique):
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    base = QiskitFrontend().convert(qc, hints=Hints(techniques=(technique,), backends=("dev",)))
    return mirror_application(base)


def test_concurrent_jobs_complete_with_their_own_accounting():
    with LLQMMaster(backends=[LocalAdapter(max_concurrency=4), AerAdapter(backend_id="dev", device="fake_manila",
                                                                          max_concurrency=4)]) as master:
        jobs = {name: master.submit(app(name), technique_options={**options, "seed": 3})
                for name, options in OPTIONS.items()}
        for job in jobs.values():
            master.wait(job, 300)
    for name, job in jobs.items():
        assert job.status is JobStatus.COMPLETED, (name, job.outcome.reason)
        observed = sum(r.usage.shots.value for r in job.results.values()
                       if r.usage.shots.status is MeasurementStatus.OBSERVED)
        own = sum(t.operation.shots for t in job.tasks.values() if t.task_type.resource == "qpu")
        assert observed == own  # No usage crosses jobs.
        assert {t.job_id for t in job.tasks.values()} == {job.job_id}
    assert len({j.job_id for j in jobs.values()}) == len(jobs)


def test_shutdown_cancels_every_running_job_and_keeps_late_usage():
    master = LLQMMaster(backends=[LocalAdapter(max_concurrency=2), AerAdapter(backend_id="dev", device="fake_manila")])
    master.start()
    jobs = [master.submit(app("zne"), technique_options={"shots": 2000, "seed": s}) for s in range(3)]
    master.shutdown()
    for job in jobs:
        assert job.status in (JobStatus.CANCELLED, JobStatus.COMPLETED)
        if job.status is JobStatus.CANCELLED:
            assert job.outcome.reason == "runtime shutdown"
        # Every report that arrived, including after cancellation, is in the ledger exactly once.
        assert len(job.usage_entries) == len(job.results) + len(job.continuation_runs)
