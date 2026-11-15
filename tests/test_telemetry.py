"""Run-level telemetry: scoped samples and explicit unavailability."""

import os
import sys
import time

import pytest

from llqm.telemetry import NvidiaSmiCollector, PerfCollector, PsutilCollector, RunTelemetry, telemetry_stats


def busy(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        sum(range(1000))


def test_psutil_samples_are_scoped_and_summarised(tmp_path):
    with RunTelemetry([PsutilCollector()], interval_s=0.1) as telemetry:
        busy(0.6)
    assert telemetry.collectors["psutil"] == {"scope": "process_tree", "available": True, "reason": None}
    assert len(telemetry.samples) >= 3
    sample = telemetry.samples[-1]
    assert sample["process_tree.rss_bytes"] > 0 and "system.cpu_percent" in sample
    stats = telemetry_stats(telemetry.samples)
    assert stats["peak_rss_bytes"] > 0 and stats["mpki"] is None
    telemetry.write_csv(tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text().startswith("timestamp,elapsed_s")


def test_missing_tools_are_reported_unavailable():
    collectors = [PerfCollector(executable=None), NvidiaSmiCollector()]
    collectors[0]._executable = None
    with RunTelemetry(collectors, interval_s=0.05) as telemetry:
        time.sleep(0.1)
    assert telemetry.collectors["perf"] == {"scope": "process_tree", "available": False,
                                            "reason": "perf is not on PATH"}
    assert all("process_tree.perf_instructions" not in s for s in telemetry.samples)


def test_perf_counters_when_permitted():
    # Hosted runners may have perf but lack usable hardware counters. Parsing
    # and availability reporting are covered separately without that dependency.
    collector = PerfCollector()
    with RunTelemetry([collector], interval_s=0.1) as telemetry:
        busy(0.5)
    if not telemetry.collectors["perf"]["available"]:
        pytest.skip(f"perf unavailable: {telemetry.collectors['perf']['reason']}")
    values = [s.get("process_tree.perf_instructions") for s in telemetry.samples]
    if not any(v is not None for v in values):
        pytest.skip("perf did not collect instruction counts on this host")
    assert all(v >= 0 for v in values if v is not None)


@pytest.fixture
def fake_perf(tmp_path):
    """Write a perf stand-in so tests need no hardware counters or permissions."""
    def make(output, *, exit_code=None):
        executable = tmp_path / "perf"
        executable.write_text(
            f"#!{sys.executable}\n"
            "import sys, time\n"
            f"output = {output!r}\n"
            "while True:\n"
            "    sys.stderr.write(output)\n"
            "    sys.stderr.flush()\n"
            f"    if {exit_code!r} is not None:\n"
            f"        sys.exit({exit_code!r})\n"
            "    time.sleep(0.01)\n"
        )
        executable.chmod(0o755)
        return str(executable)
    return make


def test_perf_parses_counts_and_preserves_missing_values(fake_perf):
    # Valid counts and multiplexing evidence are retained; unsupported counters
    # stay unknown, while an observed zero remains a measurement.
    executable = fake_perf(
        "# time,count,unit,event,runtime,percent\n"
        " 0.100,120,,instructions,100,50.00,,\n"
        " 0.100,60,,cycles,100,50.00,,\n"
        " 0.100,0,,cache-misses,100,100.00,,\n"
        " 0.100,<not supported>,,branches,0,0.00,,\n"
        " 0.100,<not counted>,,branch-misses,0,0.00,,\n"
    )
    collector = PerfCollector(executable=executable)
    try:
        assert collector.start(os.getpid(), 0.1) is None
        sample = collector.sample()
        assert sample["process_tree.perf_instructions"] == 120
        assert sample["process_tree.perf_instructions_running_pct"] == 50
        assert sample["process_tree.perf_cache-misses"] == 0
        assert sample["process_tree.perf_branches"] is None
        assert sample["process_tree.perf_branch-misses"] is None
        assert sample["process_tree.perf_ipc"] == 2
    finally:
        reason = collector.stop()
    assert reason is None


@pytest.mark.parametrize("counter", ["<not supported>", "<not counted>", "0"])
def test_perf_availability_uses_counter_evidence(fake_perf, counter):
    # A running perf process does not prove counters work. The final status
    # reports missing evidence, but accepts zero as a valid observed count.
    executable = fake_perf(f"0.100,{counter},,instructions,100,100.00,,\n")
    with RunTelemetry([PerfCollector(executable=executable)], interval_s=0.02) as telemetry:
        time.sleep(0.15)
    status = telemetry.collectors["perf"]
    values = [sample.get("process_tree.perf_instructions") for sample in telemetry.samples]
    assert values
    if counter == "0":
        assert status["available"] and status["reason"] is None
        assert all(value == 0 for value in values)
    else:
        assert not status["available"]
        assert "no usable counters" in status["reason"]
        assert all(value is None for value in values)


def test_perf_permission_error_is_reported(fake_perf):
    # Permission errors should be visible in the collector status, without
    # failing the run or inventing counter values.
    executable = fake_perf("Error: No permission to enable instructions event.\n", exit_code=1)
    with RunTelemetry([PerfCollector(executable=executable)], interval_s=0.02) as telemetry:
        time.sleep(0.05)
    assert not telemetry.collectors["perf"]["available"]
    assert "No permission" in telemetry.collectors["perf"]["reason"]
    assert all("process_tree.perf_instructions" not in sample for sample in telemetry.samples)


class _ExitingCollector(PsutilCollector):
    """Ends the sampler process when starting (``on="start"``) or when sampling."""

    name = "exiting"

    def __init__(self, on):
        self._on = on

    def start(self, pid, interval_s):
        if self._on == "start":
            os._exit(3)
        return None

    def sample(self):
        os._exit(4)


def test_a_sampler_that_dies_at_start_raises_instead_of_hanging():
    telemetry = RunTelemetry([_ExitingCollector("start")], interval_s=0.05)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="exited before it was ready .exit code 3"):
        telemetry.start()
    assert time.monotonic() - started < 30
    telemetry.stop()  # Nothing to stop.


def test_a_sampler_that_dies_during_the_run_reports_lost_samples():
    with RunTelemetry([_ExitingCollector("sample")], interval_s=0.05) as telemetry:
        time.sleep(0.3)
    assert telemetry.samples == []
    assert telemetry.collectors["exiting"] == {
        "scope": "process_tree", "available": False,
        "reason": "telemetry sampler exited during the run (exit code 4)"}
