"""Run-level telemetry: scoped samples and explicit unavailability."""

import time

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
    import pytest

    collector = PerfCollector()
    with RunTelemetry([collector], interval_s=0.1) as telemetry:
        busy(0.5)
    if not telemetry.collectors["perf"]["available"]:
        pytest.skip(f"perf unavailable: {telemetry.collectors['perf']['reason']}")
    values = [s.get("process_tree.perf_instructions") for s in telemetry.samples]
    assert any(v for v in values)
