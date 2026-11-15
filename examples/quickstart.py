"""Sample a Bell circuit on local Aer without credentials or legacy files."""

from pathlib import Path

from llqm.interface import run_openqasm


def main():
    """Run the example and check the sampling contract."""
    circuit = Path(__file__).parent / "circuits" / "bell.qasm"
    job = run_openqasm(circuit, shots=1024, seed=7)
    if job.outcome.status != "completed":
        raise RuntimeError(job.outcome.reason)
    counts = job.artifacts[job.outcome.candidate_artifact_id].data
    if set(counts) - {"00", "11"} or sum(counts.values()) != 1024:
        raise RuntimeError(f"Unexpected Bell sampling result: {counts}")
    print(f"Status: {job.outcome.status}")
    print(f"Counts: {dict(sorted(counts.items()))}")
    print(f"Total shots: {sum(counts.values())}")


if __name__ == "__main__":
    main()
