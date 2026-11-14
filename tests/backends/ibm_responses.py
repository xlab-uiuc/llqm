"""Synthetic Runtime job responses in the documented ``job.metrics()`` format.

Values are invented for tests; the structure follows Qiskit Runtime's job
metrics (usage ledger, billing seconds, and timestamps). No response here
comes from a real job.
"""

PENDING_THEN_SETTLED = [
    {"usage": {"status": "pending", "quantum_seconds": 0, "seconds": 0}, "bss": {"seconds": 4},
     "timestamps": {"created": "2026-11-14T10:00:00.000Z", "running": "2026-11-14T10:00:30.000Z",
                    "finished": "2026-11-14T10:00:33.500Z"}},
    {"usage": {"status": "complete", "quantum_seconds": 3, "seconds": 3}, "bss": {"seconds": 4},
     "timestamps": {"created": "2026-11-14T10:00:00.000Z", "running": "2026-11-14T10:00:30.000Z",
                    "finished": "2026-11-14T10:00:33.500Z"}},
]

NEVER_SETTLED = [{"usage": {"status": "pending", "quantum_seconds": 0}, "bss": {"seconds": 4},
                  "timestamps": {"created": "2026-11-14T10:00:00.000Z", "running": "2026-11-14T10:00:05.000Z",
                                 "finished": "2026-11-14T10:00:06.000Z"}}]

NO_USAGE = [{"timestamps": {}}]
