"""IBM backend statistics and usage, ported from the legacy collecting-stats scripts.

``backend_error_stats`` summarizes a backend's reported calibration: the
distribution of two-qubit gate errors, readout errors, and ``id`` gate
errors (median, mean, population standard deviation, and percentiles),
the pending job count, and the calibration's ``last_update_date``. Missing
values stay missing (the legacy script substituted 0), and couplings at the
reported error ceiling of 1.0 are counted separately rather than averaged
in. ``instance_usage`` reads each Runtime instance's usage. Both take a
connected service object, so they run only when explicitly requested with
credentials, and are tested with recorded responses.
"""

from collections.abc import Iterable, Sequence
import csv
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from llqm.common.types import JSONObject

__all__ = ["backend_error_stats", "instance_usage", "write_rows", "PERCENTILES"]

PERCENTILES = (25, 75, 90, 95, 99)


def _summary(prefix: str, values: Sequence[float]) -> JSONObject:
    if not values:
        return {f"{prefix}_{k}": None for k in ("count", "median", "mean", "std", *(f"p{p}" for p in PERCENTILES))}
    data = np.asarray(values, dtype=float)
    out = {f"{prefix}_count": int(data.size), f"{prefix}_median": float(np.median(data)),
           f"{prefix}_mean": float(data.mean()), f"{prefix}_std": float(data.std())}
    out.update({f"{prefix}_p{p}": float(np.percentile(data, p)) for p in PERCENTILES})
    return out


def backend_error_stats(service: Any, names: Iterable[str]) -> list[JSONObject]:
    """Return one row of error statistics per backend name."""
    rows = []
    for name in names:
        backend = service.backend(name)
        properties = backend.properties()
        two_qubit, readout, identity, broken = [], [], [], 0
        for gate in properties.gates:
            error = next((p.value for p in gate.parameters if p.name == "gate_error"), None)
            if error is None:
                continue
            if len(gate.qubits) == 2:
                if error >= 1.0:
                    broken += 1
                else:
                    two_qubit.append(error)
            elif gate.gate == "id":
                identity.append(error)
        for qubit in range(len(properties.qubits)):
            try:
                readout.append(properties.readout_error(qubit))
            except Exception:
                continue
        try:
            pending = backend.status().pending_jobs
        except Exception:
            pending = None
        updated = getattr(properties, "last_update_date", None)
        rows.append({"collected_at": datetime.now(UTC).isoformat(), "name": name, "pending_jobs": pending,
                     "last_update": None if updated is None else updated.isoformat(),
                     "broken_couplings": broken, **_summary("2q_error", two_qubit),
                     **_summary("readout_error", readout), **_summary("id_error", identity)})
    return rows


def instance_usage(service: Any, connect: Any = None) -> list[JSONObject]:
    """Return the usage of each Runtime instance the service can access.

    ``connect(crn)`` returns a service scoped to one instance (usage is
    reported per instance); without it the given service's usage is read.
    """
    rows = []
    for instance in service.instances():
        crn = instance.get("crn") if isinstance(instance, dict) else instance
        usage = (connect(crn) if connect is not None else service).usage()
        rows.append({"instance": crn, **{k: v for k, v in dict(usage).items()
                                          if isinstance(v, (str, int, float, bool)) or v is None}})
    return rows


def write_rows(rows: Sequence[JSONObject], path: str | Path) -> None:
    """Write rows to CSV with the union of their columns."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
