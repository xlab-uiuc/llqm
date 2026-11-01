#!/usr/bin/env python3
"""
IBM Quantum Platform usage checker

Prints the quantum seconds used and remaining in the current usage period for
every instance an API key can access (the open plan allows 600 s per rolling
28-day window).

The key is taken from --api-key, or else from --api-file, which may hold either
a single key ({"apikey": ...}) or several named keys
({"_all_keys": [{"name": ..., "apikey": ...}, ...]}); all of them are checked
unless --name picks one.

Usage:
    python check_quantum_usage.py [--api-key KEY | --api-file FILE] [--name NAME]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from qiskit_ibm_runtime import QiskitRuntimeService

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# apikey.json at the repository root
DEFAULT_API_FILE = Path(__file__).resolve().parents[2] / "apikey.json"


def load_keys(api_file: Path, name: str | None) -> list[tuple[str, str]]:
    """Return (name, key) pairs from an apikey file, optionally only the one called ``name``."""
    with open(api_file, "r") as f:
        data = json.load(f)

    if "_all_keys" in data:
        keys = [(entry["name"], entry["apikey"]) for entry in data["_all_keys"]]
    else:
        keys = [("apikey", data["apikey"])]

    if name is not None:
        keys = [(key_name, key) for key_name, key in keys if key_name == name]
        if not keys:
            raise KeyError(f"No key named {name!r} in {api_file}")
    return keys


def instance_usage(token: str) -> list[dict]:
    """Return the usage of every instance the key can access."""
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)

    usages = []
    for instance in service.instances():
        # usage() reports on the active instance, so connect to each one explicitly
        instance_service = QiskitRuntimeService(
            channel="ibm_quantum_platform", token=token, instance=instance["crn"]
        )
        usages.append({
            "instance": instance.get("name"),
            "plan": instance.get("plan"),
            **instance_service.usage(),
        })
    return usages


TABLE_HEADER = [
    "Key", "Instance", "Plan", "Remaining (s)", "Used (s)", "Limit (s)",
    "Period start", "Period end", "Status",
]
# Seconds columns are right-aligned
NUMERIC_COLUMNS = {3, 4, 5}


def print_table(rows: list[list]) -> None:
    """Print the usage rows as an aligned plain-text table."""
    cells = [TABLE_HEADER] + [["-" if value is None else str(value) for value in row] for row in rows]
    widths = [max(len(row[col]) for row in cells) for col in range(len(TABLE_HEADER))]

    def format_row(row: list[str]) -> str:
        return "  ".join(
            value.rjust(width) if col in NUMERIC_COLUMNS else value.ljust(width)
            for col, (value, width) in enumerate(zip(row, widths))
        ).rstrip()

    print(format_row(cells[0]))
    print("  ".join("-" * width for width in widths))
    for row in cells[1:]:
        print(format_row(row))


def main():
    parser = argparse.ArgumentParser(
        description='Check the remaining IBM Quantum usage (quantum seconds) of an API key'
    )
    parser.add_argument("--api-key", type=str, default=None, help="Actual api-key to use")
    parser.add_argument("--api-file", type=Path, default=DEFAULT_API_FILE,
                        help=f"File containing the API key(s) (default: {DEFAULT_API_FILE})")
    parser.add_argument("--name", type=str, default=None,
                        help="Only check the key with this name in --api-file")
    parser.add_argument("--json", action="store_true", help="Print the raw usage records as JSON")
    args = parser.parse_args()

    if args.api_key:
        keys = [("api-key", args.api_key)]
    else:
        try:
            keys = load_keys(args.api_file, args.name)
        except Exception as e:
            logger.error(f"Failed to load API key from {args.api_file}: {e}")
            sys.exit(1)

    failed = False
    rows = []
    for key_name, token in keys:
        try:
            usages = instance_usage(token)
        except Exception as e:
            logger.error(f"[{key_name}] Failed to fetch usage: {e}")
            failed = True
            continue

        if args.json:
            print(json.dumps({"key": key_name, "instances": usages}, indent=2, default=str))
            continue

        for usage in usages:
            period = usage.get("usage_period", {})
            rows.append([
                key_name,
                usage["instance"],
                usage["plan"],
                usage.get("usage_remaining_seconds"),
                usage.get("usage_consumed_seconds"),
                usage.get("usage_limit_seconds"),
                str(period.get("start_time", ""))[:10],
                str(period.get("end_time", ""))[:10],
                "LIMIT REACHED" if usage.get("usage_limit_reached") else "ok",
            ])

    if rows:
        print_table(rows)

    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
