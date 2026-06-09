"""
Generic utilities for profiler components    
"""

import subprocess

from enum import Enum


class CPUVendor(Enum):
    """Represents the current vendor of the running CPU"""
    AMD = 1
    INTEL = 2
    ARM = 3
    UNKNOWN = 4


def detect_cpu_vendor() -> CPUVendor:
    """
    Detects the vendor of the currently running CPU.

    This method is linux specific! Meaning this may not 
    work on non-linux systems.

    Returns:
        CPUVendor: Enum representing the current CPU vendor
    """
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("vendor_id"):
                    if "GenuineIntel" in line:
                        return CPUVendor.INTEL
                    if "AuthenticAMD" in line:
                        return CPUVendor.AMD
                # ARM CPUs have no 'vendor_id' field; they expose a
                # 'CPU implementer' field instead (e.g. 0x41 == ARM Ltd).
                if line.startswith("CPU implementer"):
                    return CPUVendor.ARM
    except OSError:
        pass
    return CPUVendor.UNKNOWN


def cmd_exists(name: str, *args) -> bool:
    """
    Determines if the provided command exists on the system.

    We simply attempt to spin up a subprocess that invokes
    the requested command, and we monitor for any errors.

    Args:
        name (str): Command to invoke
        args (list[str] | None): Optional arguments to provide

    Returns:
        bool: True is present, False if not
    """

    try:
        subprocess.run(
            [name, *args], capture_output=True, timeout=5
        )
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired, PermissionError):
        return False
