"""
Generic utilities for profiler components
"""

import logging
import shutil
import subprocess

from enum import Enum

logger = logging.getLogger(__name__)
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

    First checks if the command is in PATH using shutil.which().
    If args are provided, optionally runs a quick test with --version or --help.

    Args:
        name (str): Command to invoke
        args (list[str] | None): Optional arguments to provide

    Returns:
        bool: True is present, False if not
    """
    # First check if command exists in PATH
    if shutil.which(name) is None:
        logger.debug(f"Command '{name}' not found in PATH")
        return False
    
    # If no args provided, just return True since command exists
    if not args:
        return True
    
    # If args provided, try running with a short timeout
    try:
        subprocess.run(
            [name, *args],
            capture_output=True,
            timeout=2,
            check=False  # Don't raise on non-zero exit
        )
        return True
    except subprocess.TimeoutExpired:
        # Timeout doesn't mean command doesn't exist, just that it's slow
        logger.debug(f"Command '{name}' timed out but exists")
        return True
    except (FileNotFoundError, PermissionError) as e:
        logger.debug(f"Error with command {name}: {e}")
        return False
