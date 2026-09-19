"""
Generic utilities for profiler components
"""

import glob
import logging
import os
import platform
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


def resolve_tool_binary(
    name: str,
    env_var: str | None = None,
    candidates: list[str] | None = None,
    probe_args: tuple[str, ...] = ("--version",),
) -> str | None:
    """
    Locates a profiling tool's binary, preferring one that actually runs.

    Hard-coding an absolute path (as this module used to do for perf) breaks the
    moment the kernel or distro changes, and the collector then fails silently:
    every metric it owns simply never appears in the CSV.  So search, and
    validate each candidate by running it.

    The validation matters most on Debian/Ubuntu, where '/usr/bin/perf' is a
    wrapper that execs a kernel-versioned binary under /usr/lib/linux-tools and
    exits non-zero ("perf not found for kernel X") when the matching
    linux-tools-<release> package is missing.  Such a wrapper is on PATH but
    unusable, so PATH alone is not a sufficient test.

    Args:
        name (str): Binary name to look for on PATH.
        env_var (str | None): Environment variable holding an explicit override,
            which is honoured before any search.
        candidates (list[str] | None): Extra absolute paths to try, in order,
            after PATH.
        probe_args (tuple[str, ...]): Arguments used to check the binary runs.
            Pass an empty tuple to accept any executable file without running it.

    Returns:
        str | None: Path to a usable binary, or None if nothing worked.
    """
    tried: list[str] = []

    def usable(path: str) -> bool:
        tried.append(path)
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            return False
        if not probe_args:
            return True
        try:
            proc = subprocess.run(
                [path, *probe_args],
                capture_output=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as e:
            logger.debug(f"Probe of '{path}' failed: {e}")
            return False
        if proc.returncode != 0:
            logger.debug(
                f"Probe of '{path}' exited {proc.returncode}: "
                f"{proc.stderr.decode(errors='replace')[:200]}"
            )
            return False
        return True

    # An explicit override wins outright, but still has to run.
    if env_var:
        override = os.environ.get(env_var)
        if override:
            if usable(override):
                return override
            logger.warning(
                f"  [!] {env_var}={override} is not a usable '{name}' binary — falling back to search."
            )

    on_path = shutil.which(name)
    if on_path and usable(on_path):
        return on_path

    for path in candidates or []:
        # Candidates may be globs (linux-tools installs one dir per kernel).
        for expanded in sorted(glob.glob(path), reverse=True) or [path]:
            if usable(expanded):
                return expanded

    logger.debug(f"No usable '{name}' binary found; tried: {tried}")
    return None


def perf_binary() -> str | None:
    """
    Locates the linux 'perf' binary for this machine.

    Returns:
        str | None: Path to perf, or None if it is not installed/usable.
    """
    release = platform.uname().release
    return resolve_tool_binary(
        "perf",
        env_var="QEM_PERF_BIN",
        candidates=[
            # Debian/Ubuntu linux-tools: exact kernel first, then any installed
            # version (a mismatched perf still reads the common core events).
            f"/usr/lib/linux-tools/{release}/perf",
            f"/usr/lib/linux-tools-{release}/perf",
            "/usr/lib/linux-tools/*/perf",
            "/usr/lib/linux-tools-*/perf",
            "/usr/bin/perf",
            "/usr/local/bin/perf",
        ],
    )


def hybrid_cpu_pmus() -> list[str]:
    """
    Lists the per-core-type PMUs exposed by this CPU.

    Hybrid parts (Intel P/E/LP cores, ARM big.LITTLE) expose one PMU per core
    type instead of a single 'cpu', and perf then reports every event once per
    PMU.  IPC aggregated over all of them mixes clock domains, so callers may
    want a per-PMU breakdown as well.

    Returns:
        list[str]: Sorted PMU names (e.g. ['cpu_atom', 'cpu_core',
        'cpu_lowpower']), or [] on a uniform CPU that exposes only 'cpu'.
    """
    try:
        names = sorted(
            os.path.basename(p)
            for p in glob.glob("/sys/bus/event_source/devices/cpu_*")
            if os.path.isdir(p)
        )
    except OSError:
        return []
    return names if len(names) > 1 else []
