"""
High-level class for fusing different profiler sources together    
"""

import threading
import time
import csv
import pathlib

from datetime import datetime

from .perf import PerfStatCollector
from .gpu import NvidiaSmiCollector
from .nsight import NsightSystemsCollector
from .intel import IntelPcmCollector
from .amd import AmdUProfCollector
from .arm import GraceScfCollector
from .psutil import PSUtilCollector

from .utils import detect_cpu_vendor, CPUVendor
from .base import BaseProfiler


class ResourceProfiler:

    def __init__(
        self,
        interval_s: float = 2.0,
        output: str = "resource_profile.csv",
        duration: float | None = None,
        output_dir: str = "",
        pid: int | None = None,
        include_children: bool = False,
    ):
        self.interval_s       = interval_s
        self.output_path      = output
        self.duration         = duration
        self.output_dir: pathlib.Path       = pathlib.Path(output_dir)
        self.pid              = pid
        self.include_children = include_children

        self.cpu_vendor = detect_cpu_vendor()

        # Event to signal when the profiler is ready to start collecting data
        self.ready_event = threading.Event()

        # List of all the profilers we utilize
        self.profs: list[BaseProfiler] = []

        self._stop_event = threading.Event()
        self._bg_thread: threading.Thread | None = None

        # If we have no output directory, just use the system time

        if output_dir == "":

            # Needs to output a nice timestamp in human readable format

            self.output_dir = pathlib.Path("pdata/" + str(datetime.now().isoformat(timespec="milliseconds")).replace(":", "-"))

    def wait_ready(self, timeout: float | None = None) -> bool:
        """
        Wait for the profiler to be ready to start collecting data.

        Args:
            timeout (float | None): Maximum time to wait in seconds. If None, wait indefinitely.
        """
        return self.ready_event.wait(timeout=timeout)

    # ── collector setup ──────────────────────────────────────────────────────

    def _setup_collectors(self):

        # Iterate over each profiler in the collection

        for prof in self.profs:

            # TODO: Add better error correction

            prof.start()

    # ── main loop ────────────────────────────────────────────────────────────

    def run(self):
        print("\nResource Profiler")
        print(f"  CPU vendor : {self.cpu_vendor}")
        print(f"  Interval   : {self.interval_s}s")
        print(f"  Output     : {self.output_path}")
        print(f"  Duration   : {'until Ctrl+C' if self.duration is None else f'{self.duration}s'}")
        if self.pid is not None:
            children_note = " (+ children)" if self.include_children else ""
            print(f"  Target PID : {self.pid}{children_note}")
        print("\nStarting collectors ...")
        self._setup_collectors()

        # Brief pause so background collectors have their first sample ready
        time.sleep(min(self.interval_s, 2.0))

        print(f"\nProfiling started. Output: {self.output_path}")
        print("Press Ctrl+C to stop.\n")

        writer: csv.DictWriter | None = None
        fieldnames: list[str] | None  = None
        start_time = time.monotonic()

        # Fire the ready event

        self.ready_event.set()

        try:

            # First, we need to ensure the output directory exists before we start writing

            self.output_dir.mkdir(parents=True, exist_ok=True)

            with open(self.output_dir / self.output_path, "w", newline="") as csvfile:
                while not self._stop_event.is_set():
                    elapsed = time.monotonic() - start_time
                    if self.duration is not None and elapsed >= self.duration:
                        break

                    t0 = time.monotonic()
                    ts = datetime.now().isoformat(timespec="milliseconds")

                    row: dict = {"timestamp": ts, "elapsed_s": round(elapsed, 3)}

                    # Iterate over each profiler and update the stats

                    for prof in self.profs:

                        row.update(prof.get())

                    # First row sets the schema
                    if writer is None:
                        fieldnames = list(row.keys())
                        writer = csv.DictWriter(
                            csvfile,
                            fieldnames=fieldnames,
                            extrasaction="ignore",
                        )
                        writer.writeheader()

                    writer.writerow(row)
                    csvfile.flush()

                    # Status line
                    cpu   = row.get("cpu_util_pct", "?")
                    ram   = row.get("ram_util_pct", "?")
                    gpu   = row.get("gpu0_util_pct", "—")
                    rx    = row.get("gpu0_pcie_rx_mbs", "—")
                    tx    = row.get("gpu0_pcie_tx_mbs", "—")
                    ipc   = row.get("perf_ipc", "—")
                    print(
                        f"[{ts}]  "
                        f"CPU {cpu:>5}%  RAM {ram:>5}%  "
                        f"GPU {gpu:>5}%  "
                        f"PCIe RX {rx:>6} MB/s  TX {tx:>6} MB/s  "
                        f"IPC {ipc}",
                        flush=True,
                    )

                    sleep_for = max(0.0, self.interval_s - (time.monotonic() - t0))
                    self._stop_event.wait(timeout=sleep_for)

        except KeyboardInterrupt:
            print("\n\nInterrupted by user.")
        finally:
            self._stop_all()
            print(f"Results saved to: {self.output_path}")

    def _stop_all(self):
        for prof in self.profs:

            prof.stop()

    def start_background(self):
        """Start profiling in a background thread. Call stop() to finish."""
        self._stop_event.clear()
        self._bg_thread = threading.Thread(target=self.run, daemon=True)
        self._bg_thread.start()
        self.wait_ready()  # Wait for the profiler to be ready before returning

    def stop(self):
        """Signal the profiler to stop and wait for the background thread."""
        self.ready_event.clear()
        self._stop_event.set()
        if self._bg_thread is not None:
            self._bg_thread.join(timeout=10)
            self._bg_thread = None

    def load(self, prof: BaseProfiler):
        """
        Adds the given profiler to the collection.

        Args:
            prof (BaseProfiler): Profiler to add
        """

        self.profs.append(prof)


def load_defaults(
    rprof: ResourceProfiler,
    use_perf: bool = False,
    use_gpu: bool = False,
    use_pcm: bool = False,
    use_uprof: bool = False,
    use_scf: bool = False,
    use_nsight: bool = False,
):
    """
    Configures the given resource profiler with the default values.

    Args:
        rprof (ResourceProfiler): Resource profiler to configure
        use_perf (bool, optional): Determines if perf profiler is used. Defaults to True.
        use_gpu (bool, optional): Determines if GPU profiler is used. Defaults to True.
        use_pcm (bool, optional): Determines if IntelPCM is used. Defaults to True.
        use_uprof (bool, optional): Determines if AMD uprof is used. Defaults to True.
        use_scf (bool, optional): Determines if the Grace SCF memory-bandwidth collector is used. Defaults to True.
        use_nsight (bool, optional): Determines if Nsight Systems is used. Defaults to False.
    """

    interval_ms = int(rprof.interval_s * 1000)

    if use_perf:
        perf = PerfStatCollector(interval_ms, pid=rprof.pid)
        rprof.load(perf)
        print(f"  [+] perf stat: hardware counters every {rprof.interval_s}s")

    if use_gpu:
        nvidia = NvidiaSmiCollector(int(rprof.interval_s))
        rprof.load(nvidia)
        print(f"  [+] nvidia-smi dmon: GPU + PCIe every {rprof.interval_s}s")

    if use_nsight:
        nsight = NsightSystemsCollector(
            rprof.interval_s,
            output_dir=rprof.output_dir,
            pid=rprof.pid,
        )
        rprof.load(nsight)
        print(f"  [+] Nsight Systems: CUDA trace + GPU metrics (post-stop summary)")

    if rprof.cpu_vendor == CPUVendor.INTEL and use_pcm:
        pcm = IntelPcmCollector(int(rprof.interval_s), rprof.output_dir)
        rprof.load(pcm)
        print(f"  [+] Intel PCM: uncore metrics every {rprof.interval_s}s")

    elif rprof.cpu_vendor == CPUVendor.AMD and use_uprof:
        uprof = AmdUProfCollector(rprof.interval_s, rprof.output_dir)
        rprof.load(uprof)
        print(f"  [+] AMD uProf: memory bandwidth every {rprof.interval_s}s")

    elif rprof.cpu_vendor == CPUVendor.ARM and use_scf and GraceScfCollector.available():
        scf = GraceScfCollector(interval_ms)
        rprof.load(scf)
        print(f"  [+] Grace SCF: memory bandwidth every {rprof.interval_s}s")

    proc = PSUtilCollector(rprof.pid, rprof.include_children)
    rprof.load(proc)
