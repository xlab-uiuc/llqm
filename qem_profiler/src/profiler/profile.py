"""
High-level class for fusing different profiler sources together    
"""

import logging
import multiprocessing
import time
import csv
import pathlib

from datetime import datetime
from multiprocessing.process import BaseProcess

from .perf import PerfStatCollector
from .gpu import NvidiaSmiCollector
from .nsight import NsightSystemsCollector
from .intel import IntelPcmCollector, IntelMemBandwidthCollector
from .amd import AmdUProfCollector
from .arm import GraceScfCollector
from .psutil import PSUtilCollector

from .utils import detect_cpu_vendor, CPUVendor
from .base import BaseProfiler

logger = logging.getLogger(__name__)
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

        # Sampling runs in a forked child process rather than a thread. Heavy
        # native calls in the profiled workload (qiskit/Aer, sparse
        # eigensolvers, ...) can hold the CPython GIL for the entire run, which
        # would starve a same-process sampling thread and yield only a single
        # row. A separate process is immune to the parent's GIL. perf/psutil
        # already target by PID, so the child observes the parent faithfully.
        self._ctx = multiprocessing.get_context("fork")

        # Event to signal when the profiler is ready to start collecting data
        self.ready_event = self._ctx.Event()

        # List of all the profilers we utilize
        self.profs: list[BaseProfiler] = []

        self._stop_event = self._ctx.Event()
        self._proc: BaseProcess | None = None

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

            name = type(prof).__name__

            try:
                ok = prof.start()
            except Exception:
                logger.exception(f"  [!] {name} raised while starting — its metrics will be absent.")
                continue

            # A collector that declines to start takes its whole metric group
            # with it (perf owns IPC), so say so rather than leaving the reader
            # to notice an empty column after the run.
            if ok is False:
                logger.error(f"  [!] {name} failed to start — its metrics will be absent from the CSV.")
            else:
                logger.debug(f"  [+] {name} started")

    # ── main loop ────────────────────────────────────────────────────────────

    def run(self):
        logging.info("Resource Profiler")
        logging.info(f"  CPU vendor : {self.cpu_vendor}")
        logging.info(f"  Interval   : {self.interval_s}s")
        logging.info(f"  Output     : {self.output_path}")
        logging.info(f"  Duration   : {'until Ctrl+C' if self.duration is None else f'{self.duration}s'}")
        if self.pid is not None:
            children_note = " (+ children)" if self.include_children else ""
            logging.info(f"  Target PID : {self.pid}{children_note}")
        logging.info("Starting collectors ...")
        self._setup_collectors()

        # Brief pause so background collectors have their first sample ready
        time.sleep(min(self.interval_s, 2.0))

        logging.info(f"Profiling started. Output: {self.output_path}")
        logging.info("Press Ctrl+C to stop.")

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
                    logging.info(
                        f"[{ts}]  "
                        f"CPU {cpu:>5}%  RAM {ram:>5}%  "
                        f"GPU {gpu:>5}%  "
                        f"PCIe RX {rx:>6} MB/s  TX {tx:>6} MB/s  "
                        f"IPC {ipc}"
                    )

                    sleep_for = max(0.0, self.interval_s - (time.monotonic() - t0))
                    self._stop_event.wait(timeout=sleep_for)

        except KeyboardInterrupt:
            logging.warning("Interrupted by user.")
        finally:
            self._stop_all()
            logging.info(f"Results saved to: {self.output_path}")

    def _stop_all(self):
        for prof in self.profs:

            prof.stop()

    def start_background(self):
        """Start profiling in a separate process. Call stop() to finish."""
        self._stop_event.clear()
        self.ready_event.clear()
        self._proc = self._ctx.Process(target=self.run, daemon=True)
        self._proc.start()
        self.wait_ready()  # Wait for the profiler to be ready before returning

    def stop(self):
        """Signal the profiler to stop and wait for the sampling process."""
        self.ready_event.clear()
        self._stop_event.set()
        if self._proc is not None:
            self._proc.join(timeout=10)
            if self._proc.is_alive():
                # Didn't exit in time; force it down so the perf/pcm
                # subprocesses it owns aren't leaked.
                self._proc.terminate()
                self._proc.join(timeout=3)
            self._proc = None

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
    use_pcm_core: bool = False,
    uprof_collect_ipc: bool = True,
):
    """
    Configures the given resource profiler with the default values.

    Args:
        rprof (ResourceProfiler): Resource profiler to configure
        use_perf (bool, optional): Determines if perf profiler is used. Defaults to True.
        use_gpu (bool, optional): Determines if GPU profiler is used. Defaults to True.
        use_pcm (bool, optional): Determines if IntelPCM and the Intel memory-bandwidth collector are used. Defaults to True.
        use_uprof (bool, optional): Determines if AMD uprof is used. Defaults to True.
        use_scf (bool, optional): Determines if the Grace SCF memory-bandwidth collector is used. Defaults to True.
        use_nsight (bool, optional): Determines if Nsight Systems is used. Defaults to False.
        use_pcm_core (bool, optional): With use_pcm, also run the main 'pcm' tool for core/socket
            metrics. Off by default: 'pcm' claims every core PMU counter on each CPU, which leaves
            the per-process perf collector permanently <not counted>. The memory-bandwidth
            collector (pcm-memory) only uses uncore counters and is unaffected. Defaults to False.
        uprof_collect_ipc (bool, optional): On AMD, also request uProf's 'ipc'
            metric group as a system-wide cross-check of perf_ipc. Costs two more
            core PMCs, which perf is already multiplexing. Defaults to True.
    """

    interval_ms = int(rprof.interval_s * 1000)

    if use_perf:
        perf = PerfStatCollector(interval_ms, pid=rprof.pid)
        rprof.load(perf)
        logging.info(f"  [+] perf stat: hardware counters (incl. IPC) every {rprof.interval_s}s")
    else:
        # perf is the only per-process IPC source; PCM and uProf are system-wide.
        logging.warning(
            "  [!] perf disabled — no per-process IPC will be recorded (perf_ipc column absent)."
        )

    if use_gpu:
        nvidia = NvidiaSmiCollector(int(rprof.interval_s))
        rprof.load(nvidia)
        logging.info(f"  [+] nvidia-smi dmon: GPU + PCIe every {rprof.interval_s}s")

    if use_nsight:
        nsight = NsightSystemsCollector(
            rprof.interval_s,
            output_dir=rprof.output_dir,
            pid=rprof.pid,
        )
        rprof.load(nsight)
        logging.info(f"  [+] Nsight Systems: CUDA trace + GPU metrics (post-stop summary)")

    if rprof.cpu_vendor == CPUVendor.INTEL and use_pcm:
        if use_pcm_core:
            if use_perf:
                logging.warning("  [!] pcm and perf both enabled: perf hardware counters will be <not counted>.")
            pcm = IntelPcmCollector(rprof.interval_s, rprof.output_dir)
            rprof.load(pcm)
            logging.info(
                f"  [+] Intel PCM: core/socket metrics + system IPC every {rprof.interval_s}s"
            )

        membw = IntelMemBandwidthCollector(rprof.interval_s, rprof.output_dir)
        rprof.load(membw)
        logging.info(f"  [+] Intel memory bandwidth every {rprof.interval_s}s")

    elif rprof.cpu_vendor == CPUVendor.AMD and use_uprof:
        uprof = AmdUProfCollector(
            rprof.interval_s, rprof.output_dir, collect_ipc=uprof_collect_ipc
        )
        rprof.load(uprof)
        extra = " + system IPC" if uprof_collect_ipc else ""
        logging.info(f"  [+] AMD uProf: memory bandwidth{extra} every {rprof.interval_s}s")

    elif rprof.cpu_vendor == CPUVendor.ARM and use_scf and GraceScfCollector.available():
        scf = GraceScfCollector(interval_ms)
        rprof.load(scf)
        logging.info(f"  [+] Grace SCF: memory bandwidth every {rprof.interval_s}s")

    proc = PSUtilCollector(rprof.pid, rprof.include_children)
    rprof.load(proc)
