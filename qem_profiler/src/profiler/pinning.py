"""
Pins child processes of a target PID to specific CPU cores.

Used to minimize context-switching and improve cache locality for
multiprocessing workers (e.g. the ``mp.Pool`` spawned inside
``generate_noise_mitigating_observable``).
"""

import os
import threading

import psutil


class CorePinner:
    """
    Background watcher that pins newly-spawned children to cores round-robin.

    On ``start()``, the parent process affinity is widened to include every
    core the workers may land on so spawned children inherit a usable mask.
    A polling thread then narrows each child to a single core from
    ``worker_cores`` as it appears. Once every worker core has been assigned,
    the parent is optionally pinned to ``parent_core`` to isolate it from
    the workers.
    """

    def __init__(
        self,
        worker_cores: list[int],
        parent_core: int | None = None,
        pid: int | None = None,
        poll_interval_s: float = 0.1,
    ) -> None:
        if not worker_cores:
            raise ValueError("worker_cores must contain at least one core")

        self.worker_cores = list(worker_cores)
        self.parent_core = parent_core
        self.pid = pid if pid is not None else os.getpid()
        self.poll_interval_s = poll_interval_s

        self._pinned: dict[int, int] = {}
        self._next_idx = 0
        self._parent_pinned = False
        self._original_affinity: set[int] | None = None

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._original_affinity = set(os.sched_getaffinity(0))

        # Give the parent (and its spawn-inherited children) access to every
        # core any worker might use. Each child is narrowed to one core once
        # the polling thread sees it.
        initial_mask = set(self.worker_cores)
        if self.parent_core is not None:
            initial_mask.add(self.parent_core)
        os.sched_setaffinity(0, initial_mask)

        print(
            f"  [+] CorePinner: parent={self.parent_core} "
            f"workers={self.worker_cores} (poll {self.poll_interval_s}s)"
        )

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

        if self._original_affinity is not None:
            try:
                os.sched_setaffinity(0, self._original_affinity)
            except OSError:
                pass

    def _run(self) -> None:
        parent = psutil.Process(self.pid)
        ncores = len(self.worker_cores)

        while not self._stop_event.is_set():
            try:
                children = parent.children(recursive=True)
            except psutil.NoSuchProcess:
                break

            for child in children:
                if child.pid in self._pinned:
                    continue
                core = self.worker_cores[self._next_idx % ncores]
                try:
                    child.cpu_affinity([core])
                    self._pinned[child.pid] = core
                    self._next_idx += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

            if (
                self.parent_core is not None
                and not self._parent_pinned
                and self._next_idx >= ncores
            ):
                try:
                    os.sched_setaffinity(0, {self.parent_core})
                    self._parent_pinned = True
                except OSError:
                    pass

            self._stop_event.wait(timeout=self.poll_interval_s)

    def assignments(self) -> dict[int, int]:
        """Return a copy of the current ``{pid: core}`` mapping."""
        return dict(self._pinned)
