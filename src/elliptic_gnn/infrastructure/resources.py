"""Resource profiling: wall-clock, CPU time, sampled RSS and CUDA memory.

Measurement semantics
---------------------
* **Wall-clock**: ``time.perf_counter`` difference.
* **CPU process time**: ``time.process_time`` difference (user + system, all threads of the process).
* **RSS**: sampled by a background thread every ``sample_interval_s``. ``peak_sampled_rss_bytes`` is
  the maximum of those samples; a short allocation spike between two samples can be missed, so it is
  a lower bound of the true continuous peak. ``os_peak_rss_bytes`` is the operating system's
  lifetime peak for the *whole process* (Windows ``peak_wset``), which is an upper bound for the
  measured window only if the process did nothing heavier before.
* **GPU**: ``torch.cuda.max_memory_allocated`` / ``max_memory_reserved`` after
  ``reset_peak_memory_stats``. The device is synchronised at the start and at the end of the window
  so that queued kernels are included. These are *caching-allocator* figures; memory used by the CUDA
  context and by other processes is not included.
* When no CUDA device is used, every GPU field is ``None`` (never ``0``).
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from types import TracebackType
from typing import Any, Self

__all__ = ["ResourceMonitor", "ResourceReport"]


@dataclass(frozen=True)
class ResourceReport:
    wall_time_s: float
    cpu_process_time_s: float
    rss_start_bytes: int
    rss_end_bytes: int
    peak_sampled_rss_bytes: int
    rss_samples: int
    sample_interval_s: float
    os_peak_rss_bytes: int | None
    gpu_device: str | None
    gpu_allocated_start_bytes: int | None
    gpu_allocated_end_bytes: int | None
    gpu_reserved_end_bytes: int | None
    gpu_peak_allocated_bytes: int | None
    gpu_peak_reserved_bytes: int | None
    gpu_synchronized: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResourceMonitor:
    """Context manager that measures one code block.

    >>> with ResourceMonitor(device="cpu") as mon:
    ...     _ = sum(range(1000))
    >>> mon.report.wall_time_s >= 0
    True
    """

    def __init__(self, *, device: str | None = None, sample_interval_s: float = 0.05) -> None:
        if sample_interval_s <= 0:
            raise ValueError("sample_interval_s must be positive")
        import psutil
        import torch

        self._torch = torch
        self._proc = psutil.Process()
        self.sample_interval_s = sample_interval_s
        self.device = self._resolve_device(device)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_rss = 0
        self._samples = 0
        self._report: ResourceReport | None = None

    def _resolve_device(self, device: str | None) -> str | None:
        if device is None or device == "cpu":
            return None
        if not device.startswith("cuda"):
            raise ValueError(f"unsupported device {device!r}")
        if not self._torch.cuda.is_available():
            raise RuntimeError(f"device {device!r} requested but CUDA is not available")
        return device

    @property
    def report(self) -> ResourceReport:
        if self._report is None:
            raise RuntimeError("the monitor has not finished; use it as a context manager")
        return self._report

    def _rss(self) -> int:
        return int(self._proc.memory_info().rss)

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.sample_interval_s):
            self._record(self._rss())

    def _record(self, rss: int) -> None:
        self._samples += 1
        self._peak_rss = max(self._peak_rss, rss)

    def __enter__(self) -> Self:
        torch = self._torch
        self._gpu_alloc_start: int | None = None
        if self.device is not None:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            self._gpu_alloc_start = int(torch.cuda.memory_allocated(self.device))
        self._rss_start = self._rss()
        self._record(self._rss_start)
        self._cpu0 = time.process_time()
        self._wall0 = time.perf_counter()
        self._thread = threading.Thread(target=self._sample_loop, name="rss-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        torch = self._torch
        if self.device is not None:
            torch.cuda.synchronize(self.device)
        wall = time.perf_counter() - self._wall0
        cpu = time.process_time() - self._cpu0
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        rss_end = self._rss()
        self._record(rss_end)
        mem = self._proc.memory_info()
        os_peak = getattr(mem, "peak_wset", None)
        gpu: dict[str, int | None] = dict.fromkeys(
            ("alloc_end", "reserved_end", "peak_alloc", "peak_reserved")
        )
        if self.device is not None:
            gpu = {
                "alloc_end": int(torch.cuda.memory_allocated(self.device)),
                "reserved_end": int(torch.cuda.memory_reserved(self.device)),
                "peak_alloc": int(torch.cuda.max_memory_allocated(self.device)),
                "peak_reserved": int(torch.cuda.max_memory_reserved(self.device)),
            }
        self._report = ResourceReport(
            wall_time_s=wall,
            cpu_process_time_s=cpu,
            rss_start_bytes=self._rss_start,
            rss_end_bytes=rss_end,
            peak_sampled_rss_bytes=self._peak_rss,
            rss_samples=self._samples,
            sample_interval_s=self.sample_interval_s,
            os_peak_rss_bytes=int(os_peak) if os_peak is not None else None,
            gpu_device=self.device,
            gpu_allocated_start_bytes=self._gpu_alloc_start,
            gpu_allocated_end_bytes=gpu["alloc_end"],
            gpu_reserved_end_bytes=gpu["reserved_end"],
            gpu_peak_allocated_bytes=gpu["peak_alloc"],
            gpu_peak_reserved_bytes=gpu["peak_reserved"],
            gpu_synchronized=self.device is not None,
        )
