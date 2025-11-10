import time
import math
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


WorkloadType = str  # "int" | "float" | "mixed"


def _int_workload(iterations: int = 10_000) -> int:
    """Perform an integer-heavy computation loop and return an accumulator.

    The function does a series of branchless integer arithmetic operations to
    keep the CPU ALUs busy and avoid frequent cache misses. The number of
    iterations is tuned to make one call non-trivial but fast.
    """
    acc = 0
    for i in range(iterations):
        acc = (acc * 1664525 + 1013904223) & 0xFFFFFFFF
        acc ^= (i * 2654435761) & 0xFFFFFFFF
    return acc


def _float_workload(iterations: int = 25_000) -> float:
    """Perform a floating-point heavy computation and return an accumulator.

    Uses numpy vectorized operations in small chunks to exercise FP units while
    keeping memory footprint small.
    """
    # Use a small vector to keep it cache-friendly
    x = np.linspace(0.001, 1.0, 128, dtype=np.float64)
    acc = 0.0
    for _ in range(iterations // 128):
        # Mix of transcendental and algebraic ops
        y = np.sin(x) * np.cos(x) + np.sqrt(x)
        z = np.log1p(y * 1.0001) + np.tanh(y)
        acc += float(np.sum(z))
        x = x * 1.000001 + 1e-12
    return acc


def _mixed_workload() -> float:
    """Alternate between integer and floating workloads for a mixed profile."""
    i_part = _int_workload(5_000)
    f_part = _float_workload(12_800)
    return i_part + f_part


def _select_worker(workload: WorkloadType) -> Callable[[], None]:
    if workload == "int":
        def run_once():
            _ = _int_workload()
        return run_once
    if workload == "float":
        def run_once():
            _ = _float_workload()
        return run_once
    if workload == "mixed":
        def run_once():
            _ = _mixed_workload()
        return run_once
    raise ValueError(f"Unknown workload: {workload}")


class BenchmarkRunner:
    """Runs CPU-bound workloads across multiple threads and computes scores.

    Usage:
        runner = BenchmarkRunner(workload="mixed", num_threads=0, duration_s=10)
        results = runner.run(progress_cb=...)  # blocking until done
    """

    def __init__(
        self,
        workload: WorkloadType,
        num_threads: int,
        duration_s: float,
    ) -> None:
        self.workload: WorkloadType = workload
        self.num_threads: int = max(0, num_threads)  # 0 => auto
        self.duration_s: float = max(0.5, float(duration_s))
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(
        self,
        progress_cb: Optional[Callable[[Dict[str, float]], None]] = None,
    ) -> Dict:
        """Run the benchmark and return a structured result dictionary.

        The progress callback is called from the main timing loop at ~10Hz with
        a dict containing elapsed seconds and total iterations.
        """
        worker_once = _select_worker(self.workload)

        target_threads = (
            (os_cpu_count() if self.num_threads == 0 else self.num_threads)
        )
        if target_threads < 1:
            target_threads = 1

        start_time = time.perf_counter()
        end_time = start_time + self.duration_s

        per_thread_counts: List[int] = [0 for _ in range(target_threads)]
        per_thread_ops: List[int] = [0 for _ in range(target_threads)]

        def worker_loop(thread_index: int) -> int:
            iterations = 0
            local_stop = self._stop_event
            while not local_stop.is_set():
                now = time.perf_counter()
                if now >= end_time:
                    break
                # One unit of work
                worker_once()
                iterations += 1
            per_thread_counts[thread_index] = iterations
            return iterations

        # Launch workers
        with ThreadPoolExecutor(max_workers=target_threads) as executor:
            futures = [executor.submit(worker_loop, i) for i in range(target_threads)]

            # Drive a simple progress ticker at ~10Hz
            last_report = 0.0
            while any(not f.done() for f in futures):
                if self._stop_event.is_set():
                    break
                now = time.perf_counter()
                elapsed = now - start_time
                if progress_cb and (elapsed - last_report) >= 0.1:
                    last_report = elapsed
                    progress_cb({
                        "elapsed": elapsed,
                        "iterations": sum(per_thread_counts),
                    })
                # Sleep briefly so we do not busy-spin
                time.sleep(0.03)

        total_elapsed = max(1e-9, time.perf_counter() - start_time)
        total_iterations = int(sum(per_thread_counts))
        ops_per_sec = total_iterations / total_elapsed
        per_thread_ops_sec = [c / total_elapsed for c in per_thread_counts]

        return {
            "workload": self.workload,
            "threads": target_threads,
            "duration_s": self.duration_s,
            "elapsed_s": total_elapsed,
            "per_thread_iterations": per_thread_counts,
            "total_iterations": total_iterations,
            "ops_per_sec": ops_per_sec,
            "per_thread_ops_per_sec": per_thread_ops_sec,
        }


def os_cpu_count() -> int:
    try:
        import os
        return os.cpu_count() or 1
    except Exception:
        return 1


