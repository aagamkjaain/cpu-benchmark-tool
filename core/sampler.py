import threading
import time
from typing import Callable, Dict, List, Optional

import psutil


class Sampler:
    """Background sampler for CPU usage and frequency using psutil.

    Periodically collects system-wide CPU utilization percentage and current
    CPU frequency (average across cores if available). Data is kept in-memory
    and can be retrieved for plotting.
    """

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = max(0.1, float(interval_s))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._timestamps: List[float] = []
        self._cpu_percent: List[float] = []
        self._cpu_freq_mhz: List[float] = []
        self._start_time: Optional[float] = None
        self._cb: Optional[Callable[[Dict[str, float]], None]] = None
        self._cpu_temp_c: List[float] = []

    def start(self, callback: Optional[Callable[[Dict[str, float]], None]] = None) -> None:
        self._cb = callback
        self._stop_event.clear()
        self._start_time = time.perf_counter()

        # Prime psutil.cpu_percent to avoid first-call artifact
        psutil.cpu_percent(interval=None)

        self._thread = threading.Thread(target=self._run, name="SamplerThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=self.interval_s * 2)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            ts = time.perf_counter()
            cpu = psutil.cpu_percent(interval=None)
            try:
                freq = psutil.cpu_freq()
                mhz = float(freq.current) if freq else 0.0
            except Exception:
                mhz = 0.0

            # Temperature (best-effort)
            cur_temp = 0.0
            try:
                temps = psutil.sensors_temperatures()
                if temps:
                    # Prefer common CPU labels
                    for key in ("coretemp", "k10temp", "cpu-thermal"):
                        if key in temps and temps[key]:
                            cur_temp = float(temps[key][0].current)
                            break
                    if cur_temp == 0.0:
                        # Fallback: pick first available sensor
                        first_list = next(iter(temps.values()))
                        if first_list:
                            cur_temp = float(first_list[0].current)
            except Exception:
                cur_temp = 0.0

            with self._lock:
                t0 = self._start_time or ts
                self._timestamps.append(ts - t0)
                self._cpu_percent.append(float(cpu))
                self._cpu_freq_mhz.append(mhz)
                self._cpu_temp_c.append(cur_temp)

            if self._cb:
                self._cb({"t": self._timestamps[-1], "cpu": cpu, "mhz": mhz, "temp": cur_temp})

            # Sleep for the configured interval
            time.sleep(self.interval_s)

    def get_series(self) -> Dict[str, List[float]]:
        with self._lock:
            return {
                "t": list(self._timestamps),
                "cpu": list(self._cpu_percent),
                "mhz": list(self._cpu_freq_mhz),
                "temp": list(self._cpu_temp_c),
            }


