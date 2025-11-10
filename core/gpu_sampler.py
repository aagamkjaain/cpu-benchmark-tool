import threading
import time
from typing import Callable, Dict, List, Optional

try:
    import pynvml  # nvidia-ml-py
    _NVML_AVAILABLE = True
except Exception:
    _NVML_AVAILABLE = False


class GPUSampler:
    """Collects NVIDIA GPU telemetry via NVML (util %, mem MB, temp, power)."""

    def __init__(self, interval_s: float = 1.0, device_index: int = 0) -> None:
        self.interval_s = max(0.2, float(interval_s))
        self.device_index = device_index
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cb: Optional[Callable[[Dict[str, float]], None]] = None
        self._t0: Optional[float] = None
        self._handle = None

        # series
        self.t: List[float] = []
        self.util: List[float] = []
        self.mem_mb: List[float] = []
        self.temp_c: List[float] = []
        self.power_w: List[float] = []

    @staticmethod
    def is_available() -> bool:
        return _NVML_AVAILABLE

    @staticmethod
    def device_count() -> int:
        if not _NVML_AVAILABLE:
            return 0
        try:
            pynvml.nvmlInit()
            n = pynvml.nvmlDeviceGetCount()
            pynvml.nvmlShutdown()
            return int(n)
        except Exception:
            return 0

    def start(self, callback: Optional[Callable[[Dict[str, float]], None]] = None) -> None:
        self._cb = callback
        self._stop.clear()
        self._t0 = time.perf_counter()
        if _NVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(int(self.device_index))
            except Exception:
                self._handle = None
        self._thread = threading.Thread(target=self._run, name="GPUSampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=self.interval_s * 2)
        if _NVML_AVAILABLE:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def _run(self) -> None:
        while not self._stop.is_set():
            ts = time.perf_counter()
            util = mem_mb = temp = power = 0.0
            if self._handle is not None:
                try:
                    u = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                    util = float(u.gpu)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                    mem_mb = float(mem.used) / (1024 * 1024)
                    temp = float(pynvml.nvmlDeviceGetTemperature(self._handle, pynvml.NVML_TEMPERATURE_GPU))
                    pw = pynvml.nvmlDeviceGetPowerUsage(self._handle)  # mW
                    power = float(pw) / 1000.0
                except Exception:
                    pass

            t_rel = (ts - (self._t0 or ts))
            self.t.append(t_rel)
            self.util.append(util)
            self.mem_mb.append(mem_mb)
            self.temp_c.append(temp)
            self.power_w.append(power)

            if self._cb:
                self._cb({"t": t_rel, "util": util, "mem_mb": mem_mb, "temp": temp, "power_w": power})

            time.sleep(self.interval_s)

    def get_series(self) -> Dict[str, List[float]]:
        return {
            "t": list(self.t),
            "util": list(self.util),
            "mem_mb": list(self.mem_mb),
            "temp": list(self.temp_c),
            "power_w": list(self.power_w),
        }


