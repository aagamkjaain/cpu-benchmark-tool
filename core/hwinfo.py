import os
import time
import platform
from typing import Dict, Any, Optional

try:
    import psutil
except Exception:
    psutil = None


def _read_file(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return None


def _read_rapl_energy() -> Optional[int]:
    """Read RAPL energy_uj counters across available powercap domains and sum.

    Returns energy in microjoules or None if not available.
    """
    base = "/sys/class/powercap"
    if not os.path.isdir(base):
        return None
    total = 0
    found = False
    try:
        for entry in os.listdir(base):
            path = os.path.join(base, entry)
            # look for intel-rapl domains
            if "intel-rapl" in entry:
                for sub in os.listdir(path):
                    energy_file = os.path.join(path, sub, "energy_uj")
                    if os.path.isfile(energy_file):
                        val = _read_file(energy_file)
                        if val and val.isdigit():
                            total += int(val)
                            found = True
    except Exception:
        return None
    return total if found else None


def measure_power_draw(duration_s: float = 1.0) -> Dict[str, Any]:
    """Best-effort CPU package power draw measure using RAPL (microjoules).

    Returns dict with keys: watts (float or None), raw_start, raw_end, duration_s.
    """
    start = _read_rapl_energy()
    t0 = time.perf_counter()
    time.sleep(max(0.1, float(duration_s)))
    t1 = time.perf_counter()
    end = _read_rapl_energy()
    result = {"duration_s": t1 - t0, "raw_start": start, "raw_end": end, "watts": None}
    if start is not None and end is not None and end >= start:
        # energy in microjoules -> joules
        joules = (end - start) / 1e6
        watts = joules / (t1 - t0) if (t1 - t0) > 0 else None
        result["watts"] = float(watts) if watts is not None else None
    return result


def get_cache_info() -> Dict[str, str]:
    caches = {}
    base = "/sys/devices/system/cpu/cpu0/cache"
    try:
        if os.path.isdir(base):
            for idx in os.listdir(base):
                if not idx.startswith("index"):
                    continue
                p = os.path.join(base, idx)
                size = _read_file(os.path.join(p, "size")) or ""
                typ = _read_file(os.path.join(p, "type")) or ""
                level = _read_file(os.path.join(p, "level")) or ""
                name = f"L{level} {typ}" if level else idx
                caches[name] = size
    except Exception:
        pass
    return caches


def detect_throttling() -> Dict[str, Any]:
    """Best-effort detection of thermal throttling indicators.

    Returns dict with booleans and messages.
    """
    out = {"throttled": False, "reasons": []}
    # Look for kernel messages in dmesg containing throttle (non-invasive, may not exist)
    try:
        with os.popen("dmesg --since '1 hour ago' 2>/dev/null") as p:
            d = p.read().lower()
            if "throttl" in d or "thermal" in d:
                out["throttled"] = True
                out["reasons"].append("kernel messages mention throttling/thermal events")
    except Exception:
        pass

    # Look for thermal throttle sysfs entries
    try:
        for cpu in os.listdir("/sys/devices/system/cpu"):
            if cpu.startswith("cpu") and cpu[3:].isdigit():
                tt = f"/sys/devices/system/cpu/{cpu}/thermal_throttle"
                if os.path.isdir(tt):
                    out["throttled"] = True
                    out["reasons"].append(f"{cpu} reports thermal_throttle")
    except Exception:
        pass

    return out


def get_cpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    # Basic platform info
    info["platform"] = platform.platform()
    info["machine"] = platform.machine()

    # Parse /proc/cpuinfo for model name
    model = None
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name") or line.lower().startswith("cpu model"):
                    parts = line.split(":", 1)
                    if len(parts) == 2:
                        model = parts[1].strip()
                        break
    except Exception:
        model = None
    info["model_name"] = model or platform.processor() or "Unknown"

    # Core/thread counts
    try:
        if psutil:
            info["logical_cores"] = psutil.cpu_count(logical=True) or 1
            info["physical_cores"] = psutil.cpu_count(logical=False) or info["logical_cores"]
        else:
            info["logical_cores"] = os.cpu_count() or 1
            info["physical_cores"] = info["logical_cores"]
    except Exception:
        info["logical_cores"] = os.cpu_count() or 1
        info["physical_cores"] = info["logical_cores"]

    # Frequency info
    try:
        if psutil:
            freq = psutil.cpu_freq()
            if freq:
                info["min_freq_mhz"] = float(freq.min or 0.0)
                info["max_freq_mhz"] = float(freq.max or 0.0)
                info["current_freq_mhz"] = float(freq.current or 0.0)
            else:
                info["min_freq_mhz"] = info["max_freq_mhz"] = info["current_freq_mhz"] = None
        else:
            info["min_freq_mhz"] = info["max_freq_mhz"] = info["current_freq_mhz"] = None
    except Exception:
        info["min_freq_mhz"] = info["max_freq_mhz"] = info["current_freq_mhz"] = None

    # Cache info
    info["caches"] = get_cache_info()

    # Power draw (best-effort)
    info["power"] = measure_power_draw(duration_s=0.8)

    # Thermal sensors (best-effort)
    temps = {}
    try:
        if psutil:
            st = psutil.sensors_temperatures()
            for k, v in (st or {}).items():
                if v:
                    temps[k] = float(v[0].current)
    except Exception:
        pass
    info["temperatures"] = temps

    # Thermal throttling indicators
    info["throttling"] = detect_throttling()

    return info
