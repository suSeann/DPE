import json
import threading
import time

import torch
try:
    import pynvml
    pynvml.nvmlInit()
    _PYNVML = True
except Exception:
    _PYNVML = False

try:
    import psutil
    _PSUTIL = True
except Exception:
    _PSUTIL = False


GPU_INDEX = 0
SAMPLE_INTERVAL_S = 0.5


def gpu_static_info():
    """One-shot static GPU/driver/CUDA info for the metrics file header."""
    info = {
        "torch_cuda_available": torch.cuda.is_available(),
        "pynvml_available":     _PYNVML,
        "psutil_available":     _PSUTIL,
    }
    if torch.cuda.is_available():
        try:
            info["torch_device_name"] = torch.cuda.get_device_name(GPU_INDEX)
        except Exception:
            pass
    if _PYNVML:
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(GPU_INDEX)
            name = pynvml.nvmlDeviceGetName(h)
            info["gpu_name"] = name.decode() if isinstance(name, bytes) else name
            info["vram_total_mb"] = pynvml.nvmlDeviceGetMemoryInfo(h).total / 1024**2
            drv = pynvml.nvmlSystemGetDriverVersion()
            info["driver_version"] = drv.decode() if isinstance(drv, bytes) else drv
            try:
                info["power_limit_w"] = pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000.0
            except Exception:
                info["power_limit_w"] = None
        except Exception as e:
            info["pynvml_error"] = str(e)
    return info


class MetricsSampler:
    def __init__(self, tag="", interval=SAMPLE_INTERVAL_S):
        self.tag = tag
        self.interval = interval
        self.series = []
        self.summary = {}
        self._stop= threading.Event()
        self._thread = None
        self._t0 = None

    def _poll_once(self):
        sample = {"t": time.time() - self._t0}
        if _PYNVML:
            try:
                h = pynvml.nvmlDeviceGetHandleByIndex(GPU_INDEX)
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                sample["vram_used_mb"]= mem.used / 1024**2
                try:
                    sample["gpu_util_pct"] = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                except Exception:
                    sample["gpu_util_pct"] = None
                try:
                    sample["power_w"] = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
                except Exception:
                    sample["power_w"] = None
                try:
                    sample["temp_c"] = pynvml.nvmlDeviceGetTemperature(
                        h, pynvml.NVML_TEMPERATURE_GPU)
                except Exception:
                    sample["temp_c"] = None
            except Exception:
                pass
        if _PSUTIL:
            try:
                sample["cpu_pct"]     = psutil.cpu_percent(interval=None)
                sample["ram_used_mb"] = psutil.virtual_memory().used / 1024**2
            except Exception:
                pass
        self.series.append(sample)

    def _loop(self):
        if _PSUTIL:
            psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self._poll_once()
        self.summary = self._summarise()
        return False

    def _summarise(self):
        dur = (self.series[-1]["t"] - self.series[0]["t"]) if len(self.series) > 1 else 0.0

        def col(key):
            return [s[key] for s in self.series if s.get(key) is not None]

        def mean(xs): return (sum(xs) / len(xs)) if xs else None
        def peak(xs): return max(xs) if xs else None

        energy_wh = None
        pw = [(s["t"], s["power_w"]) for s in self.series if s.get("power_w") is not None]
        if len(pw) > 1:
            joules = 0.0
            for (t0, p0), (t1, p1) in zip(pw, pw[1:]):
                joules += (p0 + p1) / 2.0 * (t1 - t0)
            energy_wh = joules / 3600.0

        return {
            "tag":               self.tag,
            "duration_s":        dur,
            "n_samples":         len(self.series),
            "sample_interval":   self.interval,
            "vram_used_peak_mb": peak(col("vram_used_mb")),
            "vram_used_mean_mb": mean(col("vram_used_mb")),
            "gpu_util_mean_pct": mean(col("gpu_util_pct")),
            "gpu_util_peak_pct": peak(col("gpu_util_pct")),
            "power_mean_w":      mean(col("power_w")),
            "power_peak_w":      peak(col("power_w")),
            "energy_wh":         energy_wh,
            "temp_mean_c":       mean(col("temp_c")),
            "temp_peak_c":       peak(col("temp_c")),
            "cpu_mean_pct":      mean(col("cpu_pct")),
            "ram_used_peak_mb":  peak(col("ram_used_mb")),
        }


def write_metrics_sidecar(path, session_header, rows):
    with open(path, "w") as f:
        f.write(json.dumps({"_session": session_header}, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
