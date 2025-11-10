import json
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import os
import sys
# Ensure project root (parent of this file's directory) is on sys.path for local imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.benchmark import BenchmarkRunner, os_cpu_count
from core.sampler import Sampler
from core.gpu_sampler import GPUSampler
from core.hwinfo import get_cpu_info
from utils.helpers import format_seconds, save_json, human_number, append_history, load_json


class BenchmarkApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("CPU Benchmark Tool")
        self.geometry("1000x650")
        self.minsize(900, 600)

        # Dark theme styling with ttk
        self._configure_theme()

        self._runner: BenchmarkRunner | None = None
        self._sampler = Sampler(interval_s=0.5)
        self._gpu_sampler: GPUSampler | None = None
        self._ui_state_running = False
        self._result: dict | None = None

        self._theme = "dark"
        self._build_ui()
        self._after_id = None
        # Restore last settings
        self._restore_settings()

    def _configure_theme(self) -> None:
        try:
            self.tk.call("tk", "scaling", 1.2)
        except Exception:
            pass

        style = ttk.Style(self)
        # Use clam or default theme
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # Palette
        if getattr(self, "_theme", "dark") == "dark":
            bg = "#121316"; panel = "#1e1f22"; fg = "#e0e0e0"; accent = "#5aa7ff"; grid = "#3a3d45"
        else:
            bg = "#f5f6f8"; panel = "#ffffff"; fg = "#222"; accent = "#2563eb"; grid = "#c9ced6"

        self.configure(bg=bg)
        style.configure("TFrame", background=bg)
        style.configure("Card.TFrame", background=panel)
        style.configure("TLabel", background=bg, foreground=fg)
        style.configure("Card.TLabel", background=panel, foreground=fg)
        style.configure("TButton", background=accent, foreground="#ffffff")
        style.map("TButton", background=[("active", accent)])
        style.configure("TCombobox", fieldbackground=panel, background=panel, foreground=fg)
        style.configure("Horizontal.TScale", background=bg)
        self._palette = {"bg": bg, "panel": panel, "fg": fg, "accent": accent, "grid": grid}

    def _build_ui(self) -> None:
        root = ttk.Frame(self)
        root.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        # Top controls
        controls = ttk.Frame(root, style="Card.TFrame")
        controls.pack(fill=tk.X, pady=(0, 12))

        # Workload selector
        ttk.Label(controls, text="Workload:").grid(row=0, column=0, padx=8, pady=10, sticky="w")
        self.var_workload = tk.StringVar(value="mixed")
        self.cmb_workload = ttk.Combobox(controls, textvariable=self.var_workload, values=["int", "float", "mixed", "gpu-telemetry"], state="readonly", width=14)
        self.cmb_workload.grid(row=0, column=1, padx=8, pady=10, sticky="w")
        self.cmb_workload.bind("<<ComboboxSelected>>", lambda e: self._on_workload_change())

        # Profile presets (Quick/Stress/Extreme)
        ttk.Label(controls, text="Profile:").grid(row=0, column=2, padx=8, pady=10, sticky="w")
        self.var_profile = tk.StringVar(value="Custom")
        self.cmb_profile = ttk.Combobox(controls, textvariable=self.var_profile,
                                        values=["Quick Test (30s)", "Stress Test (5m)", "Extreme Load (15m)", "Custom"],
                                        state="readonly", width=18)
        self.cmb_profile.grid(row=0, column=3, padx=8, pady=10, sticky="w")
        self.cmb_profile.bind("<<ComboboxSelected>>", lambda e: self._on_profile_change())

        # Threads selector
        ttk.Label(controls, text="Threads:").grid(row=0, column=4, padx=8, pady=10, sticky="w")
        self.var_threads_mode = tk.StringVar(value="auto")
        self.cmb_threads_mode = ttk.Combobox(controls, textvariable=self.var_threads_mode, values=["auto", "custom"], state="readonly", width=10)
        self.cmb_threads_mode.grid(row=0, column=5, padx=8, pady=10, sticky="w")
        self.var_threads = tk.IntVar(value=max(1, os_cpu_count()))
        self.spn_threads = ttk.Spinbox(controls, from_=1, to=128, textvariable=self.var_threads, width=7, state="disabled")
        self.spn_threads.grid(row=0, column=6, padx=8, pady=10, sticky="w")
        self.cmb_threads_mode.bind("<<ComboboxSelected>>", self._on_threads_mode)

        # GPU index selector (shown for gpu-telemetry)
        ttk.Label(controls, text="GPU Index:").grid(row=0, column=7, padx=8, pady=10, sticky="w")
        self.var_gpu_index = tk.IntVar(value=0)
        self.spn_gpu_index = ttk.Spinbox(controls, from_=0, to=7, textvariable=self.var_gpu_index, width=7, state="disabled")
        self.spn_gpu_index.grid(row=0, column=8, padx=8, pady=10, sticky="w")

        # Duration input
        ttk.Label(controls, text="Duration (s):").grid(row=0, column=9, padx=8, pady=10, sticky="w")
        self.var_duration = tk.DoubleVar(value=10.0)
        self.spn_duration = ttk.Spinbox(controls, from_=1.0, to=3600.0, increment=1.0, textvariable=self.var_duration, width=10)
        self.spn_duration.grid(row=0, column=10, padx=8, pady=10, sticky="w")

        # Start/Stop button
        self.btn_start = ttk.Button(controls, text="Start", command=self._on_start)
        self.btn_start.grid(row=0, column=11, padx=12, pady=10)
        self.btn_stop = ttk.Button(controls, text="Stop", command=self._on_stop, state="disabled")
        self.btn_stop.grid(row=0, column=12, padx=8, pady=10)

        # Hardware info and comparison
        self.btn_hwinfo = ttk.Button(controls, text="Hardware Info", command=self._show_hwinfo)
        self.btn_hwinfo.grid(row=0, column=13, padx=8, pady=10)
        self.btn_compare = ttk.Button(controls, text="Compare", command=self._on_compare)
        self.btn_compare.grid(row=0, column=14, padx=8, pady=10)

        # Theme toggle
        self.btn_theme = ttk.Button(controls, text="Toggle Theme", command=self._toggle_theme)
        self.btn_theme.grid(row=0, column=15, padx=8, pady=10)

        for i in range(12):
            controls.grid_columnconfigure(i, weight=0)
        controls.grid_columnconfigure(12, weight=1)

        # Middle: Plots and results
        middle = ttk.Frame(root)
        middle.pack(fill=tk.BOTH, expand=True)

        # Left panel: live plots
        plots_frame = ttk.Frame(middle, style="Card.TFrame")
        plots_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        self.figure = Figure(figsize=(6, 4), dpi=100, facecolor=self._palette["panel"])
        self.ax_cpu = self.figure.add_subplot(311)
        self.ax_freq = self.figure.add_subplot(312)
        self.ax_temp = self.figure.add_subplot(313)
        for ax in (self.ax_cpu, self.ax_freq, self.ax_temp):
            ax.set_facecolor(self._palette["bg"])
            ax.tick_params(colors=self._palette["fg"])
            for spine in ax.spines.values():
                spine.set_color(self._palette["grid"])
        self.ax_cpu.set_title("CPU Usage (%)", color=self._palette["fg"])
        self.ax_freq.set_title("CPU Frequency (MHz)", color=self._palette["fg"])
        self.ax_temp.set_title("CPU Temperature (°C)", color=self._palette["fg"])
        self.ax_cpu.set_ylim(0, 100)
        self.cpu_line, = self.ax_cpu.plot([], [], color=self._palette["accent"], linewidth=1.8)
        self.freq_line, = self.ax_freq.plot([], [], color="#f1c24e", linewidth=1.8)
        self.temp_line, = self.ax_temp.plot([], [], color="#ef4444", linewidth=1.8)

        self.canvas = FigureCanvasTkAgg(self.figure, master=plots_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        try:
            self.figure.tight_layout(pad=1.2)
        except Exception:
            pass

        # Right panel: status and results
        side_frame = ttk.Frame(middle)
        side_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)

        # Status log
        log_frame = ttk.Frame(side_frame, style="Card.TFrame")
        log_frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(log_frame, text="Status Log", style="Card.TLabel").pack(anchor="w", padx=10, pady=(8, 4))
        self.txt_log = tk.Text(log_frame, height=12, bg="#121316", fg="#cfd2d6", insertbackground="#cfd2d6")
        self.txt_log.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        # Results panel
        result_frame = ttk.Frame(side_frame, style="Card.TFrame")
        result_frame.pack(fill=tk.BOTH, expand=False, pady=(8, 0))
        ttk.Label(result_frame, text="Results", style="Card.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(8, 4))

        self.var_summary = tk.StringVar(value="Awaiting run...")
        self.lbl_summary = ttk.Label(result_frame, textvariable=self.var_summary, style="Card.TLabel", justify=tk.LEFT)
        self.lbl_summary.grid(row=1, column=0, columnspan=2, sticky="w", padx=10, pady=(0, 10))

        # Bottom: summary chart placeholder
        bottom = ttk.Frame(root)
        bottom.pack(fill=tk.BOTH, expand=False, pady=(12, 0))
        self.figure_summary = Figure(figsize=(6, 2.2), dpi=100, facecolor=self._palette["panel"])
        self.ax_summary = self.figure_summary.add_subplot(111)
        self.ax_summary.set_facecolor(self._palette["bg"])
        self.ax_summary.tick_params(colors=self._palette["fg"])
        for spine in self.ax_summary.spines.values():
            spine.set_color(self._palette["grid"])
        self.ax_summary.set_title("Throughput (ops/sec per thread)", color=self._palette["fg"])
        self.canvas_summary = FigureCanvasTkAgg(self.figure_summary, master=bottom)
        self.canvas_summary.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Export buttons
        export_frame = ttk.Frame(bottom)
        export_frame.pack(fill=tk.X, expand=False, pady=(6, 0))
        ttk.Button(export_frame, text="Export Live Plots", command=self._export_live_plots).pack(side=tk.LEFT, padx=6)
        ttk.Button(export_frame, text="Export Summary", command=self._export_summary_plot).pack(side=tk.LEFT, padx=6)

    def _toggle_theme(self) -> None:
        self._theme = "light" if self._theme == "dark" else "dark"
        self._configure_theme()
        # Re-apply plot styles
        for ax in (self.ax_cpu, self.ax_freq, self.ax_temp):
            ax.set_facecolor(self._palette["bg"])
            ax.tick_params(colors=self._palette["fg"])
            for spine in ax.spines.values():
                spine.set_color(self._palette["grid"])
        self.figure.set_facecolor(self._palette["panel"])
        self.ax_cpu.set_title("CPU Usage (%)", color=self._palette["fg"])
        self.ax_freq.set_title("CPU Frequency (MHz)", color=self._palette["fg"])
        self.ax_temp.set_title("CPU Temperature (°C)", color=self._palette["fg"])
        self.figure_summary.set_facecolor(self._palette["panel"])
        self.ax_summary.set_facecolor(self._palette["bg"])
        self.ax_summary.tick_params(colors=self._palette["fg"])
        for spine in self.ax_summary.spines.values():
            spine.set_color(self._palette["grid"])
        self.ax_summary.set_title("Throughput (ops/sec per thread)", color=self._palette["fg"])
        try:
            self.figure.tight_layout(pad=1.2)
        except Exception:
            pass
        self.canvas.draw()
        self.canvas_summary.draw_idle()

    def _on_threads_mode(self, _evt=None) -> None:
        mode = self.var_threads_mode.get()
        self.spn_threads.configure(state=("normal" if mode == "custom" else "disabled"))

    def _on_workload_change(self) -> None:
        wl = self.var_workload.get()
        # Enable GPU index only for GPU telemetry
        self.spn_gpu_index.configure(state=("normal" if wl == "gpu-telemetry" else "disabled"))
        # Disable thread controls for GPU telemetry
        is_gpu = (wl == "gpu-telemetry")
        self.cmb_threads_mode.configure(state=("disabled" if is_gpu else "readonly"))
        self.spn_threads.configure(state=("disabled" if is_gpu else ("normal" if self.var_threads_mode.get()=="custom" else "disabled")))

    def _on_profile_change(self) -> None:
        p = self.var_profile.get()
        if p.startswith("Quick"):
            self.var_duration.set(30.0)
            self.var_workload.set("mixed")
            self.var_threads_mode.set("auto")
            self._on_threads_mode()
        elif p.startswith("Stress"):
            self.var_duration.set(300.0)
            self.var_workload.set("mixed")
            self.var_threads_mode.set("auto")
            self._on_threads_mode()
        elif p.startswith("Extreme"):
            self.var_duration.set(900.0)
            self.var_workload.set("mixed")
            # encourage using all threads
            self.var_threads_mode.set("auto")
            self._on_threads_mode()
        else:
            # Custom - do nothing
            pass

    def _show_hwinfo(self) -> None:
        self._append_log("Gathering hardware info (may take a second)...")
        try:
            info = get_cpu_info()
        except Exception as e:
            self._append_log(f"Failed to get hardware info: {e}")
            return

        # Display in a simple popup
        top = tk.Toplevel(self)
        top.title("Hardware Info")
        top.geometry("700x500")
        txt = tk.Text(top, wrap=tk.NONE)
        txt.pack(fill=tk.BOTH, expand=True)
        import json as _json
        pretty = _json.dumps(info, indent=2)
        txt.insert(tk.END, pretty)
        txt.configure(state=tk.DISABLED)
        self._append_log("Hardware info displayed.")

    def _load_reference_data(self):
        # Bundle location
        try:
            data = load_json("data/reference_systems.json", default=[])
            if not isinstance(data, list):
                return []
            return data
        except Exception:
            return []

    def _on_compare(self) -> None:
        # Compare last saved results (results/last_run.json) or current result
        try:
            if self._result:
                res = self._result
            else:
                res = load_json("results/last_run.json", default={}).get("result", {})
        except Exception:
            res = {}
        if not res:
            self._append_log("No result available to compare. Run a benchmark first.")
            return
        self._compare_to_reference(res)

    def _compare_to_reference(self, result: dict) -> None:
        refs = self._load_reference_data()
        if not refs:
            self._append_log("No reference dataset found (data/reference_systems.json).")
            return
        # Compute normalized metric: ops_per_sec per logical core (if available)
        ops = float(result.get("ops_per_sec", 0.0))
        threads = int(result.get("threads", os_cpu_count()))
        metric = ops / max(1, threads)

        best = None
        best_score = None
        for r in refs:
            r_ops = float(r.get("ops_per_sec_per_core", 0.0))
            if r_ops <= 0:
                continue
            ratio = metric / r_ops
            # closeness to 1.0
            score = abs(1.0 - ratio)
            if best is None or score < best_score:
                best = r
                best_score = score

        if best is None:
            self._append_log("Reference dataset contained no valid entries.")
            return

        ratio = metric / float(best.get("ops_per_sec_per_core", 1.0))
        perc = ratio * 100.0
        name = best.get("name", "Unknown")
        self._append_log(f"Comparison: matched reference '{name}' (per-core ops). Your system: {perc:.1f}% of reference)")
        # Also show popup with short table
        top = tk.Toplevel(self)
        top.title("Comparison Result")
        txt = tk.Text(top, height=8)
        txt.pack(fill=tk.BOTH, expand=True)
        txt.insert(tk.END, f"Reference: {name}\n")
        txt.insert(tk.END, f"Your per-core ops: {metric:.2f}\n")
        txt.insert(tk.END, f"Reference per-core ops: {best.get('ops_per_sec_per_core'):.2f}\n")
        txt.insert(tk.END, f"Percent of reference: {perc:.1f}%\n")
        txt.configure(state=tk.DISABLED)

    def _append_log(self, text: str) -> None:
        self.txt_log.insert(tk.END, f"{text}\n")
        self.txt_log.see(tk.END)

    def _on_start(self) -> None:
        if self._ui_state_running:
            return
        workload = self.var_workload.get()
        duration = float(self.var_duration.get())
        if self.var_threads_mode.get() == "custom":
            threads = max(1, int(self.var_threads.get()))
        else:
            threads = 0  # auto

        self._append_log(f"Starting benchmark: workload={workload}, threads={'auto' if threads==0 else threads}, duration={duration}s")
        self._ui_state_running = True
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self._result = None
        self.var_summary.set("Running...")

        # Reset plots
        self.cpu_line.set_data([], [])
        self.freq_line.set_data([], [])
        self.canvas.draw_idle()

        if workload == "gpu-telemetry":
            # Start GPU sampler only
            self._gpu_sampler = GPUSampler(interval_s=0.5, device_index=int(self.var_gpu_index.get()))
            self._gpu_sampler.start(callback=None)
            # also start CPU sampler to keep axes logic simple? Not needed.
        else:
            # Start CPU sampler
            self._sampler = Sampler(interval_s=0.5)
            self._sampler.start(callback=None)
            # Launch CPU runner in worker thread
            self._runner = BenchmarkRunner(workload=workload, num_threads=threads, duration_s=duration)
            t = threading.Thread(target=self._run_benchmark_thread, daemon=True)
            t.start()

        # Start UI update loop
        self._schedule_plot_update()
        # Save settings
        self._save_settings()

    def _on_stop(self) -> None:
        if not self._ui_state_running:
            return
        self._append_log("Stopping...")
        if self._runner:
            self._runner.stop()
        try:
            self._sampler.stop()
        except Exception:
            pass
        if self._gpu_sampler:
            self._gpu_sampler.stop()
        self._ui_state_running = False
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")

    def _run_benchmark_thread(self) -> None:
        assert self._runner is not None
        try:
            result = self._runner.run(progress_cb=self._on_progress)
        except Exception as e:
            self._append_log(f"Error: {e}")
            self._ui_state_running = False
            self._runner = None
            return
        finally:
            # Ensure sampler stops
            self._sampler.stop()

        self._result = result
        self._ui_state_running = False
        self.after(0, self._on_benchmark_finished)

    def _on_progress(self, data: dict) -> None:
        # This may be called from worker; schedule on main thread if needed
        self.after(0, lambda: self._append_log(
            f"t={data['elapsed']:.1f}s iterations={human_number(data['iterations'])}"
        ))

    def _schedule_plot_update(self) -> None:
        self._update_plots()
        if self._ui_state_running:
            # Update plots every 2 seconds for a smoother real-time feel
            self._after_id = self.after(2000, self._schedule_plot_update)

    def _update_plots(self) -> None:
        wl = self.var_workload.get()
        if wl == "gpu-telemetry" and self._gpu_sampler is not None:
            series = self._gpu_sampler.get_series()
            t = series.get("t", [])
            cpu = series.get("util", [])  # reuse cpu axis for GPU util
            mhz = series.get("mem_mb", [])  # reuse freq axis for memory MB
            temp = series.get("temp", [])
            self.ax_cpu.set_title("GPU Utilization (%)", color=self._palette["fg"])
            self.ax_freq.set_title("GPU Memory (MB)", color=self._palette["fg"])
            self.ax_temp.set_title("GPU Temperature (°C)", color=self._palette["fg"])
        else:
            series = self._sampler.get_series()
            t = series.get("t", [])
            cpu = series.get("cpu", [])
            mhz = series.get("mhz", [])
            temp = series.get("temp", [])
            self.ax_cpu.set_title("CPU Usage (%)", color=self._palette["fg"])
            self.ax_freq.set_title("CPU Frequency (MHz)", color=self._palette["fg"])
            self.ax_temp.set_title("CPU Temperature (°C)", color=self._palette["fg"])

        if len(t) >= 1:
            self.cpu_line.set_data(t, cpu)
            self.freq_line.set_data(t, mhz)
            self.temp_line.set_data(t, temp)

            # X limits
            t0 = t[0] if len(t) > 0 else 0.0
            t1 = t[-1] if len(t) > 0 else 1.0
            if t1 <= t0:
                t1 = t0 + 1.0
            for ax in (self.ax_cpu, self.ax_freq, self.ax_temp):
                ax.set_xlim(max(0, t0), t1 + 0.1)

            # CPU/GPU util y-limit stays 0..100
            self.ax_cpu.set_ylim(0, 100)

            # Second axis y-limits (CPU MHz or GPU MB) with padding
            if len(mhz) >= 1:
                mn, mx = min(mhz), max(mhz)
                if mn == mx:
                    pad = 50 if wl != "gpu-telemetry" else 100
                    mn, mx = mn - pad, mx + pad
                self.ax_freq.set_ylim(max(0, mn - 50), mx + 50)

            # Temp y-limits with padding if data present
            if len(temp) >= 1:
                mn, mx = min(temp), max(temp)
                if mn == mx:
                    mn, mx = mn - 2, mx + 2
                self.ax_temp.set_ylim(max(0, mn - 5), mx + 5)

        self.canvas.draw_idle()

    def _on_benchmark_finished(self) -> None:
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")

        if not self._result:
            self._append_log("No results produced.")
            return

        result = self._result
        # Compute average CPU and freq during run
        series = self._sampler.get_series()
        avg_cpu = sum(series.get("cpu", [0.0])) / max(1, len(series.get("cpu", [])))
        avg_mhz = sum(series.get("mhz", [0.0])) / max(1, len(series.get("mhz", [])))

        summary = (
            f"Workload: {result['workload']}\n"
            f"Threads: {result['threads']}\n"
            f"Duration: {format_seconds(result['duration_s'])} (elapsed {format_seconds(result['elapsed_s'])})\n"
            f"Total iterations: {human_number(result['total_iterations'])}\n"
            f"Throughput: {human_number(result['ops_per_sec'])} ops/sec\n"
            f"Avg CPU: {avg_cpu:.1f}% | Avg Freq: {avg_mhz:.0f} MHz"
        )
        self.var_summary.set(summary)
        self._append_log("Benchmark finished.")

        # Draw summary bar chart
        self.ax_summary.clear()
        self.ax_summary.set_facecolor(self._palette["bg"])
        self.ax_summary.tick_params(colors=self._palette["fg"])
        for spine in self.ax_summary.spines.values():
            spine.set_color(self._palette["grid"])
        self.ax_summary.set_title("Throughput (ops/sec per thread)", color=self._palette["fg"])

        per_thread = result.get("per_thread_ops_per_sec", [])
        if per_thread:
            x = list(range(1, len(per_thread) + 1))
            self.ax_summary.bar(x, per_thread, color="#4e9af1")
            self.ax_summary.set_xlabel("Thread", color="#e0e0e0")
            self.ax_summary.set_ylabel("ops/sec", color="#e0e0e0")
        self.canvas_summary.draw_idle()

        # Save results JSON
        payload = {
            "result": result,
            "metrics": {
                "avg_cpu_percent": avg_cpu,
                "avg_freq_mhz": avg_mhz,
            },
            "series": series,
            "timestamp": time.time(),
        }
        path = "results/last_run.json"
        try:
            save_json(path, payload)
            self._append_log(f"Saved results to {path}")
        except Exception as e:
            self._append_log(f"Failed to save results: {e}")

        # Auto-compare to bundled reference dataset and append short summary
        try:
            self._compare_to_reference(result)
        except Exception:
            pass

    def _save_settings(self) -> None:
        try:
            data = {
                "workload": self.var_workload.get(),
                "threads_mode": self.var_threads_mode.get(),
                "threads": int(self.var_threads.get()),
                "duration": float(self.var_duration.get()),
                "theme": self._theme,
            }
            save_json("results/last_settings.json", data)
        except Exception:
            pass

    def _restore_settings(self) -> None:
        data = load_json("results/last_settings.json", default=None)
        if not isinstance(data, dict):
            return
        try:
            self.var_workload.set(data.get("workload", "mixed"))
            self.var_threads_mode.set(data.get("threads_mode", "auto"))
            self.var_threads.set(int(data.get("threads", max(1, os_cpu_count()))))
            self.var_duration.set(float(data.get("duration", 10.0)))
            theme = data.get("theme", "dark")
            if theme != self._theme:
                self._theme = theme
                self._configure_theme()
        except Exception:
            pass

    def _export_live_plots(self) -> None:
        try:
            out = f"results/live_{int(time.time())}.png"
            self.figure.savefig(out, dpi=120, facecolor=self.figure.get_facecolor(), bbox_inches="tight")
            self._append_log(f"Exported live plots to {out}")
        except Exception as e:
            self._append_log(f"Export failed: {e}")

    def _export_summary_plot(self) -> None:
        try:
            out = f"results/summary_{int(time.time())}.png"
            self.figure_summary.savefig(out, dpi=120, facecolor=self.figure_summary.get_facecolor(), bbox_inches="tight")
            self._append_log(f"Exported summary plot to {out}")
        except Exception as e:
            self._append_log(f"Export failed: {e}")

        # Append to history and draw comparison of last N runs (overall ops/sec)
        try:
            # Use the last saved run (results/last_run.json) when available
            last = load_json("results/last_run.json", default=None)
            if isinstance(last, dict) and "result" in last:
                payload = last
                result = last["result"]
                hist = append_history("results/history.json", {
                    "timestamp": payload.get("timestamp", time.time()),
                    "workload": result.get("workload"),
                    "threads": result.get("threads"),
                    "ops_per_sec": result.get("ops_per_sec"),
                    "duration_s": result.get("duration_s"),
                })
            else:
                # Fallback: still append a minimal record so history exists
                hist = append_history("results/history.json", {
                    "timestamp": time.time(),
                    "workload": None,
                    "threads": None,
                    "ops_per_sec": 0.0,
                    "duration_s": 0.0,
                })
            # Overlay a small inset showing recent runs
            self.ax_summary2 = self.ax_summary.inset_axes([0.65, 0.55, 0.33, 0.4])
            self.ax_summary2.set_facecolor(self._palette["bg"])
            self.ax_summary2.tick_params(colors=self._palette["fg"], labelsize=8)
            for spine in self.ax_summary2.spines.values():
                spine.set_color(self._palette["grid"])
            labels = [f"{h.get('workload','')}\n{h.get('threads','')}t" for h in hist[-6:]]
            vals = [h.get("ops_per_sec", 0.0) for h in hist[-6:]]
            self.ax_summary2.bar(range(len(vals)), vals, color=self._palette["accent"])
            self.ax_summary2.set_title("Recent Runs", color=self._palette["fg"], fontsize=9)
            self.ax_summary2.set_xticks(range(len(vals)))
            self.ax_summary2.set_xticklabels(labels, color=self._palette["fg"], fontsize=7)
        except Exception as e:
            self._append_log(f"Failed to update history: {e}")


def main() -> None:
    app = BenchmarkApp()
    app.mainloop()


if __name__ == "__main__":
    main()


