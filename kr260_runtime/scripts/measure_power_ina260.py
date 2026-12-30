#!/usr/bin/env python3
"""
KR260 Hardware Power & Thermal Monitor (INA260 PMBus + ZynqMP Thermal Zones)
============================================================================
Reusable library & standalone CLI tool for measuring real board-level power
on Xilinx Kria KR260 / KV260 SOMs via Linux sysfs:
  - Power / Voltage / Current: /sys/class/hwmon/hwmon* (ina260 / ina2xx)
  - PS & PL Die Temperatures : /sys/class/thermal/thermal_zone*

Why this matters for IEEE papers:
  Vivado `report_power` estimates on-chip power at Medium confidence (e.g., 4.328 W).
  Sampling the on-SOM Texas Instruments INA260 PMBus sensor directly provides
  ground-truth measured board power (W), dynamic delta power (Active - Idle),
  total energy (J = integral P(t) dt), real energy efficiency (tok/J), and die
  temperatures (C) per execution phase (idle, encoder, prefill, decode, tts).

Standalone CLI Examples:
  1. Probe sensors on KR260:
       python3 measure_power_ina260.py --probe
  2. Measure 10-second Idle baseline:
       python3 measure_power_ina260.py --idle 10 --out-json idle_power.json
  3. Wrap any command with 5s idle baseline + continuous 10 Hz logging:
       python3 measure_power_ina260.py --idle-before 5 --hz 10 \
         --out-json wrap_power.json --out-csv wrap_power.csv \
         -- sudo env NPU_PL_OK=1 ./llm_runtime --pkg ../pkg_v1 ...
"""

import argparse
import contextlib
import csv
import glob
import json
import math
import os
import shlex
import statistics
import struct
import subprocess
import sys
import threading
import time

try:
    import fcntl
except ImportError:
    fcntl = None

I2C_SLAVE = 0x0703
INA260_ADDR_CANDIDATES = (0x40, 0x41, 0x44, 0x45)
INA260_REG_CURRENT = 0x01      # signed 16-bit BE, 1.25 mA / LSB
INA260_REG_VOLTAGE = 0x02      # unsigned 16-bit BE, 1.25 mV / LSB
INA260_REG_POWER = 0x03        # unsigned 16-bit BE, 10.0 mW / LSB
INA260_REG_MFG_ID = 0xFE       # 0x5449 ('TI')
INA260_REG_DIE_ID = 0xFF       # 0x227x


def _i2c_read_u16_be(fd, reg):
    os.write(fd, bytes([reg]))
    raw = os.read(fd, 2)
    if len(raw) != 2:
        raise OSError(f"Short I2C read ({len(raw)} bytes) at reg 0x{reg:02x}")
    return (raw[0] << 8) | raw[1]


def decode_ina260_regs(curr_u16, volt_u16, pwr_u16):
    """Decode raw 16-bit big-endian TI INA260 registers into (power_w, voltage_v, current_a)."""
    curr_s16 = struct.unpack(">h", struct.pack(">H", curr_u16 & 0xFFFF))[0]
    current_a = curr_s16 * 0.00125
    voltage_v = (volt_u16 & 0xFFFF) * 0.00125
    power_w = (pwr_u16 & 0xFFFF) * 0.010
    return {"power_w": power_w, "voltage_v": voltage_v, "current_a": current_a}


def discover_ina260_i2c(i2c_glob="/dev/i2c-*"):
    """
    Fallback direct I2C discovery for TI INA260 (e.g., KR260 u14 at i2c-1:0x40)
    when the kernel Device Tree does not bind `iio-hwmon` to INA260.
    Verifies Manufacturer ID == 0x5449 ('TI') and Die ID == 0x227x (read-only).
    """
    if fcntl is None or os.name != "posix":
        return None

    for dev_path in sorted(glob.glob(i2c_glob)):
        for addr in INA260_ADDR_CANDIDATES:
            fd = None
            try:
                fd = os.open(dev_path, os.O_RDWR)
                fcntl.ioctl(fd, I2C_SLAVE, addr)
                mfg = _i2c_read_u16_be(fd, INA260_REG_MFG_ID)
                die = _i2c_read_u16_be(fd, INA260_REG_DIE_ID)
                if mfg == 0x5449 and (die >> 4) == 0x227:
                    return {
                        "backend": "i2c",
                        "priority": 0,
                        "name": f"ina260-i2c ({os.path.basename(dev_path)}:0x{addr:02x})",
                        "i2c_dev": dev_path,
                        "i2c_addr": addr,
                        "mfg_id": f"0x{mfg:04x}",
                        "die_id": f"0x{die:04x}",
                        "hwmon_dir": f"{dev_path}@0x{addr:02x}",
                        "power_file": "",
                        "voltage_file": "",
                        "current_file": "",
                    }
            except OSError:
                continue
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
    return None


def _read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except OSError:
        return ""


def _read_int(path):
    txt = _read_text(path)
    if not txt:
        return None
    try:
        return int(txt)
    except ValueError:
        return None


def discover_ina260(hwmon_root="/sys/class/hwmon", i2c_glob="/dev/i2c-*"):
    """
    Discover INA260 (or compatible PMBus power sensor):
      1. Linux hwmon (/sys/class/hwmon/hwmon* with power1_input or in1+curr1)
      2. Direct read-only I2C (/dev/i2c-* @ 0x40 verifying TI MfgID 0x5449 & DieID 0x227x)
    Returns dict with sensor metadata, or None if unavailable.
    """
    candidates = []
    if os.path.isdir(hwmon_root):
        for hdir in sorted(glob.glob(os.path.join(hwmon_root, "hwmon*"))):
            if not os.path.isdir(hdir):
                continue
            name = _read_text(os.path.join(hdir, "name")).lower()

            p_file = ""
            for p in ("power1_input", "power0_input"):
                fp = os.path.join(hdir, p)
                if os.path.isfile(fp):
                    p_file = fp
                    break

            v_file = ""
            for v in ("in1_input", "in0_input", "in2_input"):
                fp = os.path.join(hdir, v)
                if os.path.isfile(fp):
                    v_file = fp
                    break

            c_file = ""
            for c in ("curr1_input", "curr0_input"):
                fp = os.path.join(hdir, c)
                if os.path.isfile(fp):
                    c_file = fp
                    break

            if not (p_file or (v_file and c_file)):
                continue

            prio = 3
            if "ina260" in name:
                prio = 0
            elif "ina2" in name or "ina3" in name or "u20" in name:
                prio = 1
            elif "pmbus" in name or "som" in name or "kria" in name:
                prio = 2

            candidates.append({
                "backend": "hwmon",
                "priority": prio,
                "name": name or os.path.basename(hdir),
                "hwmon_dir": hdir,
                "power_file": p_file,
                "voltage_file": v_file,
                "current_file": c_file,
            })

    if candidates:
        candidates.sort(key=lambda x: (x["priority"], x["hwmon_dir"]))
        return candidates[0]

    # Fallback: direct read-only I2C probe for TI INA260 (KR260 carrier card u14 @ i2c-1:0x40)
    return discover_ina260_i2c(i2c_glob=i2c_glob)


def discover_thermal_zones(thermal_root="/sys/class/thermal", hwmon_root="/sys/class/hwmon"):
    """
    Discover ZynqMP thermal sensors:
      1. /sys/class/thermal/thermal_zone* (if mounted)
      2. ZynqMP AMS SYSMON hwmon (/sys/class/hwmon/hwmon* where name == 'ams'):
         temp1_input -> ams_ps_lpd (PS)
         temp2_input -> ams_ps_fpd (PS)
         temp3_input -> ams_pl_fpga (PL)
    """
    zones = []
    if os.path.isdir(thermal_root):
        for zdir in sorted(glob.glob(os.path.join(thermal_root, "thermal_zone*"))):
            tfile = os.path.join(zdir, "temp")
            if not os.path.isfile(tfile):
                continue
            ztype = _read_text(os.path.join(zdir, "type")) or os.path.basename(zdir)
            tl = ztype.lower()
            role = "other"
            if "pl" in tl:
                role = "pl"
            elif "fpd" in tl or "ps" in tl or "apu" in tl or "lpd" in tl:
                role = "ps"
            zones.append({
                "zone": os.path.basename(zdir),
                "type": ztype,
                "temp_file": tfile,
                "role": role,
            })

    if not zones and os.path.isdir(hwmon_root):
        ams_map = {
            "temp1_input": ("ams_ps_lpd", "ps"),
            "temp2_input": ("ams_ps_fpd", "ps"),
            "temp3_input": ("ams_pl_fpga", "pl"),
        }
        for hdir in sorted(glob.glob(os.path.join(hwmon_root, "hwmon*"))):
            name = _read_text(os.path.join(hdir, "name")).lower()
            if "ams" not in name and "xadc" not in name and "sysmon" not in name:
                continue
            for tname, (label, role) in ams_map.items():
                tfile = os.path.join(hdir, tname)
                if os.path.isfile(tfile):
                    zones.append({
                        "zone": f"{os.path.basename(hdir)}/{tname}",
                        "type": label,
                        "temp_file": tfile,
                        "role": role,
                    })
    return zones


def read_ina260_once(sensor, i2c_fd=None):
    """
    Read one instantaneous sample from INA260 (hwmon or direct I2C).
    """
    if not sensor:
        return {"power_w": None, "voltage_v": None, "current_a": None}

    if sensor.get("backend") == "i2c":
        if fcntl is None:
            return {"power_w": None, "voltage_v": None, "current_a": None}
        own_fd = i2c_fd is None
        fd = i2c_fd
        try:
            if own_fd:
                fd = os.open(sensor["i2c_dev"], os.O_RDWR)
                fcntl.ioctl(fd, I2C_SLAVE, sensor["i2c_addr"])
            c_u16 = _i2c_read_u16_be(fd, INA260_REG_CURRENT)
            v_u16 = _i2c_read_u16_be(fd, INA260_REG_VOLTAGE)
            p_u16 = _i2c_read_u16_be(fd, INA260_REG_POWER)
            return decode_ina260_regs(c_u16, v_u16, p_u16)
        except OSError:
            return {"power_w": None, "voltage_v": None, "current_a": None}
        finally:
            if own_fd and fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

    p_uw = _read_int(sensor["power_file"]) if sensor.get("power_file") else None
    v_mv = _read_int(sensor["voltage_file"]) if sensor.get("voltage_file") else None
    c_ma = _read_int(sensor["current_file"]) if sensor.get("current_file") else None

    v_v = (v_mv / 1e3) if v_mv is not None else None
    c_a = (c_ma / 1e3) if c_ma is not None else None
    if p_uw is not None:
        p_w = p_uw / 1e6
    elif v_v is not None and c_a is not None:
        p_w = v_v * c_a
    else:
        p_w = None

    return {"power_w": p_w, "voltage_v": v_v, "current_a": c_a}


def read_thermals_once(zones):
    """Read instantaneous temperatures (C) across discovered thermal zones."""
    ps_vals = []
    pl_vals = []
    all_temps = {}
    for z in zones:
        raw = _read_int(z["temp_file"])
        if raw is None:
            continue
        c = raw / 1000.0
        all_temps[z["type"]] = c
        if z["role"] == "pl":
            pl_vals.append(c)
        elif z["role"] == "ps":
            ps_vals.append(c)

    ps_c = max(ps_vals) if ps_vals else (max(all_temps.values()) if all_temps else None)
    pl_c = max(pl_vals) if pl_vals else None
    return {"ps_temp_c": ps_c, "pl_temp_c": pl_c, "zones": all_temps}


def _percentile(sorted_vals, p):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def summarize_samples(samples, phase_filter=None, idle_mean_w=None):
    """
    Compute IEEE-ready statistics over time-series samples.
    Energy (J) is computed via trapezoidal integration over contiguous segments
    belonging to the selected phase(s).
    """
    if phase_filter is None:
        sel = [s for s in samples if s["power_w"] is not None]
    elif isinstance(phase_filter, (list, tuple, set)):
        allowed = set(phase_filter)
        sel = [s for s in samples if s["phase"] in allowed and s["power_w"] is not None]
    else:
        sel = [s for s in samples if s["phase"] == phase_filter and s["power_w"] is not None]

    if not sel:
        return {
            "samples": 0,
            "duration_s": 0.0,
            "mean_w": None,
            "std_w": None,
            "min_w": None,
            "p50_w": None,
            "p95_w": None,
            "max_w": None,
            "delta_vs_idle_w": None,
            "energy_j": 0.0,
            "delta_energy_j": None,
            "mean_v": None,
            "mean_a": None,
            "ps_temp_mean_c": None,
            "ps_temp_max_c": None,
            "pl_temp_mean_c": None,
            "pl_temp_max_c": None,
        }

    # Trapezoidal integration across contiguous segments in the original timeline
    energy_j = 0.0
    duration_s = 0.0
    if phase_filter is None:
        in_set = None
    elif isinstance(phase_filter, (list, tuple, set)):
        in_set = set(phase_filter)
    else:
        in_set = {phase_filter}

    for i in range(1, len(samples)):
        s0, s1 = samples[i - 1], samples[i]
        if s0["power_w"] is None or s1["power_w"] is None:
            continue
        if in_set is not None and not (s0["phase"] in in_set and s1["phase"] in in_set):
            continue
        dt = s1["t_s"] - s0["t_s"]
        if dt > 0:
            duration_s += dt
            energy_j += 0.5 * (s0["power_w"] + s1["power_w"]) * dt

    # Fallback if a phase had only 1 sample (estimate dt from median sample period)
    if duration_s == 0.0 and len(samples) >= 2:
        dts = [samples[i]["t_s"] - samples[i - 1]["t_s"] for i in range(1, len(samples)) if samples[i]["t_s"] > samples[i - 1]["t_s"]]
        med_dt = statistics.median(dts) if dts else 0.1
        duration_s = med_dt * len(sel)
        energy_j = sum(s["power_w"] for s in sel) * med_dt

    pw = sorted(s["power_w"] for s in sel)
    mean_w = statistics.fmean(pw)
    std_w = statistics.stdev(pw) if len(pw) >= 2 else 0.0
    vs = [s["voltage_v"] for s in sel if s["voltage_v"] is not None]
    cs = [s["current_a"] for s in sel if s["current_a"] is not None]
    pst = [s["ps_temp_c"] for s in sel if s["ps_temp_c"] is not None]
    plt = [s["pl_temp_c"] for s in sel if s["pl_temp_c"] is not None]

    delta_w = (mean_w - idle_mean_w) if idle_mean_w is not None else None
    delta_j = max(0.0, energy_j - idle_mean_w * duration_s) if idle_mean_w is not None else None

    return {
        "samples": len(sel),
        "duration_s": round(duration_s, 3),
        "mean_w": round(mean_w, 4),
        "std_w": round(std_w, 4),
        "min_w": round(pw[0], 4),
        "p50_w": round(_percentile(pw, 50.0), 4),
        "p95_w": round(_percentile(pw, 95.0), 4),
        "max_w": round(pw[-1], 4),
        "delta_vs_idle_w": round(delta_w, 4) if delta_w is not None else None,
        "energy_j": round(energy_j, 3),
        "delta_energy_j": round(delta_j, 3) if delta_j is not None else None,
        "mean_v": round(statistics.fmean(vs), 4) if vs else None,
        "mean_a": round(statistics.fmean(cs), 4) if cs else None,
        "ps_temp_mean_c": round(statistics.fmean(pst), 2) if pst else None,
        "ps_temp_max_c": round(max(pst), 2) if pst else None,
        "pl_temp_mean_c": round(statistics.fmean(plt), 2) if plt else None,
        "pl_temp_max_c": round(max(plt), 2) if plt else None,
    }


class BoardPowerMonitor:
    """
    Low-overhead background INA260 + thermal sampler with phase tagging.
    Thread-safe: call .mark("encoder") / .mark("decode") or use `with mon.phase("decode"):`.
    """

    def __init__(self, sample_hz=10.0, thermal_every_n=5,
                 hwmon_root="/sys/class/hwmon", thermal_root="/sys/class/thermal", i2c_glob="/dev/i2c-*"):
        self.sample_hz = max(1.0, float(sample_hz))
        self.period_s = 1.0 / self.sample_hz
        self.thermal_every_n = max(1, int(thermal_every_n))
        self.sensor = discover_ina260(hwmon_root=hwmon_root, i2c_glob=i2c_glob)
        self.zones = discover_thermal_zones(thermal_root=thermal_root, hwmon_root=hwmon_root)
        self.available = self.sensor is not None

        self._lock = threading.Lock()
        self._i2c_lock = threading.Lock()
        self._i2c_fd = None
        self._stop_evt = threading.Event()
        self._thread = None
        self._phase = "init"
        self._t0 = None
        self._samples = []
        self._last_therm = {"ps_temp_c": None, "pl_temp_c": None}

    def start(self, initial_phase="init"):
        if self._thread is not None:
            return
        if self.sensor and self.sensor.get("backend") == "i2c" and fcntl is not None:
            try:
                fd = os.open(self.sensor["i2c_dev"], os.O_RDWR)
                fcntl.ioctl(fd, I2C_SLAVE, self.sensor["i2c_addr"])
                self._i2c_fd = fd
            except OSError:
                self._i2c_fd = None
        self._stop_evt.clear()
        with self._lock:
            self._phase = initial_phase
            self._t0 = time.perf_counter()
            self._samples = []
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _sample_once(self, step_idx):
        now = time.perf_counter()
        if self.sensor and self.sensor.get("backend") == "i2c":
            with self._i2c_lock:
                pwr = read_ina260_once(self.sensor, i2c_fd=self._i2c_fd)
        else:
            pwr = read_ina260_once(self.sensor)
        if step_idx % self.thermal_every_n == 0 and self.zones:
            self._last_therm = read_thermals_once(self.zones)
        with self._lock:
            t_rel = now - self._t0
            phase = self._phase
            self._samples.append({
                "t_s": round(t_rel, 4),
                "phase": phase,
                "power_w": pwr["power_w"],
                "voltage_v": pwr["voltage_v"],
                "current_a": pwr["current_a"],
                "ps_temp_c": self._last_therm["ps_temp_c"],
                "pl_temp_c": self._last_therm["pl_temp_c"],
            })

    def _loop(self):
        idx = 0
        next_t = time.perf_counter()
        while not self._stop_evt.is_set():
            self._sample_once(idx)
            idx += 1
            next_t += self.period_s
            delay = next_t - time.perf_counter()
            if delay > 0:
                self._stop_evt.wait(delay)
            else:
                next_t = time.perf_counter()

    def mark(self, phase_name):
        """Tag subsequent samples with `phase_name` and take an immediate boundary sample."""
        with self._lock:
            self._phase = str(phase_name)
        if self._thread is not None and self.available:
            self._sample_once(0)

    @contextlib.contextmanager
    def phase(self, phase_name, restore_phase="between"):
        prev = self.current_phase
        self.mark(phase_name)
        try:
            yield
        finally:
            self.mark(restore_phase if restore_phase is not None else prev)

    @property
    def current_phase(self):
        with self._lock:
            return self._phase

    def stop(self):
        if self._thread is None:
            return
        self._stop_evt.set()
        self._thread.join(timeout=2.0)
        self._thread = None
        if self._i2c_fd is not None:
            try:
                os.close(self._i2c_fd)
            except OSError:
                pass
            self._i2c_fd = None

    def get_samples(self):
        with self._lock:
            return list(self._samples)

    def summarize_all(self, idle_phase="idle"):
        """Return per-phase summary dict plus overall & sensor metadata."""
        samples = self.get_samples()
        phases = []
        seen = set()
        for s in samples:
            if s["phase"] not in seen:
                seen.add(s["phase"])
                phases.append(s["phase"])

        idle_sum = summarize_samples(samples, phase_filter=idle_phase)
        idle_w = idle_sum["mean_w"]

        by_phase = {}
        for ph in phases:
            by_phase[ph] = summarize_samples(
                samples,
                phase_filter=ph,
                idle_mean_w=(None if ph == idle_phase else idle_w),
            )

        return {
            "sensor_available": self.available,
            "sensor": self.sensor,
            "thermal_zones": [z["type"] for z in self.zones],
            "sample_hz": self.sample_hz,
            "total_samples": len(samples),
            "overall": summarize_samples(samples, phase_filter=None, idle_mean_w=idle_w),
            "by_phase": by_phase,
        }

    def save_csv(self, csv_path):
        samples = self.get_samples()
        out_dir = os.path.dirname(os.path.abspath(csv_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        cols = ["t_s", "phase", "power_w", "voltage_v", "current_a", "ps_temp_c", "pl_temp_c"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for s in samples:
                w.writerow(s)


def print_probe():
    sensor = discover_ina260()
    zones = discover_thermal_zones()
    print("=" * 72)
    print(" KR260 INA260 POWER & THERMAL SENSOR PROBE")
    print("=" * 72)
    if sensor:
        snap = read_ina260_once(sensor)
        print(f"  INA260 Sensor : FOUND ({sensor['name']} | backend={sensor.get('backend', 'hwmon')})")
        if sensor.get("backend") == "i2c":
            print(f"    I2C Device  : {sensor['i2c_dev']} @ 0x{sensor['i2c_addr']:02x} (MfgID={sensor['mfg_id']}, DieID={sensor['die_id']})")
        else:
            print(f"    power_file  : {sensor['power_file'] or '(computed V*I)'}")
            print(f"    voltage_file: {sensor['voltage_file'] or 'N/A'}")
            print(f"    current_file: {sensor['current_file'] or 'N/A'}")
        print(f"    Live Reading: P = {snap['power_w']:.3f} W | V = {snap['voltage_v']:.3f} V | I = {snap['current_a']:.3f} A"
              if snap["power_w"] is not None else "    Live Reading: unreadable (try running with sudo)")
    else:
        print("  INA260 Sensor : NOT FOUND under /sys/class/hwmon or /dev/i2c-*")
        print("  Tip           : Run with `sudo` so /dev/i2c-1 (INA260 @ 0x40) is readable!")

    if zones:
        t = read_thermals_once(zones)
        print(f"  Thermal Zones : {len(zones)} found")
        for k, v in t["zones"].items():
            print(f"    {k:<18s}: {v:.1f} C")
    else:
        print("  Thermal Zones : None found under /sys/class/thermal")
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser(description="KR260 INA260 Real Power & Thermal Monitor")
    ap.add_argument("--probe", action="store_true", help="Detect INA260 & thermal sensors and exit")
    ap.add_argument("--idle", type=float, default=0.0, help="Measure idle baseline power for N seconds")
    ap.add_argument("--idle-before", type=float, default=5.0, help="Idle seconds before --wrap command (default: 5)")
    ap.add_argument("--hz", type=float, default=10.0, help="Sampling rate in Hz (default: 10)")
    ap.add_argument("--out-json", default="", help="Write JSON summary report")
    ap.add_argument("--out-csv", default="", help="Write raw time-series CSV")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Optional command after `--` to wrap and profile")
    args = ap.parse_args()

    if args.probe:
        print_probe()
        return

    wrap_cmd = args.cmd[1:] if (args.cmd and args.cmd[0] == "--") else args.cmd

    if not wrap_cmd and args.idle <= 0:
        print_probe()
        print("\nPass `--idle 10` or `-- <command>` to log power.")
        return

    mon = BoardPowerMonitor(sample_hz=args.hz)
    if not mon.available:
        sys.exit("ERROR: INA260 power sensor not found under /sys/class/hwmon. Run --probe to inspect.")

    mon.start(initial_phase="idle")
    try:
        if wrap_cmd:
            if args.idle_before > 0:
                print(f"[INA260] Sampling Idle baseline for {args.idle_before:.1f}s @ {args.hz:.0f} Hz...", flush=True)
                time.sleep(args.idle_before)
            print(f"[INA260] Running command: {' '.join(shlex.quote(c) for c in wrap_cmd)}", flush=True)
            with mon.phase("active", restore_phase="post_idle"):
                proc = subprocess.run(wrap_cmd)
                rc = proc.returncode
            time.sleep(1.0)
        else:
            print(f"[INA260] Sampling Idle baseline for {args.idle:.1f}s @ {args.hz:.0f} Hz...", flush=True)
            time.sleep(args.idle)
            rc = 0
    finally:
        mon.stop()

    report = mon.summarize_all(idle_phase="idle")
    print("\n" + "=" * 78)
    print(" INA260 MEASURED BOARD POWER SUMMARY (KRIA KR260)")
    print("=" * 78)
    for ph, st in report["by_phase"].items():
        if st["samples"] == 0:
            continue
        delta_s = f" | dW={st['delta_vs_idle_w']:+.3f}W" if st["delta_vs_idle_w"] is not None else ""
        t_s = f" | PS={st['ps_temp_max_c']:.1f}C" if st["ps_temp_max_c"] is not None else ""
        if st["pl_temp_max_c"] is not None:
            t_s += f" PL={st['pl_temp_max_c']:.1f}C"
        print(
            f"  {ph:<12s}: mean={st['mean_w']:.3f}W (std={st['std_w']:.3f}W, "
            f"p95={st['p95_w']:.3f}W, peak={st['max_w']:.3f}W){delta_s} | "
            f"E={st['energy_j']:.2f}J ({st['duration_s']:.1f}s){t_s}"
        )
    print("=" * 78)

    if args.out_csv:
        mon.save_csv(args.out_csv)
        print(f"[OK] Saved time-series CSV: {os.path.abspath(args.out_csv)}")
    if args.out_json:
        out_dir = os.path.dirname(os.path.abspath(args.out_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[OK] Saved JSON report    : {os.path.abspath(args.out_json)}")

    if wrap_cmd and rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
