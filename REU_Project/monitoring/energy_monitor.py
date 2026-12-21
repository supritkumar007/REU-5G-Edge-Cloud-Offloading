from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Default power model parameters (Watts) for a typical x86_64 server/VM CPU.
# These are estimates, not measurements — clearly marked as such.
CPU_IDLE_POWER_W = 15.0
CPU_MAX_POWER_W = 65.0
# Cubic exponent is commonly used for dynamic CPU power: P ~ util^3
CPU_POWER_EXPONENT = 3.0


class EnergyMonitor:
    """Collect energy/power measurements using available software/hardware methods.

    Priority order:
    1. RAPL (Running Average Power Limit) — reads CPU energy counters from
       /sys/class/powercap/, no external hardware required.
    2. CPU utilization/frequency estimation model — estimates power from
       psutil CPU utilization and cpufreq sysfs. Clearly marked as estimated.
    3. IPMI / Redfish — hardware BMC power readings (if available).
    4. Unavailable — reports None with source "unavailable" (never fabricates).
    """

    def __init__(
        self,
        method: Optional[str] = None,
        target: Optional[str] = None,
        idle_power_w: float = CPU_IDLE_POWER_W,
        max_power_w: float = CPU_MAX_POWER_W,
        power_exponent: float = CPU_POWER_EXPONENT,
    ):
        self.method = method  # "rapl", "ipmi", "redfish", "cpu_model", or None (auto)
        self.target = target  # IPMI host or Redfish URL
        self.idle_power_w = idle_power_w
        self.max_power_w = max_power_w
        self.power_exponent = power_exponent
        self._detected_method = self._detect_method()
        self._last_cpu_times: Optional[Any] = None
        self._last_cpu_time_stamp: Optional[float] = None
        self._last_rapl_energy_j: Optional[float] = None
        self._last_rapl_time: Optional[float] = None

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    def _detect_method(self) -> str:
        if self.method:
            return self.method
        if self._rapl_available():
            return "rapl"
        if self._ipmi_available():
            return "ipmi"
        if self.target and self._redfish_available():
            return "redfish"
        return "cpu_model"

    def _rapl_available(self) -> bool:
        try:
            powercap = Path("/sys/class/powercap")
            if not powercap.exists():
                return False
            for rapl_dir in powercap.iterdir():
                energy_file = rapl_dir / "energy_uj"
                if energy_file.exists():
                    return True
            return False
        except OSError:
            return False

    def _ipmi_available(self) -> bool:
        try:
            result = subprocess.run(
                ["ipmitool", "sdr", "type", "power"],
                capture_output=True, text=True, timeout=3,
            )
            return result.returncode == 0 and bool(result.stdout.strip())
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return False

    def _redfish_available(self) -> bool:
        try:
            import requests  # type: ignore
            response = requests.get(self.target, timeout=3, verify=False)
            return response.status_code == 200
        except (ImportError, requests.RequestException):
            return False

    # ------------------------------------------------------------------
    # Readers
    # ------------------------------------------------------------------
    def read_power_watts(self) -> Dict[str, Any]:
        """Return instantaneous power in Watts with source attribution."""
        if self._detected_method == "rapl":
            return self._read_rapl_power()
        if self._detected_method == "ipmi":
            return self._read_ipmi_power()
        if self._detected_method == "redfish":
            return self._read_redfish_power()
        return self._read_cpu_model_power()

    def _read_rapl_power(self) -> Dict[str, Any]:
        """Read energy from RAPL sysfs and compute instantaneous power."""
        try:
            powercap = Path("/sys/class/powercap")
            total_energy_uj = 0
            package_name = "unknown"
            for rapl_dir in sorted(powercap.iterdir()):
                name_file = rapl_dir / "name"
                energy_file = rapl_dir / "energy_uj"
                if not energy_file.exists():
                    continue
                try:
                    name = name_file.read_text(encoding="utf-8").strip() if name_file.exists() else rapl_dir.name
                    energy_uj = int(energy_file.read_text(encoding="utf-8").strip())
                    # RAPL package domain (usually "package-0") is the best proxy for CPU power
                    if "package" in name.lower():
                        total_energy_uj = energy_uj
                        package_name = name
                except (ValueError, OSError):
                    continue
            if total_energy_uj == 0:
                return {
                    "value": None,
                    "unit": "watts",
                    "source": "unavailable:rapl_no_energy_data",
                    "method": "rapl",
                }
            # Compute delta from previous reading
            now = time.time()
            energy_j = total_energy_uj / 1e6
            if self._last_rapl_energy_j is not None and self._last_rapl_time is not None:
                delta_j = energy_j - self._last_rapl_energy_j
                delta_t = now - self._last_rapl_time
                if delta_t > 0 and delta_j >= 0:
                    power_w = delta_j / delta_t
                    self._last_rapl_energy_j = energy_j
                    self._last_rapl_time = now
                    return {
                        "value": round(power_w, 3),
                        "unit": "watts",
                        "source": "measured:rapl_sysfs",
                        "method": "rapl",
                        "package": package_name,
                    }
            self._last_rapl_energy_j = energy_j
            self._last_rapl_time = now
            return {
                "value": None,
                "unit": "watts",
                "source": "unavailable:rapl_need_second_sample",
                "method": "rapl",
            }
        except (OSError, ValueError, PermissionError) as exc:
            return {
                "value": None,
                "unit": "watts",
                "source": f"unavailable:rapl_error_{type(exc).__name__}",
                "method": "rapl",
            }

    def _read_cpu_model_power(self) -> Dict[str, Any]:
        """Estimate power from CPU utilization using a cubic model.

        Formula: P = P_idle + (P_max - P_idle) * (utilization ^ exponent)
        Clearly marked as estimated — not a direct measurement.
        """
        try:
            utilization = psutil.cpu_percent(interval=0.1) / 100.0
            freq_hz = self._read_cpu_frequency_hz()
            freq_factor = 1.0
            if freq_hz is not None:
                # Scale by relative frequency (max observed ~3.5 GHz)
                max_freq_hz = 3.5e9
                freq_factor = min(1.0, freq_hz / max_freq_hz)
            util_cubed = utilization ** self.power_exponent
            power_w = self.idle_power_w + (self.max_power_w - self.idle_power_w) * util_cubed * freq_factor
            return {
                "value": round(power_w, 3),
                "unit": "watts",
                "source": "estimated:cpu_utilization_cubic_model",
                "method": "cpu_model",
                "utilization": utilization,
                "frequency_hz": freq_hz,
                "idle_power_w": self.idle_power_w,
                "max_power_w": self.max_power_w,
                "note": "Software estimate, not hardware measurement",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "value": None,
                "unit": "watts",
                "source": f"unavailable:cpu_model_error_{type(exc).__name__}",
                "method": "cpu_model",
            }

    def _read_cpu_frequency_hz(self) -> Optional[float]:
        """Read current CPU frequency from cpufreq sysfs or /proc/cpuinfo."""
        try:
            # Try cpufreq scaling_cur_freq first (kHz)
            cpu_freq_paths = [
                Path("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq"),
                Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
            ]
            for path in cpu_freq_paths:
                if path.exists():
                    khz = int(path.read_text(encoding="utf-8").strip())
                    return khz * 1000.0
            # Fallback: /proc/cpuinfo "cpu MHz"
            with Path("/proc/cpuinfo").open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip().lower().startswith("cpu mhz"):
                        mhz = float(line.split(":")[1].strip())
                        return mhz * 1e6
        except (OSError, ValueError):
            pass
        return None

    # Keep _last_rapl_* attributes initialized
    def _read_ipmi_power(self) -> Dict[str, Any]:
        try:
            result = subprocess.run(
                ["ipmitool", "sdr", "type", "power"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode != 0:
                return {
                    "value": None,
                    "unit": "watts",
                    "source": f"unavailable:ipmi_error_{result.returncode}",
                    "method": "ipmi",
                }
            for line in result.stdout.splitlines():
                if "Watts" in line or "W" in line:
                    parts = line.split("|")
                    if len(parts) >= 2:
                        try:
                            watts = float(parts[1].strip().split()[0])
                            return {
                                "value": watts,
                                "unit": "watts",
                                "source": "measured:ipmi_sdr",
                                "method": "ipmi",
                            }
                        except (ValueError, IndexError):
                            continue
            return {
                "value": None,
                "unit": "watts",
                "source": "unavailable:ipmi_no_power_reading",
                "method": "ipmi",
            }
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
            return {
                "value": None,
                "unit": "watts",
                "source": f"unavailable:ipmi_exception_{type(exc).__name__}",
                "method": "ipmi",
            }

    def _read_redfish_power(self) -> Dict[str, Any]:
        try:
            import requests  # type: ignore
        except ImportError:
            return {
                "value": None,
                "unit": "watts",
                "source": "unavailable:redfish_requests_missing",
                "method": "redfish",
            }
        try:
            response = requests.get(self.target, timeout=5, verify=False)
            if response.status_code != 200:
                return {
                    "value": None,
                    "unit": "watts",
                    "source": f"unavailable:redfish_http_{response.status_code}",
                    "method": "redfish",
                }
            data = response.json()
            power_watts = None
            for key in ("PowerWatts", "PowerConsumedWatts", "ActualPowerWatts"):
                if key in data:
                    power_watts = float(data[key])
                    break
            if power_watts is None and "Oem" in data:
                for oem in data["Oem"].values():
                    if isinstance(oem, dict) and "PowerWatts" in oem:
                        power_watts = float(oem["PowerWatts"])
                        break
            if power_watts is not None:
                return {
                    "value": power_watts,
                    "unit": "watts",
                    "source": "measured:redfish",
                    "method": "redfish",
                }
            return {
                "value": None,
                "unit": "watts",
                "source": "unavailable:redfish_no_power_field",
                "method": "redfish",
            }
        except (requests.RequestException, ValueError, KeyError) as exc:
            return {
                "value": None,
                "unit": "watts",
                "source": f"unavailable:redfish_exception_{type(exc).__name__}",
                "method": "redfish",
            }

    def read_energy_joules(self, duration_s: float) -> Dict[str, Any]:
        """Estimate energy in Joules over ``duration_s`` seconds.

        Energy = Power × Time. Source attribution reflects the power source.
        """
        power = self.read_power_watts()
        if power["value"] is None:
            return {
                "value": None,
                "unit": "joules",
                "source": power["source"],
                "method": power.get("method"),
                "duration_s": duration_s,
            }
        return {
            "value": round(power["value"] * duration_s, 3),
            "unit": "joules",
            "source": f"derived:{power['source']}",
            "method": power.get("method"),
            "duration_s": duration_s,
            "power_watts": power["value"],
        }

    def get_method_info(self) -> Dict[str, Any]:
        """Return detection info for documentation / presentation."""
        return {
            "detected_method": self._detected_method,
            "rapl_available": self._rapl_available(),
            "ipmi_available": self._ipmi_available(),
            "cpu_model_available": True,
            "idle_power_w": self.idle_power_w,
            "max_power_w": self.max_power_w,
            "power_exponent": self.power_exponent,
        }


def get_energy_monitor() -> EnergyMonitor:
    return EnergyMonitor()
