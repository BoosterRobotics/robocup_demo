"""Slow read-only K1 diagnostics. Run outside strategy and actuator callbacks."""

import time
from pathlib import Path


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


class JetsonHealth:
    def __init__(self, root=Path("/sys/class")):
        self.sensors = {}
        self.last_oc = None
        self.next_sample = 0.0
        for zone in root.glob("thermal/thermal_zone*"):
            name = _read(zone / "type")
            if name in ("cpu-thermal", "gpu-thermal", "tj-thermal"):
                self.sensors[name.split("-")[0] + "_mc"] = zone / "temp"
        for chip in root.glob("hwmon/hwmon*"):
            name = _read(chip / "name")
            if name == "pwm_tach":
                self.sensors["fan_rpm"] = chip / "rpm"
            elif name == "pwmfan":
                self.sensors["fan_pwm"] = chip / "pwm1"
            elif name == "soctherm_oc":
                for n in range(1, 4):
                    self.sensors[f"oc{n}"] = chip / f"oc{n}_event_cnt"
            elif name == "ina3221":
                for n in range(1, 4):
                    if _read(chip / f"in{n}_label") == "VDD_IN":
                        self.sensors["vdd_in_mv"] = chip / f"in{n}_input"
                        self.sensors["vdd_in_ma"] = chip / f"curr{n}_input"

    def report(self, log):
        now = time.monotonic()
        if now < self.next_sample or not self.sensors:
            return
        self.next_sample = now + 2.0
        values = {}
        for key, path in self.sensors.items():
            raw = _read(path)
            if raw and raw.lstrip("-").isdigit():
                values[key] = int(raw)
        oc = values.get("oc3")
        if self.last_oc is not None and oc is not None and oc >= self.last_oc:
            values["oc3_delta"] = oc - self.last_oc
        self.last_oc = oc
        hot = max((v for k, v in values.items() if k.endswith("_mc")), default=0) >= 85000
        no_rpm = values.get("fan_pwm") == 255 and values.get("fan_rpm") == 0
        emit = log.warning if hot or no_rpm or values.get("oc3_delta") else log.info
        emit("[jetson] stamp=%.3f %s", time.time(), " ".join(f"{k}={v}" for k, v in values.items()))
