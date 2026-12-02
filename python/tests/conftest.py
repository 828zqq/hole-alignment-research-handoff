import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bore_sim.config import Errors, SimConfig  # noqa: E402


def zero_errors() -> dict:
    """所有误差幅值置零（保留开关为开），便于单源注入。"""
    out = {}
    for f in fields(Errors):
        value = getattr(Errors(), f.name)
        if f.name == "enabled":
            out[f.name] = True
        elif f.name in ("drift_period_min", "gravity_exponent", "truncation_power_loss"):
            out[f.name] = value
        elif isinstance(value, list):
            out[f.name] = [0.0] * len(value)
        else:
            out[f.name] = 0.0
    return out


def only(beam_zero: bool = True, geometry: dict | None = None, protocol: dict | None = None, seed: int = 3,
         **errors) -> SimConfig:
    err = zero_errors()
    err.update(errors)
    sections = {"errors": err}
    if beam_zero:
        sections["beam"] = {"position_um": [0.0, 0.0], "pointing_urad": [0.0, 0.0]}
    if geometry:
        sections["geometry"] = geometry
    if protocol:
        sections["protocol"] = protocol
    return SimConfig(seed=seed).replace(**sections)
