"""本地网页展示服务：python -m web.server [--port 8765]

接口：
    GET  /api/defaults    默认参数、协议、求解器、典型工况
    POST /api/run         正演（理想 + 含误差）；研发模式下附带各代求解结果
    POST /api/montecarlo  Monte Carlo 逐代对比
展示模式（demo=true）只做正演与可视化，不调用任何求解器。
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from bore_sim.config import SimConfig  # noqa: E402
from bore_sim.datums import DATUMS  # noqa: E402
from bore_sim.experiments import SCENARIOS, monte_carlo, scenario_config  # noqa: E402
from bore_sim.forward import SimResult, simulate  # noqa: E402
from bore_sim.metrics import compare, truth_datums  # noqa: E402
from bore_sim.protocols import PROTOCOLS  # noqa: E402
from bore_sim.solvers import SOLVERS, run_solver  # noqa: E402

STATIC = ROOT / "static"
MAX_MC_RUNS = 500
# Windows 注册表可能把 .js 映射成 text/plain，这里固定常用类型
CONTENT_TYPES = {".html": "text/html", ".js": "application/javascript", ".css": "text/css", ".json": "application/json"}


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def scene(sim: SimResult) -> dict:
    t, k, r = sim.truth, sim.known, sim.readings
    z_end = k.section_z.max() + 100.0
    snaps = np.unique(np.linspace(0, len(r) - 1, 6).round().astype(int))
    zs = np.array([k.ld_z, z_end])
    beams = []
    for i in snaps:
        lateral = (t.extra["a"] + np.outer(zs - k.ld_z, t.extra["b"]) / 1000
                   + t.extra["u"][i] + np.outer(zs - k.ld_z, t.extra["w"][i]) / 1000)
        beams.append({"t_s": r.t_s[i], "z": zs, "lateral_um": lateral * 1e3})
    return {
        "z": t.z_actual,
        "theta_deg": t.theta_true_deg,
        "seat_um": t.seat_mm * 1e3,
        "spot_um": t.beam_mm * 1e3,
        "chip_offset_mm": t.chip_mm - t.seat_mm,
        "beams": beams,
        "roundness_um": t.roundness * 1e3,
    }


def run(payload: dict) -> dict:
    cfg = SimConfig.from_dict(payload.get("config"))
    demo = bool(payload.get("demo", False))
    sim = simulate(cfg)
    ideal = simulate(cfg.replace(errors={"enabled": False}))
    k = sim.known
    truth = truth_datums(sim)
    out = {
        "meta": {"n_readings": len(sim.readings), "n_valid": int(sim.readings.valid.sum()),
                 "total_time_s": k.total_time_s, "n_indexing": k.n_indexing, "demo": demo},
        "geometry": {"bore_z": k.bore_z, "diameters": k.diameters, "section_z": k.section_z,
                     "section_bore": k.section_bore, "ld_z": k.ld_z},
        "truth": {"p_um": sim.truth.p_mm * 1e3, "q": sim.truth.q_mm_per_m,
                  "datums": {d: {"pos_um": truth[d][0] * 1e3, "slope": truth[d][1]} for d in DATUMS}},
        "ideal": scene(ideal),
        "errored": scene(sim),
        "readings": {"t_s": sim.readings.t_s, "az_deg": sim.readings.az_nominal_deg,
                     "visit": sim.readings.visit, "section": sim.readings.section, "bore": sim.readings.bore,
                     "m_ideal_um": ideal.readings.m_mm * 1e3, "m_err_um": sim.readings.m_mm * 1e3,
                     "valid": sim.readings.valid, "outlier": sim.truth.outlier},
        "results": [],
    }
    if not demo:
        for key in payload.get("solvers", list(SOLVERS)):
            res = run_solver(key, sim.readings, sim.known)
            entry = {"key": key, "name": res.name, "valid": res.valid, "message": res.message,
                     "diagnostics": res.diagnostics, "datums": {}}
            if res.valid:
                cmp = compare(sim, res)
                for d in DATUMS:
                    std = res.datum_std.get(d)
                    entry["datums"][d] = {
                        "pos_um": res.datums[d][0] * 1e3, "slope": res.datums[d][1],
                        "std_pos_um": None if std is None else std[0] * 1e3,
                        "err_pos_um": cmp[d]["pos_err_um"], "max_err_um": cmp[d]["max_pos_um"],
                        "rms_err_um": cmp[d]["rms_pos_um"], "max_slope_err": cmp[d]["max_slope_mm_per_m"],
                    }
            out["results"].append(entry)
    return jsonable(out)


def run_mc(payload: dict) -> dict:
    cfg = SimConfig.from_dict(payload.get("config"))
    runs = int(min(max(int(payload.get("runs", 100)), 1), MAX_MC_RUNS))
    solvers = payload.get("solvers", list(SOLVERS))
    res = monte_carlo(cfg, solvers, runs, payload.get("datum", "EndToEnd"))
    return jsonable({"runs": runs, "datum": payload.get("datum", "EndToEnd"), "results": res})


def defaults() -> dict:
    return jsonable({
        "config": SimConfig().to_dict(),
        "protocols": PROTOCOLS,
        "solvers": {k: v[0] for k, v in SOLVERS.items()},
        "scenarios": {name: scenario_config(name).to_dict() for name in SCENARIOS},
        "datums": list(DATUMS),
    })


def plotly_bundle() -> Path | None:
    try:
        import plotly
    except ImportError:
        return None
    path = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    return path if path.exists() else None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: D401
        sys.stderr.write("[web] " + fmt % args + "\n")

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: dict, status: int = 200) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/api/defaults":
            return self._json(defaults())
        if path == "/static/plotly.min.js":
            bundle = plotly_bundle()
            if bundle is None:
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", "https://cdn.plot.ly/plotly-2.35.2.min.js")
                self.end_headers()
                return
            return self._send(200, bundle.read_bytes(), "application/javascript")
        rel = "index.html" if path in ("/", "/index.html") else path.removeprefix("/static/")
        file = (STATIC / rel).resolve()
        if STATIC not in file.parents or not file.is_file():
            return self._send(404, b"not found", "text/plain")
        ctype = CONTENT_TYPES.get(file.suffix) or mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith(("javascript", "json")):
            ctype += "; charset=utf-8"
        self._send(200, file.read_bytes(), ctype)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/run":
                return self._json(run(payload))
            if self.path == "/api/montecarlo":
                return self._json(run_mc(payload))
            return self._json({"error": "unknown endpoint"}, 404)
        except (KeyError, ValueError, TypeError) as exc:
            return self._json({"error": f"{type(exc).__name__}: {exc}"}, 400)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"孔对中仿真网页：http://{args.host}:{args.port}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
