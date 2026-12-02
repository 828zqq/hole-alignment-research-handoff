"""导出单文件 HTML（无需 Python 环境，浏览器直接打开）。

    python -m web.export                      # 展示版：只含正演与三维/读数图
    python -m web.export --research --mc 200  # 研发版：附各代求解结果与预先计算的 Monte Carlo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bore_sim.config import SimConfig
from bore_sim.experiments import SCENARIOS, monte_carlo, scenario_config

from .server import STATIC, defaults, jsonable, plotly_bundle, run

IDEAL = "纯理想工况"


def build_payload(research: bool, scenarios: list[str], mc_runs: int) -> dict:
    runs, mc = {}, {}
    configs = {IDEAL: SimConfig().replace(errors={"enabled": False})}
    configs.update({name: scenario_config(name) for name in scenarios})
    for name, cfg in configs.items():
        print(f"计算 {name} …")
        runs[name] = run({"config": cfg.to_dict(), "demo": not research})
        runs[name]["config"] = jsonable(cfg.to_dict())
        if research and mc_runs > 0 and cfg.errors.enabled:
            res = monte_carlo(cfg, list(defaults()["solvers"]), mc_runs)
            mc[name] = jsonable({"runs": mc_runs, "datum": "EndToEnd", "results": res})
    return {"static": True, "research": research, "defaults": defaults(), "runs": runs, "mc": mc}


def build_html(payload: dict) -> str:
    bundle = plotly_bundle()
    if bundle is None:
        raise SystemExit("未安装 plotly，无法内嵌 plotly.min.js：uv pip install plotly")
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = html.replace('<link rel="stylesheet" href="/static/style.css">', f"<style>\n{css}\n</style>")
    html = html.replace('<script src="/static/plotly.min.js"></script>',
                        f"<script>{bundle.read_text(encoding='utf-8')}</script>")
    html = html.replace('<script src="/static/app.js"></script>',
                        f"<script>window.BORE_EMBED = {data};</script>\n<script>\n{app}\n</script>")
    return html


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--research", action="store_true", help="附带各代求解结果")
    parser.add_argument("--mc", type=int, default=0, help="研发版每个工况预先计算的 Monte Carlo 次数")
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = Path(args.out or ("export/孔对中仿真_研发版.html" if args.research else "export/孔对中仿真_展示版.html"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_html(build_payload(args.research, args.scenarios, args.mc)), encoding="utf-8")
    print(f"已导出 {out}（{out.stat().st_size / 1e6:.1f} MB）")


if __name__ == "__main__":
    main()
