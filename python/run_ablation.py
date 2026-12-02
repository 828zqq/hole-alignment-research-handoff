"""逐代消融 Monte Carlo：python run_ablation.py [--runs 200] [--datum EndToEnd]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bore_sim.experiments import SCENARIOS, monte_carlo, scenario_config
from bore_sim.solvers import SOLVERS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--datum", default="EndToEnd", choices=["EndToEnd", "LSQ", "FirstBore"])
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    parser.add_argument("--out", default="results/ablation.json")
    args = parser.parse_args()

    keys = list(SOLVERS)
    table = {}
    print(f"基准 {args.datum}，每工况 {args.runs} 次；数值为各孔最大位置误差的跨种子 RMS（μm）")
    print(f"{'工况':<12}" + "".join(f"{k:>8}" for k in keys))
    for name in args.scenarios:
        res = monte_carlo(scenario_config(name), keys, args.runs, args.datum)
        table[name] = {k: {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in res.items()}
        print(f"{name:<12}" + "".join(f"{res[k]['rms_max_um']:>8.2f}" for k in keys))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()
