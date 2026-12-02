"""模型失配稳健性实验：python run_robustness.py [--runs 200]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bore_sim.robustness import CASES, default_base, run_case, solver_name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--datum", default="EndToEnd")
    parser.add_argument("--out", default="results/robustness.json")
    args = parser.parse_args()

    keys = ["A", "B", "G1", "G2", "G2H", "G3", "G4"]
    base = default_base()
    print(f"基准工况：变孔径重力弯曲；{args.datum} 各孔最大位置误差的跨种子 RMS（μm），每项 {args.runs} 次")
    print(f"{'情况':<22}" + "".join(f"{k:>7}" for k in keys))
    table = {}
    for name, (overrides, factor) in CASES.items():
        res = run_case(base, overrides, factor, keys, args.runs, args.datum)
        table[name] = res
        print(f"{name:<22}" + "".join(f"{res[k]:>7.2f}" for k in keys))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    payload = {"solvers": {k: solver_name(k) for k in keys}, "datum": args.datum, "runs": args.runs, "table": table}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()
