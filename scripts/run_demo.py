"""Run the synthetic hybrid forecast and 24-hour dispatch demo.

Examples
    python scripts/run_demo.py
    python scripts/run_demo.py --plant plant_a
    python scripts/run_demo.py --export-samples
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hpp_dispatch.pipeline import run_demo  # noqa: E402
from hpp_dispatch.synthetic import export_samples  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic hydropower forecast and dispatch demo")
    parser.add_argument("--plant", default="plant_b", choices=("plant_a", "plant_b"))
    parser.add_argument(
        "--export-samples",
        action="store_true",
        help="Rewrite data/sample CSVs from the fixed random seed and exit",
    )
    args = parser.parse_args()
    if args.export_samples:
        paths = export_samples(ROOT / "data" / "sample")
        for path in paths:
            print(path.relative_to(ROOT))
        return
    report = run_demo(args.plant)
    print(f"{report['plant_id']} — {report['case_label']}")
    print(f"sample: {report['sample']} ({report['hours']} hours)")
    print(f"inflow MAE (48h one-step): {report['inflow_mae']:.3f} m3/s")
    print(f"persistence MAE:           {report['persistence_mae']:.3f} m3/s")
    print(f"level MAE (48h one-step):  {report['level_mae']:.3f} m")
    tau = report["tau_hours"]
    print(f"selected damping tau:      {'open-loop' if tau is None else f'{tau:.0f} h'}")
    print(f"tree backend:              inflow={report['tree_backend']}, level={report['level_backend']}")
    print("24h ex-post settlement on synthetic prices:")
    for plan in report["plans"]:
        print(
            f"  {plan['name']:<14} net={plan['net_revenue']:.1f}  "
            f"imbalance={plan['imbalance_cost']:.1f}  spill_m3={plan['spill_m3']:.1f}  "
            f"[{plan['solver']}]"
        )
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    destination = out_dir / "demo_summary.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
