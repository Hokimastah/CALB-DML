"""Run CALB-DML experiment scenarios from scenario_matrix.csv.

Examples
--------
python scripts/run_scenarios.py --scenario ham10000_3plus2_calb_kd --data-path data/ham10000 --device 0
python scripts/run_scenarios.py --contains ham10000_3plus2 --data-path data/ham10000 --device 0
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path


def _read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser("Run CALB-DML scenarios")
    parser.add_argument("--matrix", default="scenario_matrix.csv")
    parser.add_argument("--scenario", action="append", help="Exact scenario_id to run. Can be repeated.")
    parser.add_argument("--contains", help="Run all scenarios whose id contains this substring.")
    parser.add_argument("--data-path", required=True, help="Dataset root path, e.g. data/ham10000 or data/colorectal")
    parser.add_argument("--device", default="0", help="GPU id, or -1 for CPU")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = _read_rows(args.matrix)
    if args.scenario:
        selected = [r for r in rows if r["scenario_id"] in set(args.scenario)]
    elif args.contains:
        selected = [r for r in rows if args.contains in r["scenario_id"]]
    else:
        selected = rows

    if not selected:
        raise SystemExit("No scenarios selected.")

    for r in selected:
        cmd = [
            sys.executable, "-m", "inclearn",
            "--options", r["method_options"], r["setting_options"], r["order_options"],
            "--data-path", args.data_path,
            "--device", args.device,
            "--label", r["scenario_id"],
        ]
        print("\n[CALB-DML]", " ".join(cmd))
        if not args.dry_run:
            subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
