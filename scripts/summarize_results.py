"""Summarize JSON result files produced by inclearn.

This utility is deliberately tolerant: it recursively searches for run_*.json
files and extracts the final task metrics used in the README tables.
"""
import argparse
import json
from pathlib import Path
import statistics as stats


def _safe_get(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def summarize(folder):
    rows = []
    for path in sorted(Path(folder).rglob("run_*.json")):
        with open(path) as f:
            obj = json.load(f)
        results = obj.get("results", [])
        if not results:
            continue
        final = results[-1]
        rows.append({
            "file": str(path),
            "label": _safe_get(obj, "config", "label", default=path.parent.name),
            "final_acc": _safe_get(final, "accuracy", "total"),
            "incremental_acc": final.get("incremental_accuracy"),
            "forgetting": final.get("forgetting"),
            "old_acc": final.get("old_accuracy"),
            "new_acc": final.get("new_accuracy"),
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", default="results")
    args = p.parse_args()
    rows = summarize(args.folder)
    by_label = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)

    print("label,n,final_acc,incremental_acc,forgetting,old_acc,new_acc")
    for label, group in sorted(by_label.items()):
        vals = {k: [g[k] for g in group if isinstance(g[k], (int, float))] for k in ["final_acc", "incremental_acc", "forgetting", "old_acc", "new_acc"]}
        parts = [label, str(len(group))]
        for k in ["final_acc", "incremental_acc", "forgetting", "old_acc", "new_acc"]:
            if vals[k]:
                mean = stats.mean(vals[k])
                sd = stats.stdev(vals[k]) if len(vals[k]) > 1 else 0.0
                parts.append(f"{mean:.4f}±{sd:.4f}")
            else:
                parts.append("")
        print(",".join(parts))


if __name__ == "__main__":
    main()
