#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import numpy as np
import re


def stat(x):
    if x.size == 0:
        return {"mean": None, "p50": None, "p90": None}
    return {
        "mean": float(np.mean(x)),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_outputs_root", default="/home/ruihang/dataset/DeepMIMO/output/eval_outputs")
    ap.add_argument("--base", required=True)
    args = ap.parse_args()

    root = Path(args.eval_outputs_root) / args.base
    if not root.exists():
        raise SystemExit(f"base dir not found: {root}")

    pat = re.compile(r"^shard\d+of\d+$")
    shards = sorted([d for d in root.iterdir() if d.is_dir() and pat.match(d.name)], key=lambda p: p.name)
    if not shards:
        # single process case
        shards = [root]

    merged = []
    for s in shards:
        p = s / "single2multi_soc_metrics.json"
        if not p.exists():
            continue
        obj = json.loads(p.read_text())
        merged.extend(obj.get("metrics", []))

    out = root / "merged"
    out.mkdir(parents=True, exist_ok=True)
    (out / "single2multi_soc_metrics_merged.json").write_text(json.dumps({"metrics": merged}, indent=2, ensure_ascii=False))

    gap = np.array([m.get("gap_soc_to_opt_min_db", np.nan) for m in merged], dtype=float)
    gap = gap[np.isfinite(gap)]
    summary = {
        "base": args.base,
        "n_samples": int(len(merged)),
        "gap_soc_to_opt_min_db": stat(gap),
    }
    (out / "single2multi_soc_summary_merged.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[MERGED] out={out} n={len(merged)}")


if __name__ == "__main__":
    main()
