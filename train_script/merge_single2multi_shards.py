#!/usr/bin/env python3
import argparse
import json
import math
import re
from pathlib import Path


def is_finite_number(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def stat(vals):
    vals = [float(v) for v in vals if is_finite_number(v)]
    if not vals:
        return {"mean": None, "p50": None, "p90": None}
    vals.sort()
    return {
        "mean": float(sum(vals) / len(vals)),
        "p50": percentile(vals, 50),
        "p90": percentile(vals, 90),
    }


def summarize_metrics(metrics):
    keys = set()
    for m in metrics:
        keys.update(m.keys())

    summary = {}
    for k in sorted(keys):
        if k in {"ds_idx", "sample_idx", "idx"}:
            continue
        vals = [m.get(k) for m in metrics]
        vals = [v for v in vals if is_finite_number(v)]
        if vals:
            summary[k] = stat(vals)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_outputs_root", default="/home/ruihang/dataset/DeepMIMO/output/eval_outputs")
    ap.add_argument("--base", required=True, help="Experiment dir name under eval_outputs_root, or an absolute path to that dir")
    args = ap.parse_args()

    base_path = Path(args.base)
    if base_path.is_absolute():
        root = base_path
        base_name = base_path.name
    else:
        root = Path(args.eval_outputs_root) / args.base
        base_name = args.base

    if not root.exists():
        raise SystemExit(f"base dir not found: {root}")

    pat = re.compile(r"^shard\d+of\d+$")
    shards = sorted(
        [d for d in root.iterdir() if d.is_dir() and pat.match(d.name)],
        key=lambda p: p.name,
    )
    if not shards:
        shards = [root]

    merged = []
    shard_summaries = []
    for s in shards:
        metrics_p = s / "single2multi_soc_metrics.json"
        if metrics_p.exists():
            obj = json.loads(metrics_p.read_text())
            merged.extend(obj.get("metrics", []))
        summary_p = s / "single2multi_soc_summary.json"
        if summary_p.exists():
            try:
                shard_summaries.append(json.loads(summary_p.read_text()))
            except Exception:
                pass

    out = root / "merged"
    out.mkdir(parents=True, exist_ok=True)
    (out / "single2multi_soc_metrics_merged.json").write_text(
        json.dumps({"metrics": merged}, indent=2, ensure_ascii=False)
    )

    summary = {
        "base": base_name,
        "root": str(root),
        "n_samples": int(len(merged)),
        "n_shards_found": len(shards),
        "shards": [s.name for s in shards],
    }

    if shard_summaries:
        summary["n_local_total"] = int(sum(int(s.get("n_local", 0) or 0) for s in shard_summaries))
        summary["n_soc_fail_total"] = int(sum(int(s.get("n_soc_fail", 0) or 0) for s in shard_summaries))
        nums = [s.get("num_shards") for s in shard_summaries if isinstance(s.get("num_shards"), int)]
        if nums:
            summary["num_shards_declared"] = nums[0]

    summary.update(summarize_metrics(merged))

    (out / "single2multi_soc_summary_merged.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    print(f"[MERGED] out={out} n={len(merged)} shards={len(shards)}")


if __name__ == "__main__":
    main()
