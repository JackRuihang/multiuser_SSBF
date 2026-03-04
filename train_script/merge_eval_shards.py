#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path
import numpy as np


def load_metrics(d: Path):
    p1 = d / "eval_sinr_metrics_full.json"
    p2 = d / "eval_sinr_metrics.json"
    p = p1 if p1.exists() else p2
    if not p.exists():
        return []
    try:
        obj = json.loads(p.read_text())
        return obj.get("metrics", [])
    except Exception:
        return []


def summarize(metrics):
    if not metrics:
        return {"n_samples": 0}
    pred_vs_mrt = np.array([m.get("pred_vs_mrt_min_db", np.nan) for m in metrics], dtype=float)
    pred_vs_opt = np.array([m.get("pred_vs_wsinr_min_db", np.nan) for m in metrics], dtype=float)
    pred_min = np.array([m.get("pred", {}).get("sinr_min_db", np.nan) for m in metrics], dtype=float)
    mrt_min = np.array([m.get("mrt", {}).get("sinr_min_db", np.nan) for m in metrics], dtype=float)
    opt_min = np.array([m.get("sinr_opt", {}).get("sinr_min_db", np.nan) for m in metrics], dtype=float)

    def clean(x):
        return x[np.isfinite(x)]

    pred_vs_mrt = clean(pred_vs_mrt)
    pred_vs_opt = clean(pred_vs_opt)
    pred_min = clean(pred_min)
    mrt_min = clean(mrt_min)
    opt_min = clean(opt_min)

    def stat(x):
        if x.size == 0:
            return {"mean": None, "p50": None, "p90": None}
        return {
            "mean": float(np.mean(x)),
            "p50": float(np.percentile(x, 50)),
            "p90": float(np.percentile(x, 90)),
        }

    return {
        "n_samples": int(len(metrics)),
        "pred_min_sinr_db": stat(pred_min),
        "pred_vs_mrt_min_db": stat(pred_vs_mrt),
        "pred_vs_wsinr_min_db": stat(pred_vs_opt),
        "mrt_min_sinr_db": {"mean": float(np.mean(mrt_min)) if mrt_min.size else None},
        "wsinr_min_sinr_db": {"mean": float(np.mean(opt_min)) if opt_min.size else None},
    }


def group_shard_dirs(root: Path):
    # Support both legacy flat dirs: <base>_shardXXofYY
    # and new nested dirs: <base>/shardXXofYY
    pat_flat = re.compile(r"^(?P<base>.+)_shard\d+of\d+$")
    pat_shard = re.compile(r"^shard\d+of\d+$")
    groups = {}

    for d in root.iterdir():
        if not d.is_dir():
            continue

        m = pat_flat.match(d.name)
        if m:
            base = m.group("base")
            groups.setdefault(base, []).append(d)
            continue

        sub_shards = [x for x in d.iterdir() if x.is_dir() and pat_shard.match(x.name)]
        if sub_shards:
            groups.setdefault(d.name, []).extend(sorted(sub_shards, key=lambda x: x.name))

    return groups


def main():
    ap = argparse.ArgumentParser("merge eval shard outputs")
    ap.add_argument("--eval_outputs_root", type=str, default="/home/ruihang/dataset/DeepMIMO/output/eval_outputs")
    ap.add_argument("--base", type=str, default=None, help="base run name before _shardXXofYY")
    ap.add_argument("--latest", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    root = Path(args.eval_outputs_root)
    if not root.exists():
        raise SystemExit(f"root not found: {root}")

    groups = group_shard_dirs(root)
    if not groups:
        raise SystemExit("no shard directories found")

    base = args.base
    if base is None:
        if args.latest:
            base = max(groups.keys(), key=lambda b: max(d.stat().st_mtime for d in groups[b]))
        else:
            base = sorted(groups.keys())[-1]

    shards = sorted(groups.get(base, []), key=lambda d: d.name)
    if not shards:
        raise SystemExit(f"no shards for base={base}")

    merged_metrics = []
    sources = []
    for d in shards:
        ms = load_metrics(d)
        merged_metrics.extend(ms)
        sources.append({"dir": str(d), "n_metrics": len(ms)})

    # If shards are nested under root/base, put merged there; else keep legacy root/base_merged
    first_dir = shards[0]
    if first_dir.parent != root:
        out_dir = first_dir.parent / "merged"
    else:
        out_dir = root / f"{base}_merged"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "eval_sinr_metrics_merged.json").write_text(
        json.dumps({"metrics": merged_metrics}, ensure_ascii=False, indent=2)
    )
    summary = summarize(merged_metrics)
    (out_dir / "eval_sinr_summary_merged.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    (out_dir / "shard_sources.json").write_text(
        json.dumps({"base": base, "sources": sources}, ensure_ascii=False, indent=2)
    )

    print(f"[MERGE] base={base}")
    print(f"[MERGE] shards={len(shards)}, metrics={len(merged_metrics)}")
    print(f"[MERGE] out_dir={out_dir}")


if __name__ == "__main__":
    main()
