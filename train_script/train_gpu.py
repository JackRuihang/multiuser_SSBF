#!/usr/bin/env python3
import time
import argparse
import subprocess
import re
import torch


def query_gpus():
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True)
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) != 3:
            continue
        rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return rows


def query_compute_pids_by_gpu():
    try:
        out = subprocess.check_output(["nvidia-smi", "pmon", "-c", "1", "-s", "um"], text=True)
    except Exception:
        return {}
    m = {}
    for line in out.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        cols = re.split(r"\s+", line)
        if len(cols) < 2:
            continue
        try:
            g = int(cols[0])
        except Exception:
            continue
        pid_col = cols[1]
        if pid_col != '-':
            m[g] = m.get(g, 0) + 1
    return m


def pick_two_free(max_mem_mb: int, max_util: int):
    rows = query_gpus()
    pmap = query_compute_pids_by_gpu()
    cands = []
    for idx, mem, util in rows:
        if mem <= max_mem_mb and util <= max_util and pmap.get(idx, 0) == 0:
            cands.append(idx)
    return cands[:2]


def hold_gpu(gpu_idx: int, mem_ratio: float, mat_size: int):
    dev = torch.device(f"cuda:{gpu_idx}")
    props = torch.cuda.get_device_properties(dev)
    total = props.total_memory
    target = int(total * mem_ratio)
    n = max(1, target // 4)

    holder = torch.empty(n, dtype=torch.float32, device=dev)
    print(f"[HOLD] GPU {gpu_idx}: reserved ~{target/1024/1024/1024:.2f} GB", flush=True)

    while True:
        a = torch.randn((mat_size, mat_size), device=dev)
        b = torch.randn((mat_size, mat_size), device=dev)
        _ = a @ b
        del a, b, _
        torch.cuda.synchronize(dev)
        time.sleep(0.05)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-mem-mb", type=int, default=800)
    ap.add_argument("--max-util", type=int, default=10)
    ap.add_argument("--poll-sec", type=int, default=5)
    ap.add_argument("--mem-ratio", type=float, default=0.85)
    ap.add_argument("--mat-size", type=int, default=2048)
    ap.add_argument("--gpu-ids", type=str, default="", help="fixed gpu ids csv, e.g. 0,1")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA not available"

    if args.gpu_ids.strip():
        picked = [int(x.strip()) for x in args.gpu_ids.split(',') if x.strip()]
        if len(picked) != 2:
            raise ValueError("--gpu-ids must provide exactly 2 gpu ids, e.g. 0,1")
    else:
        picked = []
        while len(picked) < 2:
            picked = pick_two_free(args.max_mem_mb, args.max_util)
            if len(picked) < 2:
                print(f"[HOLD] waiting 2 free GPUs (mem<={args.max_mem_mb}MB util<={args.max_util}%) ...", flush=True)
                time.sleep(args.poll_sec)

    print(f"[HOLD] selected GPUs: {picked}", flush=True)

    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    procs = []
    for g in picked:
        p = mp.Process(target=hold_gpu, args=(g, args.mem_ratio, args.mat_size), daemon=False)
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
