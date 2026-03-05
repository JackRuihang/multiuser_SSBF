#!/usr/bin/env python3
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import torch

from models.rsrp_cond_ddpm import RSRPConditionalUNet1D, RSRPConditionalDDPM
from dataset.util import dft_codebook_generation, generate_probing_matrix
from dataset.nonconvex_solver import MaxMinSINRSOCP_DPP_A, maxmin_sinr_socp_one_group


def dataset_cache_key(args_dict):
    keys = [
        "scenario", "folder_name", "channel_threshold", "target_snr",
        "DFT_codebook_size", "DFT_select_codebook_size", "num_groups", "users_per_group", "seed", "bs_total_power",
        "bs_antenna_num", "bs_antenna_spacing", "ue_antenna_num", "ofdm_selected_subcarriers",
    ]
    payload = {k: args_dict.get(k, None) for k in keys}
    payload["target_repr"] = "fft_ri_v1"
    payload["soc_sigma2_mode"] = "interference_only"
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def normalize_total_power(W, P_total=1.0, eps=1e-12):
    p = float(np.sum(np.abs(W) ** 2))
    if p <= eps:
        return W
    return W * np.sqrt(P_total / p)


def compute_sinr_stats(H, W, sigma2=0.0, eps=1e-12):
    G = H.conj() @ W.T
    Pmat = np.abs(G) ** 2
    desired = np.diag(Pmat)
    interf = Pmat.sum(axis=1) - desired
    sinr = desired / (interf + float(sigma2) + eps)
    return {
        "sinr_min_db": float(10 * np.log10(np.min(sinr) + eps)),
        "sum_rate": float(np.sum(np.log2(1.0 + sinr))),
    }


def fft_ri_to_w(x):
    wr = x[:, 0, :]
    wi = x[:, 1, :]
    return np.fft.ifft(wr + 1j * wi, axis=-1)


def single_user_prompt(H_user, cfg):
    dft = dft_codebook_generation(cfg["bs_antenna_num"], M=cfg["DFT_codebook_size"])
    probing = generate_probing_matrix(dft, cfg["DFT_select_codebook_size"], global_rank=0)
    Y = H_user @ probing
    clean = np.abs(Y) ** 2
    if cfg.get("target_snr", None) is None:
        return clean.astype(np.float32)
    p_ref = max(float(np.sum(np.abs(H_user) ** 2)), 1e-12)
    noise_power = p_ref / (10 ** (float(cfg["target_snr"]) / 10.0))
    std = np.sqrt(noise_power / 2.0)
    n = np.random.normal(0, std, clean.shape) + 1j * np.random.normal(0, std, clean.shape)
    return np.abs(Y + n) ** 2


def build_single_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    K = int(a["users_per_group"])
    assert K == 1, f"single-user ckpt required, got users_per_group={K}"

    net = RSRPConditionalUNet1D(
        in_channels=2,
        prompt_dim=int(a["DFT_select_codebook_size"]),
        base_channels=a["base_channels"],
        channel_mults=tuple(a["channel_mults"]),
        time_dim=a["time_dim"],
        context_dim=a["context_dim"],
        n_prompt_tokens=a["n_prompt_tokens"],
        attn_depth=a["attn_depth"],
        heads=a["heads"],
        dim_head=a["dim_head"],
        dropout=a["dropout"],
        res_blocks_per_level=a["res_blocks_per_level"],
        attn_levels=a["attn_levels"],
        context_layernorm=a["context_layernorm"],
        use_attn_in_up=a["use_attn_in_up"],
    )
    ddpm = RSRPConditionalDDPM(net, timesteps=a["timesteps"], beta_start=a["beta_start"], beta_end=a["beta_end"]).to(device)
    ddpm.load_state_dict(ck["model"], strict=True)
    ddpm.eval()
    return ddpm, a


def stat_or_none(x):
    if x.size == 0:
        return {"mean": None, "p50": None, "p90": None}
    return {
        "mean": float(np.mean(x)),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single_ckpt", required=True)
    ap.add_argument("--multi_ckpt", required=True)
    ap.add_argument("--split_indices_path", required=True)
    ap.add_argument("--dataset_cache_root", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--max_groups", type=int, default=128)
    ap.add_argument("--num_inference_steps", type=int, default=200)
    ap.add_argument("--sampler", default="ddim", choices=["ddpm", "ddim"])
    ap.add_argument("--ddim_eta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--output_folder", default="/home/ruihang/dataset/DeepMIMO/output")
    ap.add_argument("--exp_tag", default="")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--log_every", type=int, default=10)
    args = ap.parse_args()

    # torchrun auto-shard
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if args.num_shards == 1 and world > 1:
        args.num_shards = world
        args.shard_id = rank

    if not (0 <= args.shard_id < args.num_shards):
        raise ValueError(f"invalid shard config: shard_id={args.shard_id}, num_shards={args.num_shards}")

    # rank-local CUDA binding
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    ddpm_s, a_s = build_single_model(args.single_ckpt, device)

    ck_m = torch.load(args.multi_ckpt, map_location="cpu", weights_only=False)
    a_m = ck_m["args"]
    key = dataset_cache_key(a_m)
    cache_pt = Path(args.dataset_cache_root) / f"{a_m['scenario']}_{key}" / "dataset.pt"
    if not cache_pt.exists():
        raise FileNotFoundError(f"multi cache not found: {cache_pt}")

    obj = torch.load(cache_pt, map_location="cpu", weights_only=False)
    H_group = obj["H_group"]
    W_opt = obj["W_group"]

    split_obj = json.loads(Path(args.split_indices_path).read_text())
    split_all = split_obj[f"{args.split}_indices"][: args.max_groups]
    split_idx = split_all[args.shard_id::args.num_shards]

    print(f"[S2M] rank={rank} local_rank={os.environ.get('LOCAL_RANK','0')} shard={args.shard_id}/{args.num_shards} "
          f"device={device} split={args.split} local_groups={len(split_idx)} global_groups={len(split_all)}", flush=True)

    K = int(a_m["users_per_group"])
    M = int(a_m["bs_antenna_num"])
    P_total = float(a_m.get("bs_total_power", 1.0))
    solver = MaxMinSINRSOCP_DPP_A(K, M, solver="CLARABEL", verbose=False)

    np.random.seed(args.seed + args.shard_id)
    torch.manual_seed(args.seed + args.shard_id)
    recs = []

    for local_n, ds_idx in enumerate(split_idx):
        if local_n % max(1, int(args.log_every)) == 0:
            print(f"[S2M][shard {args.shard_id:02d}] progress {local_n}/{len(split_idx)}", flush=True)
        H_true = H_group[ds_idx].astype(np.complex64)
        W_single = np.zeros((K, M), dtype=np.complex64)

        for u in range(K):
            H_u = H_true[u:u + 1, :]
            p_u = single_user_prompt(H_u, a_s).astype(np.float32)
            prompt = torch.tensor(p_u[None, :, :], dtype=torch.float32, device=device)

            x = ddpm_s.sample(
                rsrp_prompt=prompt,
                out_shape=(1, 2, M),
                num_inference_steps=args.num_inference_steps,
                seed=args.seed + int(ds_idx) * 100 + u,
                device=str(device),
                sampler_type=args.sampler,
                ddim_eta=args.ddim_eta,
            )
            x = x.detach().cpu().numpy()[0]
            W_single[u] = fft_ri_to_w(x[None, :, :])[0]

        W_single = normalize_total_power(W_single, P_total)

        # H_est for SOC optimization; evaluation always uses H_true.
        H_est = np.conj(W_single)
        H_est = H_est / np.maximum(np.linalg.norm(H_est, axis=1, keepdims=True), 1e-12)

        _, W_soc_mat = maxmin_sinr_socp_one_group(H_est, P_total, 0.0, solver_obj=solver)
        if W_soc_mat is None:
            continue

        W_soc = normalize_total_power(W_soc_mat.T.astype(np.complex64), P_total)
        W_opt_i = normalize_total_power(W_opt[ds_idx].astype(np.complex64), P_total)

        st_single = compute_sinr_stats(H_true, W_single, sigma2=0.0)
        st_soc = compute_sinr_stats(H_true, W_soc, sigma2=0.0)
        st_opt = compute_sinr_stats(H_true, W_opt_i, sigma2=0.0)

        recs.append({
            "ds_idx": int(ds_idx),
            "single_min_db": st_single["sinr_min_db"],
            "single_sum_rate": st_single["sum_rate"],
            "soc_from_single_min_db": st_soc["sinr_min_db"],
            "soc_from_single_sum_rate": st_soc["sum_rate"],
            "opt_min_db": st_opt["sinr_min_db"],
            "opt_sum_rate": st_opt["sum_rate"],
            "gap_soc_to_opt_min_db": st_soc["sinr_min_db"] - st_opt["sinr_min_db"],
        })

    run_s = Path(args.single_ckpt).parent.name
    run_m = Path(args.multi_ckpt).parent.name
    base_key = (
        f"single2multi_{run_s}_to_{run_m}_{args.split}_"
        f"{args.sampler}s{int(args.num_inference_steps)}_eta{float(args.ddim_eta):.2f}_"
        f"G{int(args.max_groups)}"
    )
    if args.exp_tag:
        base_key = f"{base_key}_{args.exp_tag}"

    if args.out_dir is None:
        out_root = Path(args.output_folder) / "eval_outputs" / base_key
    else:
        out_root = Path(args.out_dir)

    if args.num_shards > 1:
        out = out_root / f"shard{args.shard_id:02d}of{args.num_shards:02d}"
    else:
        out = out_root

    out.mkdir(parents=True, exist_ok=True)

    (out / "single2multi_soc_metrics.json").write_text(json.dumps({"metrics": recs}, indent=2, ensure_ascii=False))

    gap = np.array([r["gap_soc_to_opt_min_db"] for r in recs], dtype=float)
    summary = {
        "base_key": base_key,
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "n_local": int(len(recs)),
        "n_global_target": int(len(split_all)),
        "gap_soc_to_opt_min_db": stat_or_none(gap),
    }
    (out / "single2multi_soc_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"[DONE] shard={args.shard_id:02d} n_local={len(recs)} out={out}", flush=True)


if __name__ == "__main__":
    import os
    main()
