#!/usr/bin/env python3
import argparse
import json
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from models.rsrp_cond_ddpm import (
    RSRPConditionalUNet1D,
    RSRPConditionalDDPM,
    DDPMSampler,
    DDIMSampler,
)
from dataset.util import dft_codebook_generation, generate_probing_matrix
from dataset.nonconvex_solver import (
    MaxMinSINRSOCP_DPP_A,
    maxmin_sinr_socp_one_group,
    channel_coupling_analysis,
)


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
        "sinr_user_db": (10 * np.log10(sinr + eps)).tolist(),
        "sinr_min_db": float(10 * np.log10(np.min(sinr) + eps)),
        "sum_rate": float(np.sum(np.log2(1.0 + sinr))),
    }


def fft_ri_to_w(x):
    wr = x[:, 0, :]
    wi = x[:, 1, :]
    return np.fft.ifft(wr + 1j * wi, axis=-1)


def w_mrt_from_h(H, P_total=1.0, eps=1e-12):
    W = np.conj(H)
    n = np.linalg.norm(W, axis=1, keepdims=True)
    W = W / np.maximum(n, eps)
    return normalize_total_power(W, P_total)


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


def parse_steps(s):
    if s is None or str(s).strip() == "":
        return []
    return [int(x.strip()) for x in str(s).split(",") if x.strip()]


def beam_pattern_db_nonconvex_style(w_u, d_lambda=0.5, theta_deg=None, db_floor=-40):
    if theta_deg is None:
        theta_deg = np.linspace(-90, 90, 361)
    n = np.arange(w_u.shape[-1]).reshape(-1, 1)
    a = np.exp(1j * 2 * np.pi * d_lambda * n * np.sin(np.deg2rad(theta_deg)))
    bp = np.abs((w_u.reshape(1, -1) @ a).flatten())
    bp_db = 20 * np.log10(bp + 1e-12)
    bp_db = bp_db - np.max(bp_db)
    bp_db = np.maximum(bp_db, db_floor)
    return theta_deg, bp_db


def sample_with_trace(ddpm, rsrp_prompt, out_shape, num_inference_steps, save_steps, seed, device, sampler_type="ddpm", ddim_eta=0.0):
    device = torch.device(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    model_param = next(ddpm.eps_model.parameters())
    dtype = model_param.dtype

    rsrp_prompt = rsrp_prompt.to(device=device, dtype=dtype)
    x = torch.randn(out_shape, generator=generator, device=device, dtype=dtype)

    if str(sampler_type).lower() == "ddim":
        sampler = DDIMSampler(
            generator=generator,
            num_training_steps=ddpm.timesteps,
            beta_start=float(ddpm.beta[0].item()),
            beta_end=float(ddpm.beta[-1].item()),
            eta=float(ddim_eta),
        )
    else:
        sampler = DDPMSampler(
            generator=generator,
            num_training_steps=ddpm.timesteps,
            beta_start=float(ddpm.beta[0].item()),
            beta_end=float(ddpm.beta[-1].item()),
        )
    sampler.set_inference_steps(num_inference_steps)

    avail = [int(t.item()) for t in sampler.timesteps]
    keep = sorted(set(min(avail, key=lambda v: abs(v - s)) for s in save_steps), reverse=True)

    traces = {}
    with torch.no_grad():
        for t in sampler.timesteps.to(device):
            t_int = int(t.item())
            t_batch = torch.full((x.shape[0],), t_int, device=device, dtype=torch.long)
            eps_pred = ddpm.eps_model(x, t_batch, rsrp_prompt)
            x = sampler.step(t_int, x, eps_pred)
            if t_int in keep:
                traces[t_int] = x.detach().cpu().float().numpy()

    if 0 not in traces:
        traces[0] = x.detach().cpu().float().numpy()
    return traces


def plot_timeline_super(sample_name, H, W_t_dict, W_single, W_soc, W_opt, W_mrt, save_path, users_to_plot=None, d_lambda=0.5, db_floor=-40):
    K = H.shape[0]
    if users_to_plot is None:
        users_to_plot = list(range(min(4, K)))
    users_to_plot = [u for u in users_to_plot if 0 <= u < K]

    steps = sorted(list(W_t_dict.keys()), reverse=True)
    cols = len(steps) + 5  # + single + soc + opt + mrt + coupling/sinr panel
    rows = len(users_to_plot)
    theta_deg = np.linspace(-90, 90, 361)
    theta_rad = np.deg2rad(theta_deg)

    fig = plt.figure(figsize=(3.1 * cols, 2.7 * rows))
    gs = fig.add_gridspec(rows, cols, wspace=0.35, hspace=0.45)

    coupling = channel_coupling_analysis(H, verbose=False, save=False)["C"]

    for r, u in enumerate(users_to_plot):
        # timeline W_t
        for c, t in enumerate(steps):
            ax = fig.add_subplot(gs[r, c], projection="polar")
            _, bp = beam_pattern_db_nonconvex_style(W_t_dict[t][u], d_lambda=d_lambda, theta_deg=theta_deg, db_floor=db_floor)
            ax.plot(theta_rad, bp, lw=1.6, color="tab:blue")
            ax.set_title(f"t={t}")
            ax.set_thetamin(-90); ax.set_thetamax(90)
            ax.set_theta_zero_location("N"); ax.set_theta_direction("anticlockwise")
            ax.set_rlim(db_floor, 0); ax.grid(True, alpha=0.45)

        labels = ["Single", "SOC", "W_sinr", "MRT"]
        mats = [W_single, W_soc, W_opt, W_mrt]
        colors = ["tab:cyan", "tab:green", "tab:red", "tab:orange"]
        for j, (lb, mat, col) in enumerate(zip(labels, mats, colors)):
            ax = fig.add_subplot(gs[r, len(steps) + j], projection="polar")
            _, bp = beam_pattern_db_nonconvex_style(mat[u], d_lambda=d_lambda, theta_deg=theta_deg, db_floor=db_floor)
            ax.plot(theta_rad, bp, lw=1.8, color=col)
            ax.set_title(lb)
            ax.set_thetamin(-90); ax.set_thetamax(90)
            ax.set_theta_zero_location("N"); ax.set_theta_direction("anticlockwise")
            ax.set_rlim(db_floor, 0); ax.grid(True, alpha=0.45)

        axc = fig.add_subplot(gs[r, len(steps) + 4])
        im = axc.imshow(coupling, aspect="auto")
        axc.set_title("Channel coupling")
        axc.set_xlabel("user j")
        axc.set_ylabel(f"user i (row {u})")
        fig.colorbar(im, ax=axc, fraction=0.046, pad=0.04)

    fig.suptitle(sample_name)
    fig.savefig(save_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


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
    ap.add_argument("--debug_save_first_n", type=int, default=8)
    ap.add_argument("--debug_trace_steps", type=str, default="1000,800,600,400,200,0")
    ap.add_argument("--users_to_plot", type=str, default="0,1,2,3")
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if args.num_shards == 1 and world > 1:
        args.num_shards = world
        args.shard_id = rank
    if not (0 <= args.shard_id < args.num_shards):
        raise ValueError(f"invalid shard config: shard_id={args.shard_id}, num_shards={args.num_shards}")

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

    print(
        f"[S2M] rank={rank} local_rank={os.environ.get('LOCAL_RANK','0')} shard={args.shard_id}/{args.num_shards} "
        f"device={device} split={args.split} local_groups={len(split_idx)} global_groups={len(split_all)}",
        flush=True,
    )

    K = int(a_m["users_per_group"])
    M = int(a_m["bs_antenna_num"])
    P_total = float(a_m.get("bs_total_power", 1.0))
    d_lambda = float(a_m.get("bs_antenna_spacing", 0.5))
    users_to_plot = [int(x.strip()) for x in str(args.users_to_plot).split(",") if x.strip()]
    trace_steps = parse_steps(args.debug_trace_steps)
    solver = MaxMinSINRSOCP_DPP_A(K, M, solver="CLARABEL", verbose=False)

    run_s = Path(args.single_ckpt).parent.name
    run_m = Path(args.multi_ckpt).parent.name
    base_key = (
        f"single2multi_{run_s}_to_{run_m}_{args.split}_"
        f"{args.sampler}s{int(args.num_inference_steps)}_eta{float(args.ddim_eta):.2f}_"
        f"G{int(args.max_groups)}"
    )
    if args.exp_tag:
        base_key = f"{base_key}_{args.exp_tag}"

    out_root = Path(args.out_dir) if args.out_dir is not None else (Path(args.output_folder) / "eval_outputs" / base_key)
    out = out_root / f"shard{args.shard_id:02d}of{args.num_shards:02d}" if args.num_shards > 1 else out_root
    out.mkdir(parents=True, exist_ok=True)
    debug_dir = out / "debug_samples"
    debug_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed + args.shard_id)
    torch.manual_seed(args.seed + args.shard_id)

    recs = []
    n_soc_fail = 0

    for local_n, ds_idx in enumerate(split_idx):
        if local_n % max(1, int(args.log_every)) == 0:
            print(f"[S2M][shard {args.shard_id:02d}] progress {local_n}/{len(split_idx)}", flush=True)

        H_true = H_group[ds_idx].astype(np.complex64)
        W_single = np.zeros((K, M), dtype=np.complex64)
        W_trace_dict = {}

        debug_this = local_n < int(args.debug_save_first_n)

        for u in range(K):
            H_u = H_true[u:u + 1, :]
            p_u = single_user_prompt(H_u, a_s).astype(np.float32)
            prompt = torch.tensor(p_u[None, :, :], dtype=torch.float32, device=device)

            seed_u = args.seed + int(ds_idx) * 100 + u
            if debug_this and len(trace_steps) > 0:
                traces = sample_with_trace(
                    ddpm_s,
                    rsrp_prompt=prompt,
                    out_shape=(1, 2, M),
                    num_inference_steps=args.num_inference_steps,
                    save_steps=trace_steps,
                    seed=seed_u,
                    device=str(device),
                    sampler_type=args.sampler,
                    ddim_eta=args.ddim_eta,
                )
                for t, x_t in traces.items():
                    w_t = fft_ri_to_w(x_t[0][None, :, :])[0]
                    W_trace_dict.setdefault(int(t), np.zeros((K, M), dtype=np.complex64))
                    W_trace_dict[int(t)][u] = w_t
                W_single[u] = W_trace_dict[min(W_trace_dict.keys())][u] if len(W_trace_dict) else fft_ri_to_w(ddpm_s.sample(
                    rsrp_prompt=prompt,
                    out_shape=(1, 2, M),
                    num_inference_steps=args.num_inference_steps,
                    seed=seed_u,
                    device=str(device),
                    sampler_type=args.sampler,
                    ddim_eta=args.ddim_eta,
                ).detach().cpu().numpy())[0]
            else:
                x = ddpm_s.sample(
                    rsrp_prompt=prompt,
                    out_shape=(1, 2, M),
                    num_inference_steps=args.num_inference_steps,
                    seed=seed_u,
                    device=str(device),
                    sampler_type=args.sampler,
                    ddim_eta=args.ddim_eta,
                )
                x = x.detach().cpu().numpy()[0]
                W_single[u] = fft_ri_to_w(x[None, :, :])[0]

        W_single = normalize_total_power(W_single, P_total)
        for t in list(W_trace_dict.keys()):
            W_trace_dict[t] = normalize_total_power(W_trace_dict[t], P_total)

        H_est = np.conj(W_single)
        H_est = H_est / np.maximum(np.linalg.norm(H_est, axis=1, keepdims=True), 1e-12)

        _, W_soc_mat = maxmin_sinr_socp_one_group(H_est, P_total, 0.0, solver_obj=solver)
        if W_soc_mat is None:
            n_soc_fail += 1
            print(f"[S2M][shard {args.shard_id:02d}] SOC failed at ds_idx={int(ds_idx)}", flush=True)
            continue

        W_soc = normalize_total_power(W_soc_mat.T.astype(np.complex64), P_total)
        W_opt_i = normalize_total_power(W_opt[ds_idx].astype(np.complex64), P_total)
        W_mrt = w_mrt_from_h(H_true, P_total=P_total)

        st_single = compute_sinr_stats(H_true, W_single, sigma2=0.0)
        st_soc = compute_sinr_stats(H_true, W_soc, sigma2=0.0)
        st_opt = compute_sinr_stats(H_true, W_opt_i, sigma2=0.0)
        st_mrt = compute_sinr_stats(H_true, W_mrt, sigma2=0.0)

        rec = {
            "ds_idx": int(ds_idx),
            "single_min_db": st_single["sinr_min_db"],
            "single_sum_rate": st_single["sum_rate"],
            "soc_from_single_min_db": st_soc["sinr_min_db"],
            "soc_from_single_sum_rate": st_soc["sum_rate"],
            "opt_min_db": st_opt["sinr_min_db"],
            "opt_sum_rate": st_opt["sum_rate"],
            "mrt_min_db": st_mrt["sinr_min_db"],
            "mrt_sum_rate": st_mrt["sum_rate"],
            "gap_soc_to_opt_min_db": st_soc["sinr_min_db"] - st_opt["sinr_min_db"],
            "gap_soc_to_mrt_min_db": st_soc["sinr_min_db"] - st_mrt["sinr_min_db"],
        }
        recs.append(rec)

        print(
            f"[S2M][shard {args.shard_id:02d}] ds_idx={int(ds_idx)} "
            f"single={st_single['sinr_min_db']:.3f}dB soc={st_soc['sinr_min_db']:.3f}dB "
            f"mrt={st_mrt['sinr_min_db']:.3f}dB opt={st_opt['sinr_min_db']:.3f}dB",
            flush=True,
        )

        if debug_this:
            sample_name = f"split-{args.split}_local{local_n:03d}_ds{int(ds_idx):05d}"
            np.savez_compressed(
                debug_dir / f"{sample_name}_artifacts.npz",
                H_true=H_true,
                H_est=H_est,
                W_single=W_single,
                W_soc=W_soc,
                W_opt=W_opt_i,
                W_mrt=W_mrt,
                stats=json.dumps(rec),
            )
            if len(W_trace_dict) > 0:
                for t, w_t in W_trace_dict.items():
                    np.savez_compressed(debug_dir / f"{sample_name}_wt_t{int(t):04d}.npz", W_t=w_t)
                plot_timeline_super(
                    sample_name=sample_name,
                    H=H_true,
                    W_t_dict=W_trace_dict,
                    W_single=W_single,
                    W_soc=W_soc,
                    W_opt=W_opt_i,
                    W_mrt=W_mrt,
                    save_path=str(debug_dir / f"{sample_name}_timeline_super.png"),
                    users_to_plot=users_to_plot,
                    d_lambda=d_lambda,
                    db_floor=-40,
                )


    (out / "single2multi_soc_metrics.json").write_text(json.dumps({"metrics": recs}, indent=2, ensure_ascii=False))

    # per-sample human-readable compare table (one file per shard)
    recs_sorted = sorted(recs, key=lambda x: int(x.get("ds_idx", -1)))
    csv_lines = [
        "ds_idx,single_min_db,soc_min_db,mrt_min_db,wsinr_min_db,gap_soc_to_opt_min_db,gap_soc_to_mrt_min_db,single_sum_rate,soc_sum_rate,mrt_sum_rate,wsinr_sum_rate"
    ]
    txt_lines = [
        "ds_idx | single(dB) | soc(dB) | mrt(dB) | wsinr(dB) | soc-opt(dB) | soc-mrt(dB)"
    ]
    for r in recs_sorted:
        csv_lines.append(
            f"{int(r['ds_idx'])},{r['single_min_db']:.6f},{r['soc_from_single_min_db']:.6f},{r['mrt_min_db']:.6f},{r['opt_min_db']:.6f},"
            f"{r['gap_soc_to_opt_min_db']:.6f},{r['gap_soc_to_mrt_min_db']:.6f},{r['single_sum_rate']:.6f},{r['soc_from_single_sum_rate']:.6f},"
            f"{r['mrt_sum_rate']:.6f},{r['opt_sum_rate']:.6f}"
        )
        txt_lines.append(
            f"{int(r['ds_idx']):5d} | {r['single_min_db']:9.3f} | {r['soc_from_single_min_db']:7.3f} | {r['mrt_min_db']:7.3f} | "
            f"{r['opt_min_db']:9.3f} | {r['gap_soc_to_opt_min_db']:11.3f} | {r['gap_soc_to_mrt_min_db']:11.3f}"
        )

    (out / "single2multi_soc_compare.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    (out / "single2multi_soc_compare.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    gap = np.array([r["gap_soc_to_opt_min_db"] for r in recs], dtype=float)
    gap_mrt = np.array([r["gap_soc_to_mrt_min_db"] for r in recs], dtype=float)
    summary = {
        "base_key": base_key,
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "n_local": int(len(recs)),
        "n_global_target": int(len(split_all)),
        "n_soc_fail": int(n_soc_fail),
        "gap_soc_to_opt_min_db": stat_or_none(gap),
        "gap_soc_to_mrt_min_db": stat_or_none(gap_mrt),
        "debug_dir": str(debug_dir),
    }
    (out / "single2multi_soc_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"[DONE] shard={args.shard_id:02d} n_local={len(recs)} soc_fail={n_soc_fail} out={out}", flush=True)


if __name__ == "__main__":
    main()
