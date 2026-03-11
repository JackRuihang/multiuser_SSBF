import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import matplotlib.pyplot as plt

from config.config import Config
from config.logging_config import setup_logging, log_info
from dataset.dataset import BeamformingDataset, run_debug_analyses, log_dataset_sinr_summary
from models.rsrp_cond_ddpm import RSRPConditionalUNet1D, RSRPConditionalDDPM, DDPMSampler, DDIMSampler
from models.rsrp_cond_dit import RSRPConditionalDiT1D


class CachedBeamformingDataset(torch.utils.data.Dataset):
    def __init__(self, power, fft_real, fft_imag, t_star, sigma2, user_idx, H_group=None):
        self.power = torch.as_tensor(power, dtype=torch.float32)
        self.fft_real = torch.as_tensor(fft_real, dtype=torch.float32)
        self.fft_imag = torch.as_tensor(fft_imag, dtype=torch.float32)
        self.t_star = torch.as_tensor(t_star, dtype=torch.float32)
        self.sigma2 = torch.as_tensor(sigma2, dtype=torch.float32)
        self.user_idx = torch.as_tensor(user_idx, dtype=torch.int64)
        self.H_group = None if H_group is None else torch.as_tensor(H_group)

    def __len__(self):
        return self.power.shape[0]

    def __getitem__(self, idx):
        y = torch.stack([self.fft_real[idx], self.fft_imag[idx]], dim=1)  # (K,2,M)
        return {
            "input_power": self.power[idx],
            "target_w_fft_ri": y,
            "target_t_star": self.t_star[idx],
            "sigma2": self.sigma2[idx],
            "user_idx": self.user_idx[idx],
            "H_group": (self.H_group[idx] if self.H_group is not None else None),
        }


def parse_args():
    p = argparse.ArgumentParser("Offline eval for RSRP Conditional DDPM")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    p.add_argument("--sample_indices", type=str, default=None, help="comma separated dataset indices within split")
    p.add_argument("--eval_num_groups", type=int, default=8, help="how many samples to visualize when sample_indices is not set")
    p.add_argument("--num_groups", type=int, default=None, help="optional dataset generation override; keep None to match training cache key")
    p.add_argument("--users_to_plot", type=str, default="0,1,2,3")
    p.add_argument("--num_inference_steps", type=int, default=1000)
    p.add_argument("--sampler", type=str, default="ddpm", choices=["ddpm", "ddim"], help="sampling solver")
    p.add_argument("--ddim_eta", type=float, default=0.0, help="DDIM eta (0=deterministic)")
    p.add_argument("--save_steps", type=str, default="", help="comma steps; empty => every 100 steps")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num_candidates", type=int, default=1, help="number of stochastic diffusion samples per group")
    p.add_argument("--candidate_select_metric", type=str, default="min_sinr", choices=["min_sinr", "sum_rate"], help="metric to select best candidate")
    p.add_argument("--full_split_metrics", action=argparse.BooleanOptionalAction, default=True, help="compute metrics over full split (train/val/test)")
    p.add_argument("--num_shards", type=int, default=1, help="number of eval shards for multi-GPU parallel eval")
    p.add_argument("--shard_id", type=int, default=0, help="current shard id in [0, num_shards)")
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--split_indices_path", type=str, default=None, help="path to split_indices.json from training run")

    # optional overrides (same names as config)
    p.add_argument("--scenario", type=str, default=None)
    p.add_argument("--folder_name", type=str, default=None)
    p.add_argument("--output_folder", type=str, default=None)
    p.add_argument("--dataset_cache_root", type=str, default=None)
    p.add_argument("--enable_dataset_cache", action=argparse.BooleanOptionalAction, default=None)
    return p.parse_args()


def merge_cfg(args):
    cfg = Config()
    for k, v in vars(cfg).items():
        if not hasattr(args, k) or getattr(args, k) is None:
            setattr(args, k, v)
    if args.seed is None:
        args.seed = cfg.seed
    return args


def _dataset_cache_key(args):
    keys = [
        "scenario", "folder_name", "channel_threshold", "target_snr",
        "DFT_codebook_size", "DFT_select_codebook_size", "num_groups", "users_per_group", "seed", "bs_total_power",
        "bs_antenna_num", "bs_antenna_spacing", "ue_antenna_num", "ofdm_selected_subcarriers",
    ]
    payload = {k: getattr(args, k, None) for k in keys}
    payload["target_repr"] = "fft_ri_v1"
    payload["soc_sigma2_mode"] = "interference_only"
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12], payload


def build_or_load_dataset(args):
    cache_root = Path(args.dataset_cache_root) if args.dataset_cache_root else (Path(args.output_folder) / "dataset_cache")
    key, _ = _dataset_cache_key(args)
    cache_pt = cache_root / f"{args.scenario}_{key}" / "dataset.pt"

    if args.enable_dataset_cache and cache_pt.exists():
        obj = torch.load(cache_pt, map_location="cpu", weights_only=False)
        log_info(f"[EVAL CACHE] loaded dataset from {cache_pt}")
        if ("H_group" in obj) and ("W_group" in obj):
            log_dataset_sinr_summary(obj["H_group"], obj["W_group"], obj["sigma2"], args.bs_total_power, global_rank=0, prefix="[EVAL CACHE SINR]")
            run_debug_analyses(obj["H_group"], obj["W_group"], obj["sigma2"], args, global_rank=0)
        elif getattr(args, "debug", False):
            log_info("[EVAL DEBUG] cache missing H_group/W_group, skip debug analyses.")
        return CachedBeamformingDataset(obj["power_measurements"], obj["w_fft_real"], obj["w_fft_imag"], obj["t_star"], obj["sigma2"], obj["user_idx"], H_group=obj.get("H_group", None))

    log_info("[EVAL CACHE] miss -> build BeamformingDataset")
    ds = BeamformingDataset(scenario=args.scenario, args=args, global_rank=0)
    log_dataset_sinr_summary(ds.H_group, ds.W_group, ds.sigma2, args.bs_total_power, global_rank=0, prefix="[EVAL BUILD SINR]")
    return CachedBeamformingDataset(ds.power_measurements, ds.w_fft_real, ds.w_fft_imag, ds.t_star, ds.sigma2, ds.user_idx, H_group=ds.H_group)




def apply_ckpt_train_args(args, cli_args, ckpt):
    """Use training-time args from checkpoint by default, unless user explicitly overrides via CLI."""
    train_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(train_args, dict):
        return args

    must_match = [
        "scenario", "folder_name", "channel_threshold", "target_snr",
        "DFT_codebook_size", "DFT_select_codebook_size", "num_groups", "users_per_group", "seed",
        "bs_total_power", "bs_antenna_num", "bs_antenna_spacing", "ue_antenna_num", "ofdm_selected_subcarriers",
        "train_ratio", "val_ratio",
        "model_name",
        "base_channels", "channel_mults", "time_dim", "context_dim", "n_prompt_tokens",
        "attn_depth", "heads", "dim_head", "dropout", "res_blocks_per_level", "attn_levels",
        "context_layernorm", "use_attn_in_up",
        "dit_hidden_size", "dit_depth", "dit_heads", "dit_dim_head", "dit_mlp_ratio",
        "dit_dropout", "dit_max_seq_len", "dit_use_conv_stem", "dit_prompt_attn_depth",
        "timesteps", "beta_start", "beta_end",
    ]

    # Parser defaults make it hard to tell whether a field was explicitly provided,
    # so for must_match fields we always follow checkpoint training args.
    for k in must_match:
        if k in train_args:
            setattr(args, k, train_args[k])

    # Keep explicit eval-side cache overrides if user passed them, otherwise follow ckpt.
    if getattr(cli_args, "dataset_cache_root", None) is None and ("dataset_cache_root" in train_args):
        args.dataset_cache_root = train_args["dataset_cache_root"]
    if getattr(cli_args, "enable_dataset_cache", None) is None and ("enable_dataset_cache" in train_args):
        args.enable_dataset_cache = train_args["enable_dataset_cache"]
    return args

def split_indices(n, train_ratio, val_ratio, seed):
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return {
        "train": perm[:n_train],
        "val": perm[n_train:n_train + n_val],
        "test": perm[n_train + n_val:],
    }


def fft_ri_to_w(fft_ri):
    # fft_ri: (K,2,M), channel0=real, channel1=imag of FFT(W)
    wr = fft_ri[:, 0, :]
    wi = fft_ri[:, 1, :]
    w_dft = wr + 1j * wi
    w = np.fft.ifft(w_dft, axis=-1)
    return w.astype(np.complex64)

def make_mrt_equal_power_from_H(H, P_total, eps=1e-30):
    # H: (K, M)
    K = H.shape[0]
    hk_norm = np.linalg.norm(H, axis=1) + eps
    U = H / hk_norm[:, None]
    W_mrt = np.sqrt(P_total / K) * U
    return W_mrt.astype(np.complex64)


def channel_coupling_matrix(H, eps=1e-12):
    Hn = H / (np.linalg.norm(H, axis=1, keepdims=True) + eps)
    C = np.abs(Hn @ Hn.conj().T)
    np.fill_diagonal(C, 1.0)
    return C

def normalize_total_power(W, P_total=1.0, eps=1e-30):
    p = float(np.sum(np.abs(W) ** 2))
    if p <= eps:
        return W
    return W * np.sqrt(float(P_total) / p)


def compute_sinr_stats(H, W, sigma2, eps=1e-30):
    # H:(K,M), W:(K,M)
    G = H.conj() @ W.T
    Pmat = np.abs(G) ** 2
    desired = np.diag(Pmat)
    interf = Pmat.sum(axis=1) - desired
    sinr = desired / (interf + float(sigma2) + eps)
    sum_rate = float(np.sum(np.log2(1.0 + sinr)))
    return {
        "sinr_user": sinr,
        "sinr_min": float(np.min(sinr)),
        "sinr_med": float(np.median(sinr)),
        "sinr_mean": float(np.mean(sinr)),
        "sinr_min_db": float(10 * np.log10(np.min(sinr) + eps)),
        "sinr_med_db": float(10 * np.log10(np.median(sinr) + eps)),
        "sinr_mean_db": float(10 * np.log10(np.mean(sinr) + eps)),
        "sum_rate": sum_rate,
    }


def beam_pattern_db(w_u, d_lambda=0.5, theta_deg=None, db_floor=-40):
    if theta_deg is None:
        theta_deg = np.linspace(-90, 90, 361)
    m = w_u.shape[-1]
    n = np.arange(m).reshape(-1, 1)
    A = np.exp(1j * 2 * np.pi * d_lambda * n * np.sin(np.deg2rad(theta_deg)))
    bp = np.abs((w_u.reshape(1, -1) @ A).flatten())
    bp_db = 20 * np.log10(bp + 1e-12)
    bp_db -= np.max(bp_db)
    bp_db = np.maximum(bp_db, db_floor)
    return theta_deg, bp_db


def beam_pattern_db_nonconvex_style(w_u, d_lambda=0.5, theta_deg=None, db_floor=-40):
    """Match the style used in dataset/nonconvex_solver.py plot_beam_pattern_polar_compare."""
    if theta_deg is None:
        theta_deg = np.linspace(-90, 90, 361)
    m = w_u.shape[-1]
    n = np.arange(m).reshape(-1, 1)
    array_response = np.exp(1j * 2 * np.pi * d_lambda * n * np.sin(np.deg2rad(theta_deg)))
    bp = np.abs((w_u.reshape(1, -1) @ array_response).flatten())
    eps = 1e-12
    bp_db = 20 * np.log10(bp + eps)
    bp_db -= np.max(bp_db)
    bp_db = np.maximum(bp_db, db_floor)
    return theta_deg, bp_db


def compare_bp_numeric(w, users_to_plot, d_lambda=0.5, theta_deg=None, db_floor=-40):
    metrics = []
    for u in users_to_plot:
        _, a = beam_pattern_db(w[u], d_lambda=d_lambda, theta_deg=theta_deg, db_floor=db_floor)
        _, b = beam_pattern_db_nonconvex_style(w[u], d_lambda=d_lambda, theta_deg=theta_deg, db_floor=db_floor)
        diff = a - b
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        max_abs = float(np.max(np.abs(diff)))
        corr = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else 1.0
        metrics.append({"user": int(u), "rmse_db": rmse, "max_abs_db": max_abs, "corr": corr})
    return metrics

def parse_int_list(s):
    if s is None or str(s).strip() == "":
        return []
    return [int(x.strip()) for x in str(s).split(",") if x.strip()]


def sample_with_trace(ddpm, rsrp_prompt, out_shape, num_inference_steps, save_steps, seed, device, sampler_type="ddpm", ddim_eta=0.0):
    device = torch.device(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    model_param = next(ddpm.eps_model.parameters())
    dtype = model_param.dtype

    rsrp_prompt = rsrp_prompt.to(device=device, dtype=dtype)
    x = torch.randn(out_shape, generator=generator, device=device, dtype=dtype)

    if str(sampler_type).lower() == "ddim":
        sampler = DDIMSampler(generator=generator, num_training_steps=ddpm.timesteps,
                              beta_start=float(ddpm.beta[0].item()), beta_end=float(ddpm.beta[-1].item()), eta=float(ddim_eta))
    else:
        sampler = DDPMSampler(generator=generator, num_training_steps=ddpm.timesteps,
                              beta_start=float(ddpm.beta[0].item()), beta_end=float(ddpm.beta[-1].item()))
    sampler.set_inference_steps(num_inference_steps)

    available = [int(t.item()) for t in sampler.timesteps]
    keep = sorted(set(min(available, key=lambda v: abs(v - s)) for s in save_steps), reverse=True)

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
    return traces, keep


def plot_fft_ri_diff_for_sample(sample_name, pred_r, pred_i, gt_r, gt_i, save_dir):
    """Visualize predicted vs GT FFT real/imag and absolute errors."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))

    im00 = axes[0, 0].imshow(gt_r, aspect='auto', cmap='coolwarm')
    axes[0, 0].set_title('GT FFT real')
    fig.colorbar(im00, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im01 = axes[0, 1].imshow(pred_r, aspect='auto', cmap='coolwarm')
    axes[0, 1].set_title('Pred FFT real')
    fig.colorbar(im01, ax=axes[0, 1], fraction=0.046, pad=0.04)

    real_abs = np.abs(pred_r - gt_r)
    im02 = axes[0, 2].imshow(real_abs, aspect='auto', cmap='magma')
    axes[0, 2].set_title('|real error|')
    fig.colorbar(im02, ax=axes[0, 2], fraction=0.046, pad=0.04)

    im_max = max(float(np.max(np.abs(gt_i))), float(np.max(np.abs(pred_i))), 1e-12)
    im10 = axes[1, 0].imshow(gt_i, aspect='auto', cmap='viridis', vmin=-im_max, vmax=im_max)
    axes[1, 0].set_title('GT FFT imag')
    fig.colorbar(im10, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im11 = axes[1, 1].imshow(pred_i, aspect='auto', cmap='viridis', vmin=-im_max, vmax=im_max)
    axes[1, 1].set_title('Pred FFT imag')
    fig.colorbar(im11, ax=axes[1, 1], fraction=0.046, pad=0.04)

    imag_abs = np.abs(pred_i - gt_i)
    im12 = axes[1, 2].imshow(imag_abs, aspect='auto', cmap='magma')
    axes[1, 2].set_title('|imag error|')
    fig.colorbar(im12, ax=axes[1, 2], fraction=0.046, pad=0.04)

    for r in range(2):
        for c in range(3):
            axes[r, c].set_xlabel('antenna idx')
            axes[r, c].set_ylabel('user idx')

    fig.suptitle(sample_name)
    fig.tight_layout()
    out_path = os.path.join(save_dir, f"{sample_name}_fft_ri_diff.png")
    fig.savefig(out_path, dpi=170, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_timeline_for_sample(sample_name, pred_traces, gt_w, w_mrt, H, users_to_plot, cfg, save_dir, db_floor=-40):
    theta_deg = np.linspace(-90, 90, 361)
    theta_rad = np.deg2rad(theta_deg)
    d_lambda = float(getattr(cfg, "bs_antenna_spacing", 0.5))

    steps = sorted(pred_traces.keys(), reverse=True)
    cols = len(steps) + 3  # + SINR-opt + MRT + coupling
    rows = len(users_to_plot)

    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.8 * rows), subplot_kw={"projection": "polar"})
    if rows == 1:
        axes = np.expand_dims(axes, 0)

    C = channel_coupling_matrix(H)

    for r, u in enumerate(users_to_plot):
        # timeline columns: predicted x_t
        for c, t in enumerate(steps):
            ax = axes[r, c]
            x_t = pred_traces[t][0]  # (2K,M)
            k = x_t.shape[0] // 2
            wr_t = x_t[:k, :]
            wi_t = x_t[k:, :]
            w_t = fft_ri_to_w(np.stack([wr_t, wi_t], axis=1))
            _, bp_db = beam_pattern_db_nonconvex_style(w_t[u], d_lambda=d_lambda, theta_deg=theta_deg, db_floor=db_floor)
            ax.plot(theta_rad, bp_db, linewidth=1.6, color="tab:blue")
            ax.set_title(f"t={t}")
            ax.set_thetamin(-90); ax.set_thetamax(90)
            ax.set_theta_zero_location("N"); ax.set_theta_direction("anticlockwise")
            ax.set_rlim(db_floor, 0)
            ax.grid(True, alpha=0.45)

        # SINR-opt (GT)
        ax_s = axes[r, len(steps)]
        _, bp_db_gt = beam_pattern_db_nonconvex_style(gt_w[u], d_lambda=d_lambda, theta_deg=theta_deg, db_floor=db_floor)
        ax_s.plot(theta_rad, bp_db_gt, linewidth=1.8, color="tab:red")
        ax_s.set_title("W_sinr")
        ax_s.set_thetamin(-90); ax_s.set_thetamax(90)
        ax_s.set_theta_zero_location("N"); ax_s.set_theta_direction("anticlockwise")
        ax_s.set_rlim(db_floor, 0)
        ax_s.grid(True, alpha=0.45)

        # MRT
        ax_m = axes[r, len(steps) + 1]
        _, bp_db_mrt = beam_pattern_db_nonconvex_style(w_mrt[u], d_lambda=d_lambda, theta_deg=theta_deg, db_floor=db_floor)
        ax_m.plot(theta_rad, bp_db_mrt, linewidth=1.8, color="tab:green")
        ax_m.set_title("W_mrt")
        ax_m.set_thetamin(-90); ax_m.set_thetamax(90)
        ax_m.set_theta_zero_location("N"); ax_m.set_theta_direction("anticlockwise")
        ax_m.set_rlim(db_floor, 0)
        ax_m.grid(True, alpha=0.45)

        # coupling heatmap (repeat each row)
        ax_c = fig.add_subplot(rows, cols, r * cols + (len(steps) + 3))
        # hide polar axis occupying this slot and replace with rectilinear axis
        axes[r, len(steps) + 2].set_visible(False)
        im = ax_c.imshow(C, aspect='auto')
        ax_c.set_title('Coupling')
        ax_c.set_xlabel('User j')
        ax_c.set_ylabel('User i')
        fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.04)

        axes[r, 0].set_ylabel(f"User {u}")

    fig.suptitle(sample_name)
    fig.tight_layout()
    out_path = os.path.join(save_dir, f"{sample_name}_timeline_super.png")
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path

def main():
    cli_args = parse_args()
    args = merge_cfg(cli_args)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    args = apply_ckpt_train_args(args, cli_args, ckpt)

    # If launched by torchrun and user didn't set sharding args, auto shard by rank.
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    env_rank = int(os.environ.get("RANK", "0"))
    if int(getattr(args, "num_shards", 1)) == 1 and env_world > 1:
        args.num_shards = env_world
        args.shard_id = env_rank

    if args.num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if not (0 <= args.shard_id < args.num_shards):
        raise ValueError(f"shard_id must be in [0, num_shards), got shard_id={args.shard_id}, num_shards={args.num_shards}")

    # torchrun multi-process: bind each rank to its own CUDA device
    if torch.cuda.is_available() and str(args.device).startswith("cuda"):
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.out_dir is None:
        ckpt_path = Path(args.ckpt)
        ckpt_name = ckpt_path.stem
        run_tag = ckpt_path.parent.name if ckpt_path.parent.name.startswith("run_") else "run_unknown"
        eval_key = (
            f"{run_tag}_{ckpt_name}"
            f"_{args.split}"
            f"_{args.sampler}s{int(args.num_inference_steps)}"
            f"_eta{float(args.ddim_eta):.2f}"
            f"_cand{int(max(1,args.num_candidates))}_{args.candidate_select_metric}"
        )
        if int(args.num_shards) > 1:
            args.out_dir = str(Path(args.output_folder) / "eval_outputs" / eval_key / f"shard{int(args.shard_id):02d}of{int(args.num_shards):02d}")
        else:
            args.out_dir = str(Path(args.output_folder) / "eval_outputs" / eval_key)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    setup_logging(os.path.join(args.out_dir, "eval.log"))

    dataset = build_or_load_dataset(args)

    split_idx = None
    split_file = args.split_indices_path
    if split_file is None:
        ckpt_parent = str(Path(args.ckpt).resolve().parent)
        cand = os.path.join(ckpt_parent, "split_indices.json")
        if os.path.exists(cand):
            split_file = cand

    if split_file is not None and os.path.exists(split_file):
        with open(split_file, "r", encoding="utf-8") as f:
            split_obj = json.load(f)
        key = f"{args.split}_indices"
        if key not in split_obj:
            raise ValueError(f"split file missing key: {key}")
        split_idx = [int(i) for i in split_obj[key]]
        log_info(f"[EVAL SPLIT] loaded {args.split} indices from {split_file} (N={len(split_idx)})")
    else:
        idx_map = split_indices(len(dataset), args.train_ratio, args.val_ratio, args.seed)
        split_idx = idx_map[args.split]
        log_info(f"[EVAL SPLIT] split file not found, fallback to seed split")

    # shard split for multi-GPU parallel eval
    full_split_idx = list(split_idx)
    if int(args.num_shards) > 1:
        split_idx = [idx for pos, idx in enumerate(full_split_idx) if (pos % int(args.num_shards)) == int(args.shard_id)]
        log_info(f"[SHARD] shard_id={args.shard_id}/{args.num_shards}, assigned {len(split_idx)} of {len(full_split_idx)} samples")

    if len(split_idx) == 0:
        raise ValueError(f"split={args.split} shard={args.shard_id}/{args.num_shards} is empty (full split size={len(full_split_idx)}).")

    if args.sample_indices:
        local_ids = parse_int_list(args.sample_indices)
    else:
        local_ids = list(range(min(args.eval_num_groups, len(split_idx))))

    users_to_plot_raw = parse_int_list(args.users_to_plot)
    save_steps = parse_int_list(args.save_steps)
    if len(save_steps) == 0:
        save_steps = list(range(args.num_inference_steps, -1, -100))
        if 0 not in save_steps:
            save_steps.append(0)
    log_info(f"Eval split={args.split}, shard={args.shard_id}/{args.num_shards}, device={device}, samples={local_ids}, users_req={users_to_plot_raw}, save_steps={save_steps}, num_candidates={args.num_candidates}, select_metric={args.candidate_select_metric}, sampler={args.sampler}, ddim_eta={args.ddim_eta}")

    first = dataset[split_idx[local_ids[0]]]
    target = first["target_w_fft_ri"]
    in_power = first["input_power"]
    k, _, m = target.shape
    in_channels = 2 * k
    prompt_dim = int(in_power.shape[-1])

    # Clamp users_to_plot to valid range [0, k-1].
    if not users_to_plot_raw:
        users_to_plot = list(range(min(k, 4)))
    else:
        users_to_plot = [u for u in users_to_plot_raw if 0 <= int(u) < k]
        if len(users_to_plot) == 0:
            users_to_plot = list(range(min(k, 4)))
        if len(users_to_plot) < len(users_to_plot_raw):
            log_info(f"[PLOT USERS] requested={users_to_plot_raw}, valid={users_to_plot} (K={k})")

    if getattr(args, "model_name", "unet") == "dit":
        net = RSRPConditionalDiT1D(
            in_channels=in_channels,
            prompt_dim=prompt_dim,
            hidden_size=args.dit_hidden_size,
            depth=args.dit_depth,
            heads=args.dit_heads,
            dim_head=args.dit_dim_head,
            mlp_ratio=args.dit_mlp_ratio,
            dropout=args.dit_dropout,
            time_dim=args.time_dim,
            context_dim=args.context_dim,
            max_seq_len=max(int(args.dit_max_seq_len), int(m)),
            use_conv_stem=args.dit_use_conv_stem,
            prompt_attn_depth=args.dit_prompt_attn_depth,
            context_layernorm=args.context_layernorm,
        )
    else:
        net = RSRPConditionalUNet1D(
            in_channels=in_channels,
            prompt_dim=prompt_dim,
            base_channels=args.base_channels,
            channel_mults=tuple(args.channel_mults),
            time_dim=args.time_dim,
            context_dim=args.context_dim,
            n_prompt_tokens=args.n_prompt_tokens,
            attn_depth=args.attn_depth,
            heads=args.heads,
            dim_head=args.dim_head,
            dropout=args.dropout,
            res_blocks_per_level=args.res_blocks_per_level,
            attn_levels=args.attn_levels if isinstance(args.attn_levels, str) else tuple(args.attn_levels),
            context_layernorm=args.context_layernorm,
            use_attn_in_up=args.use_attn_in_up,
        )
    ddpm = RSRPConditionalDDPM(net, timesteps=args.timesteps, beta_start=args.beta_start, beta_end=args.beta_end).to(device)

    try:
        ddpm.load_state_dict(ckpt["model"], strict=True)
    except RuntimeError as e:
        raise RuntimeError(
            f"Checkpoint/model mismatch: {e}\n"
            f"Likely cause: checkpoint was trained with old context architecture (flatten prompt), while eval.py uses new user-token context.\n"
            f"Please evaluate with a checkpoint trained after the context refactor, or checkout the old model code to evaluate old checkpoints."
        )
    ddpm.eval()

    saved = []
    numeric_checks = []
    eval_metrics = []
    fft_ri_metrics = []
    for li in local_ids:
        ds_idx = split_idx[li]
        batch = dataset[ds_idx]
        prompt = batch["input_power"].unsqueeze(0).to(device)
        gt_fft_ri = batch["target_w_fft_ri"].cpu().numpy()
        gt_w = fft_ri_to_w(gt_fft_ri)
        H = (batch["H_group"].cpu().numpy() if batch["H_group"] is not None else None)
        if H is None:
            raise RuntimeError("H_group is required for eval super figure (W_mrt/coupling). Please rebuild cache with H_group.")
        w_mrt = make_mrt_equal_power_from_H(H, float(args.bs_total_power))

        gt_r = gt_fft_ri[:, 0, :]
        gt_i = gt_fft_ri[:, 1, :]

        # power normalization for fair comparison
        P_total = float(getattr(args, "bs_total_power", 1.0))
        gt_w_n = normalize_total_power(gt_w, P_total=P_total)
        w_mrt_n = normalize_total_power(w_mrt, P_total=P_total)

        sigma2 = float(batch["sigma2"].item())
        st_sinr = compute_sinr_stats(H, gt_w_n, sigma2)
        st_mrt = compute_sinr_stats(H, w_mrt_n, sigma2)

        base_seed = int(args.seed if args.seed is not None else 0)
        cand_records = []
        best_seed = None
        best_score = -1e30
        best_pred = None

        for ci in range(int(max(1, args.num_candidates))):
            cand_seed = base_seed + int(li) * 1000 + int(ci)
            log_info(f"[CAND RUN] sample_local={li} cand={ci+1}/{int(max(1, args.num_candidates))} seed={cand_seed}")
            traces_c, _ = sample_with_trace(
                ddpm=ddpm,
                rsrp_prompt=prompt,
                out_shape=(1, in_channels, m),
                num_inference_steps=args.num_inference_steps,
                save_steps=[0],
                seed=cand_seed,
                device=str(device),
                sampler_type=args.sampler,
                ddim_eta=args.ddim_eta,
            )
            x0_c = traces_c[0][0]  # (2K, M)
            k_c = x0_c.shape[0] // 2
            pred_r_c = x0_c[:k_c, :]
            pred_i_c = x0_c[k_c:, :]
            pred_w_c = fft_ri_to_w(np.stack([pred_r_c, pred_i_c], axis=1))
            pred_w_c_n = normalize_total_power(pred_w_c, P_total=P_total)
            st_c = compute_sinr_stats(H, pred_w_c_n, sigma2)
            score = st_c["sinr_min"] if args.candidate_select_metric == "min_sinr" else st_c["sum_rate"]
            cand_records.append({
                "candidate_idx": int(ci),
                "seed": int(cand_seed),
                "metric": str(args.candidate_select_metric),
                "score": float(score),
                "sinr_min_db": float(st_c["sinr_min_db"]),
                "sum_rate": float(st_c["sum_rate"]),
            })
            if score > best_score:
                best_score = float(score)
                best_seed = int(cand_seed)
                best_pred = (pred_r_c, pred_i_c, pred_w_c_n, st_c, traces_c)

        pred_r, pred_i, pred_w_n, st_pred, best_traces0 = best_pred
        if int(max(1, args.num_candidates)) == 1:
            traces, _ = sample_with_trace(
                ddpm=ddpm,
                rsrp_prompt=prompt,
                out_shape=(1, in_channels, m),
                num_inference_steps=args.num_inference_steps,
                save_steps=save_steps,
                seed=best_seed,
                device=str(device),
                sampler_type=args.sampler,
                ddim_eta=args.ddim_eta,
            ) if save_steps != [0] else (best_traces0, [0])
        else:
            traces, _ = sample_with_trace(
                ddpm=ddpm,
                rsrp_prompt=prompt,
                out_shape=(1, in_channels, m),
                num_inference_steps=args.num_inference_steps,
                save_steps=save_steps,
                seed=best_seed,
                device=str(device),
                sampler_type=args.sampler,
                ddim_eta=args.ddim_eta,
            )

        sample_name = f"split-{args.split}_local{li:03d}_ds{ds_idx:05d}"
        out_png = plot_timeline_for_sample(sample_name, traces, gt_w_n, w_mrt_n, H, users_to_plot, args, args.out_dir)
        diff_png = plot_fft_ri_diff_for_sample(sample_name, pred_r, pred_i, gt_r, gt_i, args.out_dir)
        saved.append({"sample": sample_name, "index": int(ds_idx), "image": out_png, "fft_ri_diff_image": diff_png, "best_seed": int(best_seed), "num_candidates": int(max(1, args.num_candidates))})

        mrec = {
            "sample": sample_name,
            "index": int(ds_idx),
            "sigma2": sigma2,
            "num_candidates": int(max(1, args.num_candidates)),
            "candidate_select_metric": str(args.candidate_select_metric),
            "best_seed": int(best_seed),
            "candidate_scores": cand_records,
            "pred": {k: v for k, v in st_pred.items() if k != "sinr_user"},
            "sinr_opt": {k: v for k, v in st_sinr.items() if k != "sinr_user"},
            "mrt": {k: v for k, v in st_mrt.items() if k != "sinr_user"},
            "gain_min_pred_over_mrt": float((st_pred["sinr_min"] + 1e-30) / (st_mrt["sinr_min"] + 1e-30)),
            "pred_vs_mrt_min_db": float(st_pred["sinr_min_db"] - st_mrt["sinr_min_db"]),
            "pred_vs_wsinr_min_db": float(st_pred["sinr_min_db"] - st_sinr["sinr_min_db"]),
            "gap_min_pred_to_opt_db": float(st_pred["sinr_min_db"] - st_sinr["sinr_min_db"]),
        }
        eval_metrics.append(mrec)
        r_err = pred_r - gt_r
        i_err = pred_i - gt_i
        r_mae = float(np.mean(np.abs(r_err)))
        r_rmse = float(np.sqrt(np.mean(r_err ** 2)))
        i_mae = float(np.mean(np.abs(i_err)))
        i_rmse = float(np.sqrt(np.mean(i_err ** 2)))
        fft_ri_metrics.append({
            "sample": sample_name,
            "index": int(ds_idx),
            "fft_real_mae": r_mae,
            "fft_real_rmse": r_rmse,
            "fft_imag_mae": i_mae,
            "fft_imag_rmse": i_rmse,
        })

        log_info(f"[CAND] {sample_name} | best_seed={best_seed} | candidates={int(max(1, args.num_candidates))} | metric={args.candidate_select_metric}")
        log_info(
            f"[SINR] {sample_name} | "
            f"pred(min/med/mean)={st_pred['sinr_min_db']:.2f}/{st_pred['sinr_med_db']:.2f}/{st_pred['sinr_mean_db']:.2f} dB | "
            f"mrt={st_mrt['sinr_min_db']:.2f}/{st_mrt['sinr_med_db']:.2f}/{st_mrt['sinr_mean_db']:.2f} dB | "
            f"opt={st_sinr['sinr_min_db']:.2f}/{st_sinr['sinr_med_db']:.2f}/{st_sinr['sinr_mean_db']:.2f} dB"
        )
        log_info(f"[FFT_RI] {sample_name} | real_mae={r_mae:.4e}, real_rmse={r_rmse:.4e}, imag_mae={i_mae:.4e}, imag_rmse={i_rmse:.4e}")

        log_info(f"[Saved] {out_png}")
        log_info(f"[Saved] {diff_png}")

    full_eval_metrics = []
    if args.full_split_metrics:
        log_info(f"[FULL] start full-split metrics over {len(split_idx)} samples (no extra plotting)")
        base_seed_full = int(args.seed if args.seed is not None else 0)
        for pos, ds_idx in enumerate(split_idx):
            if (pos + 1) % max(1, len(split_idx) // 10) == 0 or pos == 0:
                log_info(f"[FULL] progress {pos+1}/{len(split_idx)}")
            batch = dataset[ds_idx]
            prompt = batch["input_power"].unsqueeze(0).to(device)
            gt_fft_ri = batch["target_w_fft_ri"].cpu().numpy()
            gt_w = fft_ri_to_w(gt_fft_ri)
            H = (batch["H_group"].cpu().numpy() if batch["H_group"] is not None else None)
            if H is None:
                raise RuntimeError("H_group is required for full-split metrics. Please rebuild cache with H_group.")
            w_mrt = make_mrt_equal_power_from_H(H, float(args.bs_total_power))

            P_total = float(getattr(args, "bs_total_power", 1.0))
            gt_w_n = normalize_total_power(gt_w, P_total=P_total)
            w_mrt_n = normalize_total_power(w_mrt, P_total=P_total)
            sigma2 = float(batch["sigma2"].item())
            st_sinr = compute_sinr_stats(H, gt_w_n, sigma2)
            st_mrt = compute_sinr_stats(H, w_mrt_n, sigma2)

            cand_records = []
            best_seed = None
            best_score = -1e30
            st_pred = None
            for ci in range(int(max(1, args.num_candidates))):
                cand_seed = base_seed_full + int(pos) * 1000 + int(ci)
                traces_c, _ = sample_with_trace(
                    ddpm=ddpm,
                    rsrp_prompt=prompt,
                    out_shape=(1, in_channels, m),
                    num_inference_steps=args.num_inference_steps,
                    save_steps=[0],
                    seed=cand_seed,
                    device=str(device),
                    sampler_type=args.sampler,
                    ddim_eta=args.ddim_eta,
                )
                x0_c = traces_c[0][0]
                k_c = x0_c.shape[0] // 2
                pred_r_c = x0_c[:k_c, :]
                pred_i_c = x0_c[k_c:, :]
                pred_w_c = fft_ri_to_w(np.stack([pred_r_c, pred_i_c], axis=1))
                pred_w_c_n = normalize_total_power(pred_w_c, P_total=P_total)
                st_c = compute_sinr_stats(H, pred_w_c_n, sigma2)
                score = st_c["sinr_min"] if args.candidate_select_metric == "min_sinr" else st_c["sum_rate"]
                cand_records.append({
                    "candidate_idx": int(ci),
                    "seed": int(cand_seed),
                    "metric": str(args.candidate_select_metric),
                    "score": float(score),
                    "sinr_min_db": float(st_c["sinr_min_db"]),
                    "sum_rate": float(st_c["sum_rate"]),
                })
                if score > best_score:
                    best_score = float(score)
                    best_seed = int(cand_seed)
                    st_pred = st_c

            full_eval_metrics.append({
                "sample": f"split-{args.split}_full{pos:05d}_ds{ds_idx:05d}",
                "index": int(ds_idx),
                "sigma2": sigma2,
                "num_candidates": int(max(1, args.num_candidates)),
                "candidate_select_metric": str(args.candidate_select_metric),
                "best_seed": int(best_seed),
                "candidate_scores": cand_records,
                "pred": {k: v for k, v in st_pred.items() if k != "sinr_user"},
                "sinr_opt": {k: v for k, v in st_sinr.items() if k != "sinr_user"},
                "mrt": {k: v for k, v in st_mrt.items() if k != "sinr_user"},
                "gain_min_pred_over_mrt": float((st_pred["sinr_min"] + 1e-30) / (st_mrt["sinr_min"] + 1e-30)),
                "pred_vs_mrt_min_db": float(st_pred["sinr_min_db"] - st_mrt["sinr_min_db"]),
                "pred_vs_wsinr_min_db": float(st_pred["sinr_min_db"] - st_sinr["sinr_min_db"]),
                "gap_min_pred_to_opt_db": float(st_pred["sinr_min_db"] - st_sinr["sinr_min_db"]),
            })
        log_info("[FULL] finished full-split metrics")
    else:
        full_eval_metrics = list(eval_metrics)

    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "ckpt": args.ckpt,
            "split": args.split,
            "sample_local_ids": local_ids,
            "save_steps": save_steps,
            "users_to_plot": users_to_plot,
            "saved": saved,
            "full_split_metrics": bool(args.full_split_metrics),
            "num_shards": int(args.num_shards),
            "shard_id": int(args.shard_id),
            "sampler": str(args.sampler),
            "ddim_eta": float(args.ddim_eta),
        }, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.out_dir, "compare_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"checks": numeric_checks}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.out_dir, "eval_sinr_metrics_samples.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": eval_metrics}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.out_dir, "eval_sinr_metrics_full.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": full_eval_metrics}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.out_dir, "eval_sinr_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": full_eval_metrics}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.out_dir, "eval_fft_ri_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": fft_ri_metrics}, f, ensure_ascii=False, indent=2)

    if len(full_eval_metrics) > 0:
        import numpy as _np
        pred_vs_mrt = _np.array([m["pred_vs_mrt_min_db"] for m in full_eval_metrics], dtype=float)
        pred_vs_opt = _np.array([m["pred_vs_wsinr_min_db"] for m in full_eval_metrics], dtype=float)
        pred_min = _np.array([m["pred"]["sinr_min_db"] for m in full_eval_metrics], dtype=float)
        mrt_min = _np.array([m["mrt"]["sinr_min_db"] for m in full_eval_metrics], dtype=float)
        opt_min = _np.array([m["sinr_opt"]["sinr_min_db"] for m in full_eval_metrics], dtype=float)

        summary = {
            "n_samples": int(len(full_eval_metrics)),
            "pred_min_sinr_db": {
                "mean": float(_np.mean(pred_min)),
                "p50": float(_np.percentile(pred_min, 50)),
                "p90": float(_np.percentile(pred_min, 90)),
            },
            "pred_vs_mrt_min_db": {
                "mean": float(_np.mean(pred_vs_mrt)),
                "p50": float(_np.percentile(pred_vs_mrt, 50)),
                "p90": float(_np.percentile(pred_vs_mrt, 90)),
            },
            "pred_vs_wsinr_min_db": {
                "mean": float(_np.mean(pred_vs_opt)),
                "p50": float(_np.percentile(pred_vs_opt, 50)),
                "p90": float(_np.percentile(pred_vs_opt, 90)),
            },
            "mrt_min_sinr_db": {"mean": float(_np.mean(mrt_min))},
            "wsinr_min_sinr_db": {"mean": float(_np.mean(opt_min))},
        }
        with open(os.path.join(args.out_dir, "eval_sinr_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        log_info(
            "[SUMMARY] "
            f"pred_min(mean/p50/p90)={summary['pred_min_sinr_db']['mean']:.2f}/"
            f"{summary['pred_min_sinr_db']['p50']:.2f}/{summary['pred_min_sinr_db']['p90']:.2f} dB | "
            f"pred_vs_mrt(mean/p50/p90)={summary['pred_vs_mrt_min_db']['mean']:.2f}/"
            f"{summary['pred_vs_mrt_min_db']['p50']:.2f}/{summary['pred_vs_mrt_min_db']['p90']:.2f} dB | "
            f"pred_vs_wsinr(mean/p50/p90)={summary['pred_vs_wsinr_min_db']['mean']:.2f}/"
            f"{summary['pred_vs_wsinr_min_db']['p50']:.2f}/{summary['pred_vs_wsinr_min_db']['p90']:.2f} dB"
        )

    log_info(f"Done. outputs in {args.out_dir}")


if __name__ == "__main__":
    main()
