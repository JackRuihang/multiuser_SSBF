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
from dataset.dataset import BeamformingDataset
from models.rsrp_cond_ddpm import RSRPConditionalUNet1D, RSRPConditionalDDPM, DDPMSampler


class CachedBeamformingDataset(torch.utils.data.Dataset):
    def __init__(self, power, phase, amp, t_star, sigma2, user_idx):
        self.power = torch.as_tensor(power, dtype=torch.float32)
        self.phase = torch.as_tensor(phase, dtype=torch.float32)
        self.amp = torch.as_tensor(amp, dtype=torch.float32)
        self.t_star = torch.as_tensor(t_star, dtype=torch.float32)
        self.sigma2 = torch.as_tensor(sigma2, dtype=torch.float32)
        self.user_idx = torch.as_tensor(user_idx, dtype=torch.int64)

    def __len__(self):
        return self.power.shape[0]

    def __getitem__(self, idx):
        y = torch.stack([self.phase[idx], self.amp[idx]], dim=1)  # (K,2,M)
        return {
            "input_power": self.power[idx],
            "target_w_phase_amp": y,
            "target_t_star": self.t_star[idx],
            "sigma2": self.sigma2[idx],
            "user_idx": self.user_idx[idx],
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
    p.add_argument("--save_steps", type=str, default="1000,800,600,400,200,0")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out_dir", type=str, default=None)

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
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12], payload


def build_or_load_dataset(args):
    cache_root = Path(args.dataset_cache_root) if args.dataset_cache_root else (Path(args.output_folder) / "dataset_cache")
    key, _ = _dataset_cache_key(args)
    cache_pt = cache_root / f"{args.scenario}_{key}" / "dataset.pt"

    if args.enable_dataset_cache and cache_pt.exists():
        obj = torch.load(cache_pt, map_location="cpu", weights_only=False)
        log_info(f"[EVAL CACHE] loaded dataset from {cache_pt}")
        return CachedBeamformingDataset(obj["power_measurements"], obj["w_phase"], obj["w_amplitude"], obj["t_star"], obj["sigma2"], obj["user_idx"])

    log_info("[EVAL CACHE] miss -> build BeamformingDataset")
    ds = BeamformingDataset(scenario=args.scenario, args=args, global_rank=0)
    return CachedBeamformingDataset(ds.power_measurements, ds.w_phase, ds.w_amplitude, ds.t_star, ds.sigma2, ds.user_idx)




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
        "base_channels", "channel_mults", "time_dim", "context_dim", "n_prompt_tokens",
        "attn_depth", "heads", "dim_head", "dropout", "res_blocks_per_level", "attn_levels",
        "context_layernorm", "use_attn_in_up", "timesteps", "beta_start", "beta_end",
    ]

    for k in must_match:
        if getattr(cli_args, k, None) is None and k in train_args:
            setattr(args, k, train_args[k])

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


def phase_amp_to_w(phase_amp):
    # phase_amp: (K,2,M)
    phase = phase_amp[:, 0, :]
    amp = phase_amp[:, 1, :]
    w_dft = amp * np.exp(1j * phase)
    w = np.fft.ifft(w_dft, axis=-1)
    return w.astype(np.complex64)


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


def sample_with_trace(ddpm, rsrp_prompt, out_shape, num_inference_steps, save_steps, seed, device):
    device = torch.device(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    model_param = next(ddpm.eps_model.parameters())
    dtype = model_param.dtype

    rsrp_prompt = rsrp_prompt.to(device=device, dtype=dtype)
    x = torch.randn(out_shape, generator=generator, device=device, dtype=dtype)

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


def plot_timeline_for_sample(sample_name, pred_traces, gt_w, users_to_plot, cfg, save_dir, db_floor=-40):
    theta_deg = np.linspace(-90, 90, 361)
    theta_rad = np.deg2rad(theta_deg)
    d_lambda = float(getattr(cfg, "bs_antenna_spacing", 0.5))

    steps = sorted(pred_traces.keys(), reverse=True)
    cols = len(steps) + 1
    rows = len(users_to_plot)

    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), subplot_kw={"projection": "polar"})
    if rows == 1:
        axes = np.expand_dims(axes, 0)

    for r, u in enumerate(users_to_plot):
        for c, t in enumerate(steps):
            ax = axes[r, c]
            x_t = pred_traces[t][0]  # (2K,M)
            k = x_t.shape[0] // 2
            phase = x_t[:k, :]
            amp = np.maximum(x_t[k:, :], 0.0)
            w_t = phase_amp_to_w(np.stack([phase, amp], axis=1))
            _, bp_db = beam_pattern_db(w_t[u], d_lambda=d_lambda, theta_deg=theta_deg, db_floor=db_floor)
            ax.plot(theta_rad, bp_db, linewidth=1.8, color="tab:blue")
            ax.set_title(f"t={t}")
            ax.set_thetamin(-90); ax.set_thetamax(90)
            ax.set_theta_zero_location("N"); ax.set_theta_direction("anticlockwise")
            ax.set_rlim(db_floor, 0)
            ax.grid(True, alpha=0.5)

        ax = axes[r, cols - 1]
        _, bp_db_gt = beam_pattern_db(gt_w[u], d_lambda=d_lambda, theta_deg=theta_deg, db_floor=db_floor)
        ax.plot(theta_rad, bp_db_gt, linewidth=1.8, color="tab:red")
        ax.set_title("Optimal (GT)")
        ax.set_thetamin(-90); ax.set_thetamax(90)
        ax.set_theta_zero_location("N"); ax.set_theta_direction("anticlockwise")
        ax.set_rlim(db_floor, 0)
        ax.grid(True, alpha=0.5)
        axes[r, 0].set_ylabel(f"User {u}")

    fig.suptitle(sample_name)
    fig.tight_layout()
    out_path = os.path.join(save_dir, f"{sample_name}_timeline.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    cli_args = parse_args()
    args = merge_cfg(cli_args)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    args = apply_ckpt_train_args(args, cli_args, ckpt)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.out_dir is None:
        ckpt_name = Path(args.ckpt).stem
        args.out_dir = str(Path(args.output_folder) / "eval_outputs" / f"{ckpt_name}_{ts}")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    setup_logging(os.path.join(args.out_dir, "eval.log"))

    dataset = build_or_load_dataset(args)
    idx_map = split_indices(len(dataset), args.train_ratio, args.val_ratio, args.seed)
    split_idx = idx_map[args.split]

    if len(split_idx) == 0:
        raise ValueError(f"split={args.split} is empty (dataset size={len(dataset)}). Use --split train or increase dataset size/cache key match.")

    if args.sample_indices:
        local_ids = parse_int_list(args.sample_indices)
    else:
        local_ids = list(range(min(args.eval_num_groups, len(split_idx))))

    users_to_plot = parse_int_list(args.users_to_plot)
    save_steps = parse_int_list(args.save_steps)
    log_info(f"Eval split={args.split}, samples={local_ids}, users={users_to_plot}, save_steps={save_steps}")

    first = dataset[split_idx[local_ids[0]]]
    target = first["target_w_phase_amp"]
    in_power = first["input_power"]
    k, _, m = target.shape
    in_channels = 2 * k
    prompt_dim = int(in_power.shape[-1])
    if not users_to_plot:
        users_to_plot = list(range(min(k, 4)))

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
    for li in local_ids:
        ds_idx = split_idx[li]
        batch = dataset[ds_idx]
        prompt = batch["input_power"].unsqueeze(0).to(device)
        gt_phase_amp = batch["target_w_phase_amp"].cpu().numpy()
        gt_w = phase_amp_to_w(gt_phase_amp)

        traces, _ = sample_with_trace(
            ddpm=ddpm,
            rsrp_prompt=prompt,
            out_shape=(1, in_channels, m),
            num_inference_steps=args.num_inference_steps,
            save_steps=save_steps,
            seed=args.seed + int(li),
            device=str(device),
        )
        sample_name = f"split-{args.split}_local{li:03d}_ds{ds_idx:05d}"
        out_png = plot_timeline_for_sample(sample_name, traces, gt_w, users_to_plot, args, args.out_dir)
        saved.append({"sample": sample_name, "index": int(ds_idx), "image": out_png})

        bp_metrics = compare_bp_numeric(
            gt_w,
            users_to_plot=users_to_plot,
            d_lambda=float(getattr(args, "bs_antenna_spacing", 0.5)),
            theta_deg=np.linspace(-90, 90, 361),
            db_floor=-40,
        )
        numeric_checks.append({"sample": sample_name, "index": int(ds_idx), "metrics": bp_metrics})
        for m_item in bp_metrics:
            log_info("[BP-CHECK] sample=" + sample_name + " metrics=" + str(m_item))

        log_info(f"[Saved] {out_png}")

    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "ckpt": args.ckpt,
            "split": args.split,
            "sample_local_ids": local_ids,
            "save_steps": save_steps,
            "users_to_plot": users_to_plot,
            "saved": saved,
        }, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.out_dir, "compare_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"checks": numeric_checks}, f, ensure_ascii=False, indent=2)

    log_info(f"Done. outputs in {args.out_dir}")


if __name__ == "__main__":
    main()
