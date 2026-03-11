import argparse
import json
import hashlib
import os
import random
import time
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, random_split, Subset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary
from tqdm.auto import tqdm

from config.config import Config
from config.logging_config import setup_logging, log_info
from dataset.dataset import BeamformingDataset, run_debug_analyses, log_dataset_sinr_summary
from models.rsrp_cond_ddpm import RSRPConditionalUNet1D, RSRPConditionalDDPM
from models.rsrp_cond_dit import RSRPConditionalDiT1D


def parse_args():
    p = argparse.ArgumentParser("Train RSRP Conditional DDPM (Distributed)")
    p.add_argument("--scenario", type=str, default=None)
    p.add_argument("--folder_name", type=str, default=None)
    p.add_argument("--output_folder", type=str, default=None)
    p.add_argument("--log_file_path", type=str, default=None)
    p.add_argument("--channel_threshold", type=float, default=None)
    p.add_argument("--target_snr", type=float, default=None)
    p.add_argument("--DFT_codebook_size", type=int, default=None)
    p.add_argument("--DFT_select_codebook_size", type=int, default=None)
    p.add_argument("--num_groups", type=int, default=None)
    p.add_argument("--users_per_group", type=int, default=None)
    p.add_argument("--bs_total_power", type=float, default=None)

    p.add_argument("--train_ratio", type=float, default=None)
    p.add_argument("--val_ratio", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=None)

    p.add_argument("--model_name", type=str, default=None, choices=["unet", "dit"])
    p.add_argument("--base_channels", type=int, default=None)
    p.add_argument("--dit_hidden_size", type=int, default=None)
    p.add_argument("--dit_depth", type=int, default=None)
    p.add_argument("--dit_heads", type=int, default=None)
    p.add_argument("--dit_dim_head", type=int, default=None)
    p.add_argument("--dit_mlp_ratio", type=float, default=None)
    p.add_argument("--dit_dropout", type=float, default=None)
    p.add_argument("--dit_max_seq_len", type=int, default=None)
    p.add_argument("--dit_use_conv_stem", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--dit_prompt_attn_depth", type=int, default=None)
    p.add_argument("--channel_mults", type=int, nargs="+", default=None)
    p.add_argument("--time_dim", type=int, default=None)
    p.add_argument("--context_dim", type=int, default=None)
    p.add_argument("--n_prompt_tokens", type=int, default=None)
    p.add_argument("--attn_depth", type=int, default=None)
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--dim_head", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--res_blocks_per_level", type=int, default=None)
    p.add_argument("--attn_levels", type=str, default=None)
    p.add_argument("--context_layernorm", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--use_attn_in_up", action=argparse.BooleanOptionalAction, default=None)

    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--beta_start", type=float, default=None)
    p.add_argument("--beta_end", type=float, default=None)

    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--grad_clip", type=float, default=None)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--save_every", type=int, default=None)

    p.add_argument("--dist_url", type=str, default=None)
    p.add_argument("--enable_dataset_cache", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--dataset_cache_root", type=str, default=None)
    p.add_argument("--enable_output_keying", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--print_model_summary", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--show_tqdm", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--sinr_loss_weight", type=float, default=None)
    p.add_argument("--sinr_objective", type=str, default=None, choices=["min_sinr", "sum_rate"])
    p.add_argument("--sinr_softmin_tau", type=float, default=None)
    return p.parse_args()


def parse_attn_levels(s):
    s = (s or "all").strip().lower()
    if s in ("all", "none"):
        return s
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def init_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and "LOCAL_RANK" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(hours=4),
        )
        dist.barrier(device_ids=[local_rank])
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def cleanup_distributed(enabled):
    if enabled and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def is_main(rank):
    return rank == 0


def merge_cfg(args):
    cfg = Config()
    for k, v in vars(cfg).items():
        if (not hasattr(args, k)) or (getattr(args, k) is None):
            setattr(args, k, v)
    defaults = {
        "train_ratio": 0.8, "val_ratio": 0.1, "batch_size": 8, "num_workers": 4, "pin_memory": True,
        "model_name": "unet",
        "base_channels": 64, "channel_mults": [1, 2, 4, 8], "time_dim": 256, "context_dim": 256,
        "dit_hidden_size": 256, "dit_depth": 8, "dit_heads": 8, "dit_dim_head": 32,
        "dit_mlp_ratio": 4.0, "dit_dropout": 0.0, "dit_max_seq_len": 256,
        "dit_use_conv_stem": True, "dit_prompt_attn_depth": 2,
        "n_prompt_tokens": 8, "attn_depth": 1, "heads": 8, "dim_head": 32, "dropout": 0.0,
        "res_blocks_per_level": 2, "attn_levels": "all", "context_layernorm": True, "use_attn_in_up": True,
        "timesteps": 1000, "beta_start": 1e-4, "beta_end": 2e-2,
        "epochs": 100, "lr": 1e-4, "weight_decay": 1e-4, "grad_clip": 1.0,
        "amp": True, "seed": 42, "save_every": 50, "dist_url": "env://",
        "enable_dataset_cache": True, "dataset_cache_root": None, "enable_output_keying": True,
        "print_model_summary": True, "show_tqdm": True,
        "sinr_loss_weight": 0.0, "sinr_objective": "sum_rate", "sinr_softmin_tau": 0.2,
    }
    for k, v in defaults.items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    if args.log_file_path is None:
        args.log_file_path = os.path.join(args.output_folder, "train.log")
    return args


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
        y = torch.stack([self.fft_real[idx], self.fft_imag[idx]], dim=1)
        return {
            "input_power": self.power[idx],
            "target_w_fft_ri": y,
            "target_t_star": self.t_star[idx],
            "sigma2": self.sigma2[idx],
            "user_idx": self.user_idx[idx],
            "H_group": (self.H_group[idx] if self.H_group is not None else None),
        }


def _dataset_cache_key(args):
    keys = [
        "scenario", "folder_name", "channel_threshold", "target_snr",
        "DFT_codebook_size", "DFT_select_codebook_size",
        "num_groups", "users_per_group", "seed", "bs_total_power",
        "bs_antenna_num", "bs_antenna_spacing", "ue_antenna_num", "ofdm_selected_subcarriers",
    ]
    payload = {k: getattr(args, k, None) for k in keys}
    payload["target_repr"] = "fft_ri_v1"
    payload["soc_sigma2_mode"] = "interference_only"
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12], payload


def build_or_load_dataset(args, rank):
    cache_root = Path(args.dataset_cache_root) if args.dataset_cache_root else (Path(args.output_folder) / "dataset_cache")
    key, payload = _dataset_cache_key(args)
    cache_pt = cache_root / f"{args.scenario}_{key}" / "dataset.pt"
    dist_on = dist.is_available() and dist.is_initialized()

    if rank == 0:
        log_info(f"[CACHE] dataset_key={key}")
        log_info(f"[CACHE] dataset_cache_root={cache_root}")
        log_info(f"[CACHE] dataset_cache_path={cache_pt}")
        log_info(f"[CACHE] dataset_cache_exists={cache_pt.exists()}")

    if dist_on:
        if rank == 0 and (not cache_pt.exists()):
            ds = BeamformingDataset(scenario=args.scenario, args=args, global_rank=rank)
            cache_pt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "meta": payload,
                "power_measurements": ds.power_measurements,
                "w_fft_real": ds.w_fft_real,
                "w_fft_imag": ds.w_fft_imag,
                "t_star": ds.t_star,
                "sigma2": ds.sigma2,
                "user_idx": ds.user_idx,
                "H_group": ds.H_group,
                "W_group": ds.W_group,
            }, cache_pt)
            with open(cache_pt.parent / "meta.json", "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            log_info(f"[CACHE] saved dataset to {cache_pt}")

        if rank != 0 and (not cache_pt.exists()):
            t0 = time.time()
            log_info(f"[CACHE] rank{rank} waiting for rank0 to build cache: {cache_pt}")
            while (not cache_pt.exists()) and (time.time() - t0 < 4 * 3600):
                time.sleep(5)
            if not cache_pt.exists():
                raise RuntimeError(f"[CACHE] timeout waiting for cache file: {cache_pt}")

        dist.barrier()
        obj = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if ("H_group" in obj) and ("W_group" in obj):
            log_dataset_sinr_summary(obj["H_group"], obj["W_group"], obj["sigma2"], args.bs_total_power, global_rank=rank, prefix="[CACHE SINR]")
            run_debug_analyses(obj["H_group"], obj["W_group"], obj["sigma2"], args, global_rank=rank)
        elif getattr(args, "debug", False) and (rank == 0):
            log_info("[CACHE DEBUG] cache missing H_group/W_group, skip debug analyses.")
        return CachedBeamformingDataset(obj["power_measurements"], obj["w_fft_real"], obj["w_fft_imag"], obj["t_star"], obj["sigma2"], obj["user_idx"], H_group=obj.get("H_group", None))

    if args.enable_dataset_cache and cache_pt.exists():
        obj = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if rank == 0:
            log_info(f"[CACHE] loaded dataset from {cache_pt}")
        if ("H_group" in obj) and ("W_group" in obj):
            log_dataset_sinr_summary(obj["H_group"], obj["W_group"], obj["sigma2"], args.bs_total_power, global_rank=rank, prefix="[CACHE SINR]")
            run_debug_analyses(obj["H_group"], obj["W_group"], obj["sigma2"], args, global_rank=rank)
        elif getattr(args, "debug", False) and (rank == 0):
            log_info("[CACHE DEBUG] cache missing H_group/W_group, skip debug analyses.")
        return CachedBeamformingDataset(obj["power_measurements"], obj["w_fft_real"], obj["w_fft_imag"], obj["t_star"], obj["sigma2"], obj["user_idx"], H_group=obj.get("H_group", None))

    ds = BeamformingDataset(scenario=args.scenario, args=args, global_rank=rank)
    log_dataset_sinr_summary(ds.H_group, ds.W_group, ds.sigma2, args.bs_total_power, global_rank=rank, prefix="[BUILD SINR]")
    if args.enable_dataset_cache and rank == 0:
        cache_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "meta": payload,
            "power_measurements": ds.power_measurements,
            "w_fft_real": ds.w_fft_real,
            "w_fft_imag": ds.w_fft_imag,
            "t_star": ds.t_star,
            "sigma2": ds.sigma2,
            "user_idx": ds.user_idx,
            "H_group": ds.H_group,
            "W_group": ds.W_group,
        }, cache_pt)
        with open(cache_pt.parent / "meta.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        log_info(f"[CACHE] saved dataset to {cache_pt}")
    return CachedBeamformingDataset(ds.power_measurements, ds.w_fft_real, ds.w_fft_imag, ds.t_star, ds.sigma2, ds.user_idx, H_group=ds.H_group)


def _output_run_key(args):
    keys = [
        "scenario", "target_snr", "channel_threshold",
        "DFT_codebook_size", "DFT_select_codebook_size",
        "num_groups", "users_per_group", "bs_total_power",
        "bs_antenna_num", "bs_antenna_spacing", "ue_antenna_num", "ofdm_selected_subcarriers",
        "model_name",
        "base_channels", "channel_mults", "time_dim", "context_dim", "n_prompt_tokens",
        "attn_depth", "heads", "dim_head", "dropout", "res_blocks_per_level", "attn_levels",
        "context_layernorm", "use_attn_in_up",
        "dit_hidden_size", "dit_depth", "dit_heads", "dit_dim_head", "dit_mlp_ratio",
        "dit_dropout", "dit_max_seq_len", "dit_use_conv_stem", "dit_prompt_attn_depth",
        "timesteps", "beta_start", "beta_end",
        "lr", "weight_decay", "batch_size", "seed",
        "sinr_loss_weight", "sinr_objective", "sinr_softmin_tau",
    ]
    payload = {k: getattr(args, k, None) for k in keys}
    payload["target_repr"] = "fft_ri_v1"
    payload["soc_sigma2_mode"] = "interference_only"
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12], payload


def make_loader(dataset, batch_size, num_workers, pin_memory, distributed, rank, shuffle):
    drop_last = bool(shuffle and (len(dataset) >= batch_size))
    sampler = DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=rank, shuffle=shuffle, drop_last=drop_last) if distributed else None
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=(sampler is None and shuffle), sampler=sampler, num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last, persistent_workers=(num_workers > 0))
    return loader, sampler


def batch_to_model_tensors(batch, device):
    prompt = batch["input_power"].to(device=device)
    y = batch["target_w_fft_ri"].to(device=device)
    b, k, two, m = y.shape
    if two != 2:
        raise ValueError(f"target_w_fft_ri third dim must be 2, got {two}")
    x0 = y.permute(0, 2, 1, 3).reshape(b, 2 * k, m)
    return x0, prompt


def _x0_to_w_complex(x0: torch.Tensor, total_power: float) -> torch.Tensor:
    b, c, m = x0.shape
    k = c // 2
    wr = x0[:, :k, :].to(torch.float32)
    wi = x0[:, k:, :].to(torch.float32)
    w_dft = torch.complex(wr, wi)
    w = torch.fft.ifft(w_dft, dim=-1)
    p = torch.sum(torch.abs(w) ** 2, dim=(1, 2), keepdim=True)
    scale = torch.sqrt(torch.clamp(torch.as_tensor(total_power, device=x0.device, dtype=p.dtype), min=1e-12) / torch.clamp(p, min=1e-12))
    return w * scale


def _sinr_from_hw(H: torch.Tensor, W: torch.Tensor, sigma2: torch.Tensor) -> torch.Tensor:
    # H, W: (B,K,M) complex; return SINR per user: (B,K)
    if H.dtype not in (torch.complex64, torch.complex128):
        H = H.to(torch.complex64)
    G = torch.einsum('bkm,bjm->bkj', torch.conj(H), W)  # user k vs beam j
    P = torch.abs(G) ** 2
    sig = torch.diagonal(P, dim1=1, dim2=2)
    interf = torch.sum(P, dim=2) - sig
    if sigma2.ndim == 1:
        sigma2 = sigma2[:, None]
    return sig / torch.clamp(interf + sigma2, min=1e-12)


def _sinr_aux_loss(x_t: torch.Tensor, t: torch.Tensor, eps_pred: torch.Tensor, H_group: torch.Tensor, sigma2: torch.Tensor, ddpm_model, args) -> torch.Tensor:
    alpha_bar_t = ddpm_model.alpha_bar[t].to(device=x_t.device, dtype=x_t.dtype)[:, None, None]
    x0_pred = (x_t - torch.sqrt(torch.clamp(1 - alpha_bar_t, min=1e-12)) * eps_pred) / torch.sqrt(torch.clamp(alpha_bar_t, min=1e-12))
    w_pred = _x0_to_w_complex(x0_pred, total_power=float(args.bs_total_power))
    sinr = _sinr_from_hw(H_group.to(x_t.device), w_pred, sigma2.to(x_t.device))
    if args.sinr_objective == 'min_sinr':
        tau = float(args.sinr_softmin_tau)
        util = torch.log1p(torch.clamp(sinr, min=0.0))
        soft_min = -tau * torch.logsumexp(-util / max(tau, 1e-6), dim=1)
        return -soft_min.mean()
    # default sum-rate
    sum_rate = torch.sum(torch.log2(1.0 + torch.clamp(sinr, min=0.0)), dim=1)
    return -sum_rate.mean()


def save_ckpt(path, ddpm, optimizer, scaler, scheduler, epoch, args, best_val_loss=None, best_epoch=None):
    torch.save({
        "model": ddpm.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "args": vars(args),
        "saved_at": datetime.now().isoformat(),
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
    }, path)


def main():
    args = merge_cfg(parse_args())
    distributed, rank, world_size, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if args.enable_output_keying:
        run_key, _ = _output_run_key(args)
        args.run_key = run_key
        args.output_folder = str(Path(args.output_folder) / f"run_{run_key}")
        args.log_file_path = os.path.join(args.output_folder, "train.log")

    Path(args.output_folder).mkdir(parents=True, exist_ok=True)
    setup_logging(args.log_file_path)

    best_ckpt_path = os.path.join(args.output_folder, "checkpoint-best.pth")
    last_ckpt_path = os.path.join(args.output_folder, "checkpoint-last.pth")

    writer = None
    if is_main(rank):
        writer = SummaryWriter(log_dir=os.path.join(args.output_folder, "tensorboard"))

    if is_main(rank):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_info("\n" + "=" * 80)
        log_info(f"RUN START AT {now}")
        log_info("=" * 80)
        log_info(json.dumps(vars(args), indent=2, ensure_ascii=False))
        log_info(f"[RUN] run_key={getattr(args, 'run_key', 'disabled')}")
        log_info(f"[RUN] output_dir={args.output_folder}")
        log_info(f"[RUN] train_log={args.log_file_path}")
        log_info(f"[RUN] best_ckpt={best_ckpt_path}")
        log_info(f"[RUN] last_ckpt={last_ckpt_path}")
        log_info(f"[LOSS CFG] sinr_loss_weight={args.sinr_loss_weight}, sinr_objective={args.sinr_objective}, sinr_softmin_tau={args.sinr_softmin_tau}")

    seed = args.seed + rank
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dataset = build_or_load_dataset(args, rank)

    # rank0 split indices -> broadcast
    n = len(dataset)
    n_train = int(round(n * args.train_ratio))
    n_val = int(round(n * args.val_ratio))
    n_test = n - n_train - n_val
    if distributed:
        # Use object broadcast to avoid NCCL CPU-tensor broadcast error.
        if rank == 0:
            perm_obj = [torch.randperm(n, generator=torch.Generator().manual_seed(args.seed), dtype=torch.long).tolist()]
        else:
            perm_obj = [None]
        dist.broadcast_object_list(perm_obj, src=0)
        perm = perm_obj[0]
    else:
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed)).tolist()

    train_indices = perm[:n_train]
    val_indices = perm[n_train:n_train + n_val]
    test_indices = perm[n_train + n_val:]

    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_indices)
    test_ds = Subset(dataset, test_indices)

    if is_main(rank):
        split_obj = {
            "n": int(n),
            "seed": int(args.seed),
            "train_ratio": float(args.train_ratio),
            "val_ratio": float(args.val_ratio),
            "train_indices": [int(i) for i in train_indices],
            "val_indices": [int(i) for i in val_indices],
            "test_indices": [int(i) for i in test_indices],
        }
        with open(os.path.join(args.output_folder, "split_indices.json"), "w", encoding="utf-8") as f:
            json.dump(split_obj, f, ensure_ascii=False, indent=2)

    train_loader, train_sampler = make_loader(train_ds, args.batch_size, args.num_workers, args.pin_memory, distributed, rank, True)
    val_loader, val_sampler = make_loader(val_ds, args.batch_size, args.num_workers, args.pin_memory, distributed, rank, False)

    if is_main(rank):
        log_info(f"Dataset sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    sample = train_ds[0]
    in_power = sample["input_power"]
    target = sample["target_w_fft_ri"]
    if is_main(rank):
        log_info(f"Sample shapes: input_power={tuple(in_power.shape)}, target_w_fft_ri={tuple(target.shape)}")
    k, _, m = target.shape
    in_channels = 2 * k
    prompt_dim = int(in_power.shape[-1])

    if args.model_name == "dit":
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
        net = RSRPConditionalUNet1D(in_channels=in_channels, prompt_dim=prompt_dim, base_channels=args.base_channels,
                                    channel_mults=tuple(args.channel_mults), time_dim=args.time_dim, context_dim=args.context_dim,
                                    n_prompt_tokens=args.n_prompt_tokens, attn_depth=args.attn_depth, heads=args.heads,
                                    dim_head=args.dim_head, dropout=args.dropout, res_blocks_per_level=args.res_blocks_per_level,
                                    attn_levels=parse_attn_levels(args.attn_levels), context_layernorm=args.context_layernorm,
                                    use_attn_in_up=args.use_attn_in_up)
    if is_main(rank) and getattr(args, "print_model_summary", False):
        model_stats = summary(
            net,
            input_size=[
                (args.batch_size, in_channels, m),
                (args.batch_size,),
                (args.batch_size, *tuple(in_power.shape)),
            ],
            col_names=["input_size", "output_size", "num_params", "trainable"],
            depth=4,
            device=device,
            verbose=0,
        )
        log_info(str(model_stats))

    ddpm = RSRPConditionalDDPM(net, timesteps=args.timesteps, beta_start=args.beta_start, beta_end=args.beta_end).to(device)

    if distributed:
        ddpm = DDP(ddpm, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    optimizer = torch.optim.AdamW(ddpm.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))

    start_epoch = 0
    best_val_loss = float("inf")
    best_epoch = -1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        target_model = ddpm.module if isinstance(ddpm, DDP) else ddpm
        target_model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        if ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", best_val_loss))
        best_epoch = int(ckpt.get("best_epoch", best_epoch))

    for epoch in range(start_epoch, args.epochs):
        if distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        ddpm.train()
        running, count = 0.0, 0
        train_iter = train_loader
        if is_main(rank) and getattr(args, "show_tqdm", True):
            train_iter = tqdm(train_loader, desc=f"Epoch {epoch:03d} [train]", leave=False)
        for batch_idx, batch in enumerate(train_iter):
            x0, prompt = batch_to_model_tensors(batch, device)
            if batch_idx == 0:
                assert prompt.ndim == 3 and prompt.shape[-1] == prompt_dim, f"prompt shape mismatch: {tuple(prompt.shape)} vs (*,U,{prompt_dim})"
                assert x0.shape[1] == in_channels and x0.shape[2] == m

            optimizer.zero_grad(set_to_none=True)
            model_ref = ddpm.module if isinstance(ddpm, DDP) else ddpm
            with torch.amp.autocast("cuda", enabled=(args.amp and device.type == "cuda")):
                bsz = x0.shape[0]
                t = torch.randint(0, model_ref.timesteps, (bsz,), device=device)
                eps = torch.randn_like(x0)
                x_t = model_ref.q_sample(x0, t, eps)
                eps_pred = model_ref.eps_model(x_t, t, prompt)
                loss_eps = torch.nn.functional.mse_loss(eps_pred, eps)
                loss_sinr = torch.zeros((), device=device, dtype=loss_eps.dtype)
                if float(args.sinr_loss_weight) > 0.0:
                    if batch.get("H_group", None) is None:
                        raise RuntimeError("sinr_loss_weight>0 requires H_group in dataset/cache. Rebuild cache with H_group.")
                    loss_sinr = _sinr_aux_loss(x_t, t, eps_pred, batch["H_group"], batch["sigma2"], model_ref, args)
                loss = loss_eps + float(args.sinr_loss_weight) * loss_sinr
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(ddpm.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            running += float(loss.item())
            count += 1

        scheduler.step()

        ddpm.eval()
        torch.manual_seed(args.seed + epoch)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + epoch)
        v_running, v_count = 0.0, 0
        with torch.no_grad():
            val_iter = val_loader
            if is_main(rank) and getattr(args, "show_tqdm", True):
                val_iter = tqdm(val_loader, desc=f"Epoch {epoch:03d} [val]", leave=False)
            for batch in val_iter:
                x0, prompt = batch_to_model_tensors(batch, device)
                model_ref = ddpm.module if isinstance(ddpm, DDP) else ddpm
                bsz = x0.shape[0]
                t = torch.randint(0, model_ref.timesteps, (bsz,), device=device)
                eps = torch.randn_like(x0)
                x_t = model_ref.q_sample(x0, t, eps)
                eps_pred = model_ref.eps_model(x_t, t, prompt)
                loss_eps = torch.nn.functional.mse_loss(eps_pred, eps)
                loss_sinr = torch.zeros((), device=device, dtype=loss_eps.dtype)
                if float(args.sinr_loss_weight) > 0.0:
                    if batch.get("H_group", None) is None:
                        raise RuntimeError("sinr_loss_weight>0 requires H_group in dataset/cache. Rebuild cache with H_group.")
                    loss_sinr = _sinr_aux_loss(x_t, t, eps_pred, batch["H_group"], batch["sigma2"], model_ref, args)
                vloss = loss_eps + float(args.sinr_loss_weight) * loss_sinr
                v_running += float(vloss.item())
                v_count += 1

        train_loss = running / max(count, 1)
        val_loss = v_running / max(v_count, 1)
        if distributed:
            stats = torch.tensor([running, count, v_running, v_count], device=device, dtype=torch.float64)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            g_running, g_count, g_v_running, g_v_count = stats.tolist()
            train_loss = g_running / max(g_count, 1.0)
            val_loss = g_v_running / max(g_v_count, 1.0)

        if is_main(rank):
            lr_now = optimizer.param_groups[0]["lr"]
            log_info(f"epoch {epoch:03d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | lr={lr_now:.3e}")
            if writer is not None:
                writer.add_scalar("loss/train", train_loss, epoch)
                writer.add_scalar("loss/val", val_loss, epoch)
                writer.add_scalar("lr", lr_now, epoch)

            if val_loss < best_val_loss:
                best_val_loss = float(val_loss)
                best_epoch = int(epoch)
                save_ckpt(best_ckpt_path, ddpm.module if isinstance(ddpm, DDP) else ddpm, optimizer, scaler, scheduler, epoch, args, best_val_loss=best_val_loss, best_epoch=best_epoch)
                log_info(f"[BEST] epoch {epoch:03d} | val_loss={best_val_loss:.6f} -> {best_ckpt_path}")

            save_ckpt(last_ckpt_path, ddpm.module if isinstance(ddpm, DDP) else ddpm, optimizer, scaler, scheduler, epoch, args, best_val_loss=best_val_loss, best_epoch=best_epoch)
            log_info(f"[CKPT] epoch {epoch:03d} | saved last -> {last_ckpt_path}")
            if (epoch + 1) % args.save_every == 0:
                periodic_ckpt_path = os.path.join(args.output_folder, f"checkpoint-ep{epoch+1:03d}.pth")
                save_ckpt(periodic_ckpt_path, ddpm.module if isinstance(ddpm, DDP) else ddpm, optimizer, scaler, scheduler, epoch, args, best_val_loss=best_val_loss, best_epoch=best_epoch)
                log_info(f"[CKPT] epoch {epoch:03d} | saved periodic -> {periodic_ckpt_path}")

    if is_main(rank) and writer is not None:
        writer.close()
    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
