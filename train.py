import argparse
import json
import hashlib
import os
import random
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, random_split, Subset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary

from config.config import Config
from config.logging_config import setup_logging, log_info
from dataset.dataset import BeamformingDataset
from models.rsrp_cond_ddpm import RSRPConditionalUNet1D, RSRPConditionalDDPM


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

    p.add_argument("--base_channels", type=int, default=None)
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
        dist.init_process_group(backend="nccl", init_method="env://", rank=rank, world_size=world_size)
        dist.barrier()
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
        "base_channels": 64, "channel_mults": [1, 2, 4, 8], "time_dim": 256, "context_dim": 256,
        "n_prompt_tokens": 8, "attn_depth": 1, "heads": 8, "dim_head": 32, "dropout": 0.0,
        "res_blocks_per_level": 2, "attn_levels": "all", "context_layernorm": True, "use_attn_in_up": True,
        "timesteps": 1000, "beta_start": 1e-4, "beta_end": 2e-2,
        "epochs": 100, "lr": 1e-4, "weight_decay": 1e-4, "grad_clip": 1.0,
        "amp": True, "seed": 42, "save_every": 5, "dist_url": "env://",
        "enable_dataset_cache": True, "dataset_cache_root": None, "enable_output_keying": True,
    }
    for k, v in defaults.items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    if args.log_file_path is None:
        args.log_file_path = os.path.join(args.output_folder, "train.log")
    return args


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
        y = torch.stack([self.phase[idx], self.amp[idx]], dim=1)
        return {
            "input_power": self.power[idx],
            "target_w_phase_amp": y,
            "target_t_star": self.t_star[idx],
            "sigma2": self.sigma2[idx],
            "user_idx": self.user_idx[idx],
        }


def _dataset_cache_key(args):
    keys = [
        "scenario", "folder_name", "channel_threshold", "target_snr",
        "DFT_codebook_size", "DFT_select_codebook_size",
        "num_groups", "users_per_group", "seed", "bs_total_power",
        "bs_antenna_num", "bs_antenna_spacing", "ue_antenna_num", "ofdm_selected_subcarriers",
    ]
    payload = {k: getattr(args, k, None) for k in keys}
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12], payload


def build_or_load_dataset(args, rank):
    cache_root = Path(args.dataset_cache_root) if args.dataset_cache_root else (Path(args.output_folder) / "dataset_cache")
    key, payload = _dataset_cache_key(args)
    cache_pt = cache_root / f"{args.scenario}_{key}" / "dataset.pt"
    dist_on = dist.is_available() and dist.is_initialized()

    if dist_on:
        if rank == 0 and (not cache_pt.exists()):
            ds = BeamformingDataset(scenario=args.scenario, args=args, global_rank=rank)
            cache_pt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "meta": payload,
                "power_measurements": ds.power_measurements,
                "w_phase": ds.w_phase,
                "w_amplitude": ds.w_amplitude,
                "t_star": ds.t_star,
                "sigma2": ds.sigma2,
                "user_idx": ds.user_idx,
            }, cache_pt)
            with open(cache_pt.parent / "meta.json", "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            log_info(f"[CACHE] saved dataset to {cache_pt}")
        dist.barrier()
        obj = torch.load(cache_pt, map_location="cpu", weights_only=False)
        return CachedBeamformingDataset(obj["power_measurements"], obj["w_phase"], obj["w_amplitude"], obj["t_star"], obj["sigma2"], obj["user_idx"])

    if args.enable_dataset_cache and cache_pt.exists():
        obj = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if rank == 0:
            log_info(f"[CACHE] loaded dataset from {cache_pt}")
        return CachedBeamformingDataset(obj["power_measurements"], obj["w_phase"], obj["w_amplitude"], obj["t_star"], obj["sigma2"], obj["user_idx"])

    ds = BeamformingDataset(scenario=args.scenario, args=args, global_rank=rank)
    if args.enable_dataset_cache and rank == 0:
        cache_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "meta": payload,
            "power_measurements": ds.power_measurements,
            "w_phase": ds.w_phase,
            "w_amplitude": ds.w_amplitude,
            "t_star": ds.t_star,
            "sigma2": ds.sigma2,
            "user_idx": ds.user_idx,
        }, cache_pt)
        with open(cache_pt.parent / "meta.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        log_info(f"[CACHE] saved dataset to {cache_pt}")
    return CachedBeamformingDataset(ds.power_measurements, ds.w_phase, ds.w_amplitude, ds.t_star, ds.sigma2, ds.user_idx)


def _output_run_key(args):
    keys = [
        "scenario", "target_snr", "channel_threshold",
        "DFT_codebook_size", "DFT_select_codebook_size",
        "num_groups", "users_per_group", "bs_total_power",
        "bs_antenna_num", "bs_antenna_spacing", "ue_antenna_num", "ofdm_selected_subcarriers",
        "base_channels", "channel_mults", "time_dim", "context_dim", "n_prompt_tokens",
        "attn_depth", "heads", "dim_head", "dropout", "res_blocks_per_level", "attn_levels",
        "context_layernorm", "use_attn_in_up",
        "timesteps", "beta_start", "beta_end",
        "lr", "weight_decay", "batch_size", "seed",
    ]
    payload = {k: getattr(args, k, None) for k in keys}
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12], payload


def make_loader(dataset, batch_size, num_workers, pin_memory, distributed, rank, shuffle):
    sampler = DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=rank, shuffle=shuffle, drop_last=shuffle) if distributed else None
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=(sampler is None and shuffle), sampler=sampler, num_workers=num_workers, pin_memory=pin_memory, drop_last=shuffle, persistent_workers=(num_workers > 0))
    return loader, sampler


def batch_to_model_tensors(batch, device):
    prompt = batch["input_power"].to(device=device)
    y = batch["target_w_phase_amp"].to(device=device)
    b, k, two, m = y.shape
    if two != 2:
        raise ValueError(f"target_w_phase_amp third dim must be 2, got {two}")
    x0 = y.permute(0, 2, 1, 3).reshape(b, 2 * k, m)
    return x0, prompt


def save_ckpt(path, ddpm, optimizer, scaler, scheduler, epoch, args):
    torch.save({
        "model": ddpm.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "args": vars(args),
        "saved_at": datetime.now().isoformat(),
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

    writer = None
    if is_main(rank):
        writer = SummaryWriter(log_dir=os.path.join(args.output_folder, "tensorboard"))

    if is_main(rank):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_info("\n" + "=" * 80)
        log_info(f"RUN START AT {now}")
        log_info("=" * 80)
        log_info(json.dumps(vars(args), indent=2, ensure_ascii=False))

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
        if rank == 0:
            perm = torch.randperm(n, generator=torch.Generator(device=device).manual_seed(args.seed), device=device)
        else:
            perm = torch.empty(n, dtype=torch.long, device=device)
        dist.broadcast(perm, src=0)
        perm = perm.cpu().tolist()
    else:
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed)).tolist()

    train_ds = Subset(dataset, perm[:n_train])
    val_ds = Subset(dataset, perm[n_train:n_train + n_val])
    test_ds = Subset(dataset, perm[n_train + n_val:])

    train_loader, train_sampler = make_loader(train_ds, args.batch_size, args.num_workers, args.pin_memory, distributed, rank, True)
    val_loader, val_sampler = make_loader(val_ds, args.batch_size, args.num_workers, args.pin_memory, distributed, rank, False)

    if is_main(rank):
        log_info(f"Dataset sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    sample = train_ds[0]
    in_power = sample["input_power"]
    target = sample["target_w_phase_amp"]
    if is_main(rank):
        log_info(f"Sample shapes: input_power={tuple(in_power.shape)}, target_w_phase_amp={tuple(target.shape)}")
    k, _, m = target.shape
    in_channels = 2 * k
    prompt_dim = int(in_power.shape[-1])

    net = RSRPConditionalUNet1D(in_channels=in_channels, prompt_dim=prompt_dim, base_channels=args.base_channels,
                                channel_mults=tuple(args.channel_mults), time_dim=args.time_dim, context_dim=args.context_dim,
                                n_prompt_tokens=args.n_prompt_tokens, attn_depth=args.attn_depth, heads=args.heads,
                                dim_head=args.dim_head, dropout=args.dropout, res_blocks_per_level=args.res_blocks_per_level,
                                attn_levels=parse_attn_levels(args.attn_levels), context_layernorm=args.context_layernorm,
                                use_attn_in_up=args.use_attn_in_up)
    if is_main(rank):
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

    for epoch in range(start_epoch, args.epochs):
        if distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        ddpm.train()
        running, count = 0.0, 0
        for batch_idx, batch in enumerate(train_loader):
            x0, prompt = batch_to_model_tensors(batch, device)
            if batch_idx == 0:
                assert prompt.ndim == 3 and prompt.shape[-1] == prompt_dim, f"prompt shape mismatch: {tuple(prompt.shape)} vs (*,U,{prompt_dim})"
                assert x0.shape[1] == in_channels and x0.shape[2] == m

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(args.amp and device.type == "cuda")):
                loss = ddpm.module.training_loss(x0, prompt) if isinstance(ddpm, DDP) else ddpm.training_loss(x0, prompt)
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
            for batch in val_loader:
                x0, prompt = batch_to_model_tensors(batch, device)
                vloss = ddpm.module.training_loss(x0, prompt) if isinstance(ddpm, DDP) else ddpm.training_loss(x0, prompt)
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
            save_ckpt(os.path.join(args.output_folder, "checkpoint-last.pth"), ddpm.module if isinstance(ddpm, DDP) else ddpm, optimizer, scaler, scheduler, epoch, args)
            if (epoch + 1) % args.save_every == 0:
                save_ckpt(os.path.join(args.output_folder, f"checkpoint-ep{epoch+1:03d}.pth"), ddpm.module if isinstance(ddpm, DDP) else ddpm, optimizer, scaler, scheduler, epoch, args)

    if is_main(rank) and writer is not None:
        writer.close()
    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
