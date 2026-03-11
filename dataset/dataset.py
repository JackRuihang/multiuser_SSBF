import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.utils.data import Dataset

from config.config import Config
from config.logging_config import setup_logging, log_info
from dataset.util import dft_codebook_generation, generate_probing_matrix, compute_power_measurement
from dataset.nonconvex_solver import (
    MaxMinSINRSOCP_DPP_A,
    snrdb_to_sigma2_from_channel,
    solve_and_validate_one_group,
    debug_mu_metrics,
    plot_beam_pattern_polar_compare,
    channel_coupling_analysis,
    plot_beam_pattern_super_figure,
)

def select_active_users(channels, filter_zero, filter_around_median, args, global_rank=0):
    channels_reshape = np.squeeze(channels)
    channels_filter = channels_reshape

    if filter_zero:
        non_zero = ~np.all(np.abs(channels_reshape) <= args.channel_threshold, axis=1)
        channels_filter = channels_filter[non_zero]

    if filter_around_median:
        hk2 = np.sum(np.abs(channels_filter) ** 2, axis=1)
        hk2 = np.maximum(hk2, 1e-30)
        med = np.median(hk2)
        rel_db = 10 * np.log10(hk2 / med)
        mask = (rel_db >= -10) & (rel_db <= 10)
        channels_filter = channels_filter[mask]

    log_info(f"Number of active UEs: {channels_filter.shape[0]} out of {channels_reshape.shape[0]} total UEs.", global_rank=global_rank)
    return channels_filter

def groups_iid_sample(total_user_num, groups_num, K=8, seed=42, replace=False):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.choice(total_user_num, size=K, replace=replace) for _ in range(groups_num)])

def summarize_records(records, global_rank=0, prefix="[DATASET]"):
    if len(records) == 0:
        log_info(f"{prefix} empty records.", global_rank=global_rank)
        return {}

    def arr(key): return np.array([r[key] for r in records], dtype=np.float64)
    def arr_stat(k): return np.array([r["stats"][k] for r in records], dtype=np.float64)
    def summ(x):
        x = np.asarray(x, dtype=np.float64)
        return dict(min=float(np.min(x)), max=float(np.max(x)), mean=float(np.mean(x)), median=float(np.median(x)), p90=float(np.quantile(x, 0.9)), p99=float(np.quantile(x, 0.99)))

    summary = {
        "N": len(records),
        "rho_max": summ(arr_stat("rho_max")),
        "rho_mean": summ(arr_stat("rho_mean")),
        "kappa": summ(arr_stat("kappa")),
        "r_eff": summ(arr_stat("r_eff")),
        "nonorth": summ(arr_stat("nonorth")),
    }
    for k in ["t_star", "sigma2", "sinr_min"]:
        if k in records[0]:
            summary[k] = summ(arr(k))

    log_info(f"{prefix} N={summary['N']}", global_rank=global_rank)
    for k in ["rho_max", "rho_mean", "kappa", "r_eff", "nonorth"]:
        s = summary[k]
        log_info(f"{prefix} {k}: min={s['min']:.4g}, med={s['median']:.4g}, p90={s['p90']:.4g}, max={s['max']:.4g}", global_rank=global_rank)
    for k in ["t_star", "sinr_min"]:
        if k in summary:
            s = summary[k]
            log_info(f"{prefix} {k}: min={s['min']:.4g}({10*np.log10(s['min']+1e-30):.4g}dB), med={s['median']:.4g}({10*np.log10(s['median']+1e-30):.4g}dB), p90={s['p90']:.4g}({10*np.log10(s['p90']+1e-30):.4g}dB), max={s['max']:.4g}({10*np.log10(s['max']+1e-30):.4g}dB)", global_rank=global_rank)
    return summary

def resolve_channel_file(folder_name, scenario, args):
    base = Path(folder_name) / scenario
    exact = base / f"{scenario}_channels.npy"
    if exact.exists():
        return str(exact)

    suffix_map = getattr(args, 'channel_suffix_map', {}) or {}
    suffix = suffix_map.get(scenario, None)
    if suffix is not None:
        p = base / f"{scenario}_channels_{suffix}.npy"
        if p.exists():
            return str(p)

    candidates = sorted(base.glob(f"{scenario}_channels*.npy"), key=lambda x: x.stat().st_mtime, reverse=True)
    if candidates:
        return str(candidates[0])

    raise FileNotFoundError(f"No channel file found under {base} for scenario={scenario}")

def make_mrt_equal_power(H_group, P_total, eps=1e-30):
    G, K, M = H_group.shape
    hk_norm = np.linalg.norm(H_group, axis=2) + eps
    U = H_group / hk_norm[:, :, None]
    W_mrt = np.sqrt(P_total / K) * U
    return W_mrt


def _summarize_numeric_array(x):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return None
    return {
        "min": float(np.min(x)),
        "median": float(np.median(x)),
        "mean": float(np.mean(x)),
        "p90": float(np.quantile(x, 0.9)),
        "p99": float(np.quantile(x, 0.99)),
        "max": float(np.max(x)),
    }


def _fmt_linear_db_stats(stats, unit=""):
    if stats is None:
        return "n/a"
    suf = unit or ""
    return (
        f"min/med/mean/p90/p99/max="
        f"{stats['min']:.4g}{suf}({10*np.log10(stats['min'] + 1e-30):.2f}dB)/"
        f"{stats['median']:.4g}{suf}({10*np.log10(stats['median'] + 1e-30):.2f}dB)/"
        f"{stats['mean']:.4g}{suf}({10*np.log10(stats['mean'] + 1e-30):.2f}dB)/"
        f"{stats['p90']:.4g}{suf}({10*np.log10(stats['p90'] + 1e-30):.2f}dB)/"
        f"{stats['p99']:.4g}{suf}({10*np.log10(stats['p99'] + 1e-30):.2f}dB)/"
        f"{stats['max']:.4g}{suf}({10*np.log10(stats['max'] + 1e-30):.2f}dB)"
    )


def _compute_dataset_sinr_summary(H_group, W_group, sigma2, P_total, global_rank=0, prefix="[DATASET SINR]"):
    if H_group is None or W_group is None or sigma2 is None:
        log_info(f"{prefix} skip: missing H_group/W_group/sigma2.", global_rank=global_rank)
        return {}

    H_group = np.asarray(H_group)
    W_group = np.asarray(W_group)
    sigma2 = np.asarray(sigma2, dtype=np.float64).reshape(-1)
    if H_group.ndim != 3 or W_group.ndim != 3:
        log_info(f"{prefix} skip: expected H_group/W_group with shape (G,K,M), got H={H_group.shape}, W={W_group.shape}.", global_rank=global_rank)
        return {}
    if H_group.shape != W_group.shape:
        log_info(f"{prefix} skip: shape mismatch H={H_group.shape}, W={W_group.shape}.", global_rank=global_rank)
        return {}
    if sigma2.size not in (1, H_group.shape[0]):
        log_info(f"{prefix} skip: sigma2 shape incompatible with groups, sigma2={sigma2.shape}, G={H_group.shape[0]}.", global_rank=global_rank)
        return {}

    G = H_group.shape[0]
    if sigma2.size == 1:
        sigma2 = np.full((G,), float(sigma2.item()), dtype=np.float64)

    P_total = float(P_total)
    power = np.sum(np.abs(W_group) ** 2, axis=(1, 2), dtype=np.float64)
    scale = np.ones((G,), dtype=np.float64)
    valid = power > 1e-30
    scale[valid] = np.sqrt(P_total / power[valid])
    Wn = W_group * scale[:, None, None]

    Gmat = np.einsum('gkm,gjm->gkj', np.conj(H_group), Wn)
    Pmat = np.abs(Gmat) ** 2
    desired = np.diagonal(Pmat, axis1=1, axis2=2)
    interference = np.sum(Pmat, axis=2) - desired
    sinr_user = desired / (interference + sigma2[:, None] + 1e-30)
    sinr_min = np.min(sinr_user, axis=1)
    sinr_med = np.median(sinr_user, axis=1)
    sinr_mean = np.mean(sinr_user, axis=1)
    sum_rate = np.sum(np.log2(1.0 + sinr_user), axis=1)
    user_count = H_group.shape[1]

    summary = {
        "n_groups": int(G),
        "users_per_group": int(user_count),
        "sigma2": _summarize_numeric_array(sigma2),
        "desired": _summarize_numeric_array(desired.reshape(-1)),
        "interference": _summarize_numeric_array(interference.reshape(-1)),
        "sinr_user": _summarize_numeric_array(sinr_user.reshape(-1)),
        "sinr_group_min": _summarize_numeric_array(sinr_min),
        "sinr_group_med": _summarize_numeric_array(sinr_med),
        "sinr_group_mean": _summarize_numeric_array(sinr_mean),
        "sum_rate": _summarize_numeric_array(sum_rate),
    }

    log_info(f"{prefix} groups={G}, users_per_group={user_count}, total_power={P_total:.4g}", global_rank=global_rank)
    log_info(f"{prefix} sigma2: {_fmt_linear_db_stats(summary['sigma2'])}", global_rank=global_rank)
    log_info(f"{prefix} desired per-user power: {_fmt_linear_db_stats(summary['desired'])}", global_rank=global_rank)
    log_info(f"{prefix} interference per-user power: {_fmt_linear_db_stats(summary['interference'])}", global_rank=global_rank)
    log_info(f"{prefix} per-user SINR: {_fmt_linear_db_stats(summary['sinr_user'])}", global_rank=global_rank)
    log_info(f"{prefix} per-group min SINR: {_fmt_linear_db_stats(summary['sinr_group_min'])}", global_rank=global_rank)
    log_info(f"{prefix} per-group median SINR: {_fmt_linear_db_stats(summary['sinr_group_med'])}", global_rank=global_rank)
    log_info(f"{prefix} per-group mean SINR: {_fmt_linear_db_stats(summary['sinr_group_mean'])}", global_rank=global_rank)
    sr = summary['sum_rate']
    log_info(
        f"{prefix} per-group sum-rate: min/med/mean/p90/p99/max="
        f"{sr['min']:.4f}/{sr['median']:.4f}/{sr['mean']:.4f}/{sr['p90']:.4f}/{sr['p99']:.4f}/{sr['max']:.4f}",
        global_rank=global_rank,
    )
    return summary


def log_dataset_sinr_summary(H_group, W_group, sigma2, P_total, global_rank=0, prefix="[DATASET SINR]"):
    summary = _compute_dataset_sinr_summary(H_group, W_group, sigma2, P_total, global_rank=global_rank, prefix=f"{prefix}[LABEL]")
    if H_group is None:
        return {"label": summary}
    W_mrt = make_mrt_equal_power(np.asarray(H_group), float(P_total)).astype(np.complex64)
    mrt_summary = _compute_dataset_sinr_summary(H_group, W_mrt, sigma2, P_total, global_rank=global_rank, prefix=f"{prefix}[MRT]")
    return {"label": summary, "mrt": mrt_summary}


def run_debug_analyses(H_group, W_group, sigma2, args, global_rank=0):
    if not getattr(args, "debug", False):
        return

    G, K, _ = H_group.shape
    W_mrt_group = make_mrt_equal_power(H_group, args.bs_total_power).astype(np.complex64)

    mu_sample_idxs = list(range(min(2, G)))
    coupling_sample_idxs = list(range(min(8, G)))
    plot_sample_idxs = list(range(min(8, G)))

    for sample_idx in mu_sample_idxs:
        debug_mu_metrics(H_group, W_group, sigma2, args.bs_total_power,
                         sample_idx=sample_idx, max_users=min(K, 8), global_rank=global_rank)

    for sample_idx in coupling_sample_idxs:
        channel_coupling_analysis(H_group[sample_idx], eps=1e-12, sample_idx=sample_idx,
                                  save=True, cfg=args, global_rank=global_rank)

    for sample_idx in plot_sample_idxs:
        users = range(min(K, 4))
        plot_beam_pattern_polar_compare(W_mrt_group, W_group, cfg=args, sample_idx=sample_idx,
                                        users_to_plot=users, theta_deg=np.arange(-90, 90.5, 0.5),
                                        db_floor=-40, save=True, global_rank=global_rank)

        plot_beam_pattern_super_figure(H_group[sample_idx], W_mrt_group[sample_idx], W_group[sample_idx],
                                       cfg=args, sample_idx=sample_idx, users_to_plot=users,
                                       theta_deg=np.arange(-90, 90.5, 0.5), db_floor=-40,
                                       save=True, global_rank=global_rank)

_WORKER_CTX = None


def _init_group_worker(channels_active, K, M_t, solver, P, snr, snr_ref,
                       rho_max_th, kappa_th, sinr_tol, do_structure_filter):
    global _WORKER_CTX
    _WORKER_CTX = {
        "channels_active": channels_active,
        "P": P,
        "snr": snr,
        "snr_ref": snr_ref,
        "solver_obj": MaxMinSINRSOCP_DPP_A(K, M_t, solver=solver, verbose=False),
        "rho_max_th": rho_max_th,
        "kappa_th": kappa_th,
        "sinr_tol": sinr_tol,
        "do_structure_filter": do_structure_filter,
    }


def _solve_group_once(idx_tuple):
    ctx = _WORKER_CTX
    H = ctx["channels_active"][list(idx_tuple)]
    sigma2 = 0.0  # interference-only SOC target (no noise term in solver)
    rec = solve_and_validate_one_group(
        H, ctx["P"], sigma2, ctx["solver_obj"],
        rho_max_th=ctx["rho_max_th"], kappa_th=ctx["kappa_th"],
        sinr_tol=ctx["sinr_tol"], do_structure_filter=ctx["do_structure_filter"]
    )
    if rec is None:
        return None
    rec["user_idx"] = np.array(idx_tuple, dtype=np.int32)
    return rec


def build_dataset_groups(channels_active, args, solver="CLARABEL", snr_ref="median", global_rank=0,
                         oversample_factor=5, max_rounds=50, rho_max_th=0.7, kappa_th=100.0,
                         sinr_tol=1e-2, do_structure_filter=True):
    snr = args.target_snr
    P = args.bs_total_power
    U_total = channels_active.shape[0]
    G_target = args.num_groups
    K = args.users_per_group
    M_t = channels_active.shape[-1]
    workers = int(getattr(args, "dataset_build_workers", 1) or 1)

    records = []
    t_build0 = time.time()

    if workers <= 1:
        solver_obj = MaxMinSINRSOCP_DPP_A(K, M_t, solver=solver, verbose=False)

        for rd in range(max_rounds):
            t_rd0 = time.time()
            seen = set()
            need = G_target - len(records)
            if need <= 0:
                break
            G_try = int(max(need * oversample_factor, need))
            groups_idx = groups_iid_sample(U_total, G_try, K, seed=args.seed + rd, replace=False)

            for g in range(groups_idx.shape[0]):
                idx = tuple(sorted(map(int, groups_idx[g])))
                if idx in seen:
                    continue
                seen.add(idx)

                H = channels_active[list(idx)]
                sigma2 = 0.0  # interference-only SOC target (no noise term in solver)
                rec = solve_and_validate_one_group(H, P, sigma2, solver_obj,
                                                   rho_max_th=rho_max_th, kappa_th=kappa_th,
                                                   sinr_tol=sinr_tol, do_structure_filter=do_structure_filter)
                if rec is None:
                    continue
                rec["user_idx"] = np.array(idx, dtype=np.int32)
                records.append(rec)
                if len(records) >= G_target:
                    break

            log_info(f"[Round {rd}] kept={len(records)}/{G_target}, seen={len(seen)}, round_time={time.time()-t_rd0:.2f}s, total_time={time.time()-t_build0:.2f}s", global_rank=global_rank)
    else:
        log_info(f"[DATASET] parallel build enabled: workers={workers}", global_rank=global_rank)
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_group_worker,
            initargs=(channels_active, K, M_t, solver, P, snr, snr_ref,
                      rho_max_th, kappa_th, sinr_tol, do_structure_filter),
        ) as ex:
            for rd in range(max_rounds):
                t_rd0 = time.time()
                seen = set()
                need = G_target - len(records)
                if need <= 0:
                    break
                G_try = int(max(need * oversample_factor, need))
                groups_idx = groups_iid_sample(U_total, G_try, K, seed=args.seed + rd, replace=False)

                unique_groups = []
                for g in range(groups_idx.shape[0]):
                    idx = tuple(sorted(map(int, groups_idx[g])))
                    if idx in seen:
                        continue
                    seen.add(idx)
                    unique_groups.append(idx)

                chunk_submit = max(256, workers * 64)
                processed = 0
                valid_in_round = 0
                for c0 in range(0, len(unique_groups), chunk_submit):
                    batch_groups = unique_groups[c0:c0 + chunk_submit]
                    chunksize = max(1, len(batch_groups) // (workers * 4))
                    for rec in ex.map(_solve_group_once, batch_groups, chunksize=chunksize):
                        processed += 1
                        if rec is not None:
                            records.append(rec)
                            valid_in_round += 1
                            if len(records) >= G_target:
                                break
                    if (processed % max(200, chunk_submit) == 0) or (c0 + chunk_submit >= len(unique_groups)):
                        log_info(f"[Round {rd}] progress {processed}/{len(unique_groups)} | valid={valid_in_round} | kept_total={len(records)}/{G_target}", global_rank=global_rank)
                    if len(records) >= G_target:
                        break

                log_info(f"[Round {rd}] kept={len(records)}/{G_target}, seen={len(seen)}, round_time={time.time()-t_rd0:.2f}s, total_time={time.time()-t_build0:.2f}s", global_rank=global_rank)

    if len(records) == 0:
        raise RuntimeError("No valid groups collected.")

    G_final = min(len(records), G_target)
    H_out = np.stack([records[i]["H"] for i in range(G_final)], axis=0)
    W_out = np.stack([records[i]["W"] for i in range(G_final)], axis=0)
    t_out = np.array([records[i]["t_star"] for i in range(G_final)], dtype=np.float32)
    s2_out = np.array([records[i]["sigma2"] for i in range(G_final)], dtype=np.float32)
    idx_out = np.stack([records[i]["user_idx"] for i in range(G_final)], axis=0)
    summary = summarize_records(records[:G_final], global_rank=global_rank)
    log_info(f"[DATASET] build finished: kept={G_final}/{G_target}, total_build_time={time.time()-t_build0:.2f}s", global_rank=global_rank)
    return H_out, W_out, t_out, s2_out, idx_out, records, summary

class BeamformingDataset(Dataset):
    def __init__(self, scenario, args, global_rank=0):
        self.scenario = scenario
        self.args = args

        channel_file = resolve_channel_file(self.args.folder_name, self.scenario, self.args)
        log_info(f"Loading channel file: {channel_file}", global_rank=global_rank)
        channels = np.load(channel_file)

        self.channels_active = select_active_users(channels, True, True, self.args, global_rank)
        self.H_group, self.W_group, self.t_star, self.sigma2, self.user_idx, self.records, self.summary = build_dataset_groups(
            self.channels_active, self.args, solver="CLARABEL", snr_ref="median", global_rank=global_rank,
            oversample_factor=5, max_rounds=50, rho_max_th=0.7, kappa_th=100.0, sinr_tol=1e-2, do_structure_filter=True)

        dft_codebook = dft_codebook_generation(self.args.bs_antenna_num, M=self.args.DFT_codebook_size)
        probing = generate_probing_matrix(dft_codebook, self.args.DFT_select_codebook_size, global_rank=global_rank)

        G, K, M = self.H_group.shape
        B = probing.shape[1]
        power = compute_power_measurement(probing, self.H_group, self.args, global_rank=global_rank)
        self.power_measurements = power.astype(np.float32)

        self.W_mrt_group = make_mrt_equal_power(self.H_group, self.args.bs_total_power).astype(np.complex64)

        W_dft = np.fft.fft(self.W_group, axis=-1)
        self.w_fft_real = np.real(W_dft).astype(np.float32)
        self.w_fft_imag = np.imag(W_dft).astype(np.float32)

        log_info(f"Dataset ready: G={G}, K={K}, M={M}, B={B}", global_rank=global_rank)

        run_debug_analyses(self.H_group, self.W_group, self.sigma2, self.args, global_rank=global_rank)

    def __len__(self):
        return self.H_group.shape[0]

    def __getitem__(self, idx):
        x = torch.tensor(self.power_measurements[idx], dtype=torch.float32)
        y = torch.tensor(np.stack([self.w_fft_real[idx], self.w_fft_imag[idx]], axis=1), dtype=torch.float32)
        t = torch.tensor(self.t_star[idx], dtype=torch.float32)
        return {
            "input_power": x,
            "target_w_fft_ri": y,
            "target_t_star": t,
            "sigma2": torch.tensor(self.sigma2[idx], dtype=torch.float32),
            "user_idx": torch.tensor(self.user_idx[idx], dtype=torch.int64),
        }

if __name__ == "__main__":
    cfg = Config()
    cfg.scenario = "boston5g_28"
    cfg.folder_name = "/home/ruihang/dataset/DeepMIMO/"
    cfg.channel_threshold = 1e-8
    cfg.seed = 42
    cfg.num_groups = 8
    cfg.users_per_group = 4
    cfg.bs_total_power = 1.0
    cfg.target_snr = 20
    cfg.debug = True

    cfg.channel_suffix_map = {
        'boston5g_28': 'tx2_rx1',
        'o1b_28': 'tx2_rx0',
        'i2_28b': 'tx1_rx0',
        'city_3_houston_3p5': 'tx3_rx0',
        'asu_campus_3p5': 'default_sets',
    }

    setup_logging("/home/ruihang/DeepMIMO/DeepMIMO/clawbot_codes/log/debug_log.txt")

    ds = BeamformingDataset(cfg.scenario, cfg, global_rank=0)
    one = ds[0]
    log_info(f"sample shapes: input={tuple(one['input_power'].shape)}, target={tuple(one['target_w_fft_ri'].shape)}", global_rank=0)
    log_info(f"sample t_star: {one['target_t_star']:.4f}, sigma2: {one['sigma2']:.4e}", global_rank=0)
    log_info(f"sample user_idx: {one['user_idx'].tolist()}", global_rank=0)
