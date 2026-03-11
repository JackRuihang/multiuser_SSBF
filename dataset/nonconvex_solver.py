import time
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import os

from config.logging_config import log_info

def snrdb_to_sigma2_from_channel(H, P, snr_db, ref="median"):
    """
    H: (K, M_t) complex, one user group
    P: total transmit power constraint
    snr_db: reference SNR in dB
    ref: "median" / "mean" / "min"
    """
    snr_lin = 10.0 ** (snr_db / 10.0)
    hk_pow = np.sum(np.abs(H)**2, axis=1)

    if ref == "median":
        pref = P * np.median(hk_pow)
    elif ref == "mean":
        pref = P * np.mean(hk_pow)
    elif ref == "min":
        pref = P * np.min(hk_pow)
    else:
        raise ValueError("ref must be 'median'/'mean'/'min'")

    sigma2 = pref / snr_lin
    return float(sigma2)

class MaxMinSINRSOCP_DPP_A:

    def __init__(self, K, M_t, solver="CLARABEL", verbose=False):
        self.K = K
        self.M_t = M_t
        self.solver = solver
        self.verbose = verbose

        self.Hr = cp.Parameter((K, M_t))
        self.Hi = cp.Parameter((K, M_t))
        self.P = cp.Parameter(nonneg=True)
        self.sqrt_sigma = cp.Parameter(nonneg=True)
        self.alpha = cp.Parameter(nonneg=True)

        self.Wr = cp.Variable((M_t, K))
        self.Wi = cp.Variable((M_t, K))

        self._prob = self._build_problem()

    def _build_problem(self):
        """
        Build a feasibility SOCP for a given alpha (float):
            ||[interference(real,imag), sqrt_sigma]||_2 <= alpha * s_k
            s_k = Re(h_k^H w_k), with Im(h_k^H w_k)=0 and s_k>=0
        """
        K = self.K
        Wr, Wi = self.Wr, self.Wi

        cons = []

        cons.append(cp.sum_squares(Wr) + cp.sum_squares(Wi) <= self.P)

        for k in range(K):
            hr = self.Hr[k, :]
            hi = self.Hi[k, :]

            re_proj = hr @ Wr + hi @ Wi
            im_proj = -hr @ Wi + hi @ Wr

            sk_re = re_proj[k]
            sk_im = im_proj[k]

            if K > 1:
                idx = [j for j in range(K) if j != k]
                ik_re = re_proj[idx]
                ik_im = im_proj[idx]
                left = cp.norm(cp.hstack([ik_re, ik_im, self.sqrt_sigma]), 2)
            else:
                left = cp.norm(cp.hstack([self.sqrt_sigma]), 2)

            cons.append(left <= self.alpha * sk_re)

            cons.append(sk_im == 0)
            cons.append(sk_re >= 0)

        prob = cp.Problem(cp.Minimize(0), cons)
        return prob

    def feasible(self, H, P, sigma2, t):
        """
        Check if a given t is feasible and return W when feasible.
        H: (K, M_t) complex
        W: (M_t, K) complex
        """
        self.Hr.value = np.real(H)
        self.Hi.value = np.imag(H)
        self.P.value = float(P)
        self.sqrt_sigma.value = float(np.sqrt(sigma2))

        if t <= 0 or (not np.isfinite(t)):
            return False, None
        self.alpha.value = float(1.0 / np.sqrt(t))

        prob = self._prob

        try:
            if self.solver.upper() == "SCS":
                prob.solve(
                    solver="SCS",
                    verbose=self.verbose,
                    warm_start=True,
                    max_iters=8000,
                    eps=1e-4,
                    scale=5.0
                )
            else:
                prob.solve(
                    solver=self.solver,
                    verbose=self.verbose,
                    warm_start=True
                )

            if prob.status != "optimal":
                return False, None
            W = self.Wr.value + 1j * self.Wi.value

            W_user_first = W.T
            sinr, _, _, _ = _compute_sinr(H, W_user_first, sigma2, eps=1e-30)
            if np.min(sinr) < t * (1.0 - 1e-4):
                return False, None

            return True, W

        except Exception as e:
            # log_info(f"[SolverError] t={t:.3e}, err={type(e).__name__}: {e}")
            return False, None

def sinr_upper_bound(H, P, sigma2, eps=1e-30):
    hk2 = np.sum(np.abs(H)**2, axis=1)
    return float(np.min(P * hk2 / (sigma2 + eps)))

def maxmin_sinr_socp_one_group(H, P, sigma2,
                                   solver_obj: MaxMinSINRSOCP_DPP_A,
                                   bisect_iters=8,
                                   t_low=1e-16, t_high=1e2,
                                   ratio_tol=1e-3):
    """
    Faster bisection:
      - Ensure lo feasible, hi infeasible
      - Stop early if hi/lo <= 1+ratio_tol
    """
    lo = float(t_low)
    ok, _ = solver_obj.feasible(H, P, sigma2, lo)
    if not ok:
        for _ in range(20):
            lo *= 0.1
            ok, _ = solver_obj.feasible(H, P, sigma2, lo)
            if ok:
                break
        if not ok:
            return 0.0, None
    hi = min(float(t_high), 1.2 * sinr_upper_bound(H, P, sigma2))
    hi = max(hi, 1e-6)
    ok, _ = solver_obj.feasible(H, P, sigma2, hi)
    if ok:
        for _ in range(20):
            hi *= 2.0
            ok, _ = solver_obj.feasible(H, P, sigma2, hi)
            if not ok:
                break
        if ok:
            ok2, W2 = solver_obj.feasible(H, P, sigma2, hi)
            return (hi, W2) if ok2 else (hi, None)
    W_best = None
    for _ in range(bisect_iters):
        mid = float(np.sqrt(lo * hi))
        ok, W_mid = solver_obj.feasible(H, P, sigma2, mid)
        if ok:
            lo = mid
            W_best = W_mid
        else:
            hi = mid

        if hi / lo <= (1.0 + ratio_tol):
            break
    return lo, W_best

def solve_and_validate_one_group(
    H, P, sigma2, solver_obj,
    rho_max_th=0.7,
    kappa_th=100.0,
    sinr_tol=1e-2,
    do_structure_filter=True,
):
    stats = channel_coupling_analysis(
        H, verbose=False, save=False, cfg=None
    )
    if do_structure_filter:
        if stats["rho_max"] >= rho_max_th:
            return None
        if stats["kappa"] >= kappa_th:
            return None

    t_star, W = maxmin_sinr_socp_one_group(
        H, P, sigma2,
        solver_obj=solver_obj,
        bisect_iters=8,
        t_low=1e-3,
        t_high=1e2,
        ratio_tol=1e-3
    )
    if W is None or (not np.isfinite(t_star)) or t_star <= 0:
        return None

    W_user_first = W.T
    sinr, _, _, _ = _compute_sinr(H, W_user_first, sigma2, eps=1e-30)
    if np.min(sinr) < t_star * (1.0 - sinr_tol):
        return None

    return {
        "H": H.astype(np.complex64),
        "W": W_user_first.astype(np.complex64),
        "t_star": float(t_star),
        "sigma2": float(sigma2),
        "stats": stats,
        "sinr_min": float(np.min(sinr)),
    }

def solve_all_groups(H_group, args, solver="CLARABEL", snr_ref='median', global_rank=0):
    """
    H_group: (G, K, M_t) complex
    Return:
      t_star_all: (G,)
      W_all: (G, K, M_t) complex (user-first)
    """
    snr = args.target_snr
    P = args.bs_total_power

    G, K, M_t = H_group.shape
    t_star_all = np.zeros(G, dtype=np.float32)
    W_all = np.zeros((G, K, M_t), dtype=np.complex64)
    sigma2_all = np.zeros(G, dtype=np.float32)

    solver_obj = MaxMinSINRSOCP_DPP_A(K, M_t, solver=solver, verbose=False)

    num_fail = 0
    for g in range(G):
        H = H_group[g]
        t0 = time.time()

        if snr is not None:
            sigma2 = snrdb_to_sigma2_from_channel(H, P, snr_db=snr, ref=snr_ref)
        else:
            sigma2 = 0.0

        t_star, W = maxmin_sinr_socp_one_group(
            H, P, sigma2,
            solver_obj=solver_obj,
            bisect_iters=8,
            t_low=1e-3,
            t_high=1e2,
            ratio_tol=1e-3
        )

        if W is None or (not np.isfinite(t_star)) or t_star <= 0:
            num_fail += 1
            t_star_all[g] = 0.0
            log_info(f"[{g:04d}/{G}] FAIL", global_rank=global_rank)
            continue

        W_all[g] = W.T
        t_star_all[g] = t_star
        sigma2_all[g] = sigma2
        log_info(f"[{g:04d}/{G}] t*={t_star:.3e}, time={time.time()-t0:.2f}s", global_rank=global_rank)

    log_info(f"Done. success={G-num_fail}/{G}, fail={num_fail}/{G}", global_rank=global_rank)
    return t_star_all, W_all, sigma2_all

def _compute_sinr(H, W_user_first, sigma2, eps=1e-30):
    """
    H: (K,M)
    W_user_first: (K,M)  (user-first)
    return: sinr(K,), desired(K,), interf(K,), Pmat(K,K)
    """
    G = H.conj() @ W_user_first.T
    Pmat = np.abs(G)**2
    desired = np.diag(Pmat)
    interf = Pmat.sum(axis=1) - desired
    sinr = desired / (interf + sigma2 + eps)
    return sinr, desired, interf, Pmat

def _make_mrt_equal_power(H, P_total, eps=1e-30):
    """
    MRT with equal power per user, total power = P_total.
    return W_mrt: (K,M)
    """
    K, M = H.shape
    hk_norm = np.linalg.norm(H, axis=1) + eps
    U = H / hk_norm[:, None]
    W = np.sqrt(P_total / K) * U
    return W

def _make_mrt_match_power(H, wk2, eps=1e-30):
    """
    MRT with per-user power matched to given wk2 (e.g. from W_sinr).
    return W_mrt: (K,M)
    """
    hk_norm = np.linalg.norm(H, axis=1) + eps
    U = H / hk_norm[:, None]
    W = np.sqrt(np.maximum(wk2, 0.0))[:, None] * U
    return W

def debug_mu_metrics(H, W, sigma2, P_total,
                     sample_idx=0, max_users=8, eps=1e-30, global_rank=0):

    assert H.ndim == 3, f"H_group should be (B, K, M), got {H.shape}"
    assert W.ndim == 3,       f"W should be (B, K, M), got {W.shape}"

    B, K, M = H.shape
    assert W.shape == (B, K, M), \
        f"W shape mismatch: {W.shape} vs {(B, K, M)}"

    U_show = min(K, max_users)

    H = H[sample_idx]
    W = W[sample_idx]
    sigma2 = sigma2[sample_idx]

    hk2 = np.sum(np.abs(H)**2, axis=1)
    wk2 = np.sum(np.abs(W)**2, axis=1)
    P_used = wk2.sum()

    log_info("========== MULTI-USER DEBUG ==========", global_rank=global_rank)
    log_info(f"Users (K) = {K}, Antennas (M) = {M}", global_rank=global_rank)
    log_info(f"Total power constraint = {P_total:.3e}", global_rank=global_rank)
    log_info(f"Total used power = {P_used:.3e} "
          f"(ratio = {P_used/(P_total + eps):.3f})", global_rank=global_rank)

    log_info(f"||h||^2 min/median/max = "
          f"{hk2.min():.3e} / {np.median(hk2):.3e} / {hk2.max():.3e}", global_rank=global_rank)
    log_info(f"||w||^2 min/median/max = "
          f"{wk2.min():.3e} / {np.median(wk2):.3e} / {wk2.max():.3e}", global_rank=global_rank)
    log_info(f"Noise variance = {sigma2:.3e}; Noise db = {10 * np.log10(sigma2 + eps):.2f} dB", global_rank=global_rank)

    align = np.zeros(K)
    desired_power = np.zeros(K)

    for k in range(K):
        hk = H[k]
        wk = W[k]

        align[k] = np.abs(np.vdot(hk, wk)) / \
                   (np.linalg.norm(hk) * np.linalg.norm(wk) + eps)

        desired_power[k] = np.abs(np.vdot(hk, wk))**2

    upper_bound = wk2 * hk2 + eps
    ratio_to_upper = desired_power / upper_bound

    log_info("--- Per-user diagonal checks (first few users) ---", global_rank=global_rank)
    for k in range(U_show):
        log_info(f"user {k:2d}: "
              f"||h||^2={hk2[k]:.2e}, "
              f"||w||^2={wk2[k]:.2e}, "
              f"alignment={align[k]:.4f}, "
              f"(|h^H w|^2)/(||h||^2||w||^2)={ratio_to_upper[k]:.4f}", global_rank=global_rank)

    log_info(f"Alignment min/median/max = "
          f"{align.min():.4f} / "
          f"{np.median(align):.4f} / "
          f"{align.max():.4f}", global_rank=global_rank)

    log_info(f"Upper-bound ratio min/median/max = "
          f"{ratio_to_upper.min():.4f} / "
          f"{np.median(ratio_to_upper):.4f} / "
          f"{ratio_to_upper.max():.4f}", global_rank=global_rank)

    W_sinr = W

    W_mrt_eq = _make_mrt_equal_power(H, P_total, eps=eps)

    wk2_sinr = np.sum(np.abs(W_sinr)**2, axis=1)
    W_mrt_mp = _make_mrt_match_power(H, wk2_sinr, eps=eps)

    sinr_s, des_s, int_s, Pmat_s = _compute_sinr(H, W_sinr,  sigma2, eps=eps)
    sinr_e, des_e, int_e, Pmat_e = _compute_sinr(H, W_mrt_eq, sigma2, eps=eps)
    sinr_m, des_m, int_m, Pmat_m = _compute_sinr(H, W_mrt_mp, sigma2, eps=eps)

    def _stat(x):
        return float(np.min(x)), float(np.median(x)), float(np.max(x))

    s_min, s_med, s_max = _stat(sinr_s)
    e_min, e_med, e_max = _stat(sinr_e)
    m_min, m_med, m_max = _stat(sinr_m)

    log_info("--- SINR comparison (SINR-opt vs MRT) ---", global_rank=global_rank)
    log_info(f"[SINR-opt]   min/med/max = {s_min:.3e} / {s_med:.3e} / {s_max:.3e}", global_rank=global_rank)
    log_info(f"[MRT-eqPow]  min/med/max = {e_min:.3e} / {e_med:.3e} / {e_max:.3e}", global_rank=global_rank)
    log_info(f"[MRT-matchP] min/med/max = {m_min:.3e} / {m_med:.3e} / {m_max:.3e}", global_rank=global_rank)

    log_info(f"Gain (min SINR):  SINR-opt / MRT-eqPow  = {(s_min+eps)/(e_min+eps):.3f}x", global_rank=global_rank)
    log_info(f"Gain (min SINR):  SINR-opt / MRT-matchP = {(s_min+eps)/(m_min+eps):.3f}x", global_rank=global_rank)

    log_info("--- Per-user SINR (first few users) ---", global_rank=global_rank)
    for k in range(U_show):
        log_info(f"user {k:2d}: "
                 f"SINR-opt={sinr_s[k]:.3e} ({10*np.log10(sinr_s[k]+eps):6.2f} dB) | "
                 f"MRT-eq={sinr_e[k]:.3e} ({10*np.log10(sinr_e[k]+eps):6.2f} dB) | "
                 f"MRT-mP={sinr_m[k]:.3e} ({10*np.log10(sinr_m[k]+eps):6.2f} dB)",
                 global_rank=global_rank)

    leak_s = float(np.sum(Pmat_s) - np.sum(np.diag(Pmat_s)))
    leak_e = float(np.sum(Pmat_e) - np.sum(np.diag(Pmat_e)))
    leak_m = float(np.sum(Pmat_m) - np.sum(np.diag(Pmat_m)))

    sig_s = float(np.sum(np.diag(Pmat_s)))
    sig_e = float(np.sum(np.diag(Pmat_e)))
    sig_m = float(np.sum(np.diag(Pmat_m)))

    leak_ratio_s = leak_s / (sig_s + eps)
    leak_ratio_e = leak_e / (sig_e + eps)
    leak_ratio_m = leak_m / (sig_m + eps)

    max_interf_s = float(np.max(int_s))
    max_interf_e = float(np.max(int_e))
    max_interf_m = float(np.max(int_m))

    log_info("--- Leakage diagnostics ---", global_rank=global_rank)
    log_info(f"Leak(offdiag):   S={leak_s:.3e}, E={leak_e:.3e}, M={leak_m:.3e}", global_rank=global_rank)
    log_info(f"Leak/Signal:     S={leak_ratio_s:.3e}, E={leak_ratio_e:.3e}, M={leak_ratio_m:.3e}", global_rank=global_rank)
    log_info(f"Max user interf: S={max_interf_s:.3e}, E={max_interf_e:.3e}, M={max_interf_m:.3e}", global_rank=global_rank)

    if P_used > P_total * (1 + 1e-3):
        log_info("[Warning] Power constraint violated. "
              "Beamformers may not be properly normalized.", global_rank=global_rank)
    else:
        log_info("[OK] Power constraint satisfied (within tolerance).", global_rank=global_rank)

    log_info("========================================", global_rank=global_rank)

def plot_beam_pattern_polar_compare(
    W_mrt,
    W_sinr,
    cfg=None,
    sample_idx=0,
    users_to_plot=None,
    theta_deg=None,
    db_floor=-40,
    save=True,
    global_rank=0
):
    """
    Plot beam patterns for selected users in polar coordinates (MRT vs SINR-opt).

    Args:
        W_mrt:  (U, M) complex ndarray, MRT beamformer per user (row-wise)
        W_sinr: (U, M) complex ndarray, SINR-opt beamformer per user (row-wise)
        cfg: config object, should contain at least:
                - bs_antenna_spacing (typically 0.5)
                - bs_antenna_num (M)
                - folder_name, scenario (used for save path)
                Optional:
                - snr_db (used for naming/title)
                - noise_sigma2 or sigma2 (to indicate noiseless/noisy)
        users_to_plot: list/array of user indices to plot; default is first users
        theta_deg: angle grid, default -90..90 with 0.5 deg resolution
        db_floor: lower dB floor (e.g., -40 dB)
        save: whether to save figure
    """
    W_mrt = W_mrt[sample_idx, :, :]
    W_sinr = W_sinr[sample_idx, :, :]
    assert W_mrt.ndim == 2 and W_sinr.ndim == 2, "W_mrt/W_sinr should be (U, M)"
    U, M = W_mrt.shape
    assert W_sinr.shape == (U, M), "W_mrt and W_sinr must have same shape"

    if users_to_plot is None:
        users_to_plot = list(range(min(4, U)))
    else:
        users_to_plot = list(users_to_plot)[:4]

    num_plots = len(users_to_plot)
    rows, cols = 1, 4

    if theta_deg is None:
        theta_deg = np.linspace(-90, 90, 361)
    theta_rad = np.deg2rad(theta_deg)

    d_lambda = float(getattr(cfg, "bs_antenna_spacing", 0.5))
    num_ant = int(getattr(cfg, "bs_antenna_num", M))
    assert num_ant == M, f"cfg.bs_antenna_num({num_ant}) != W shape M({M})"

    n = np.arange(num_ant).reshape(-1, 1)
    array_response = np.exp(1j * 2 * np.pi * d_lambda * n * np.sin(np.deg2rad(theta_deg)))

    snr_db = getattr(cfg, "target_snr", None)

    if snr_db is not None:
        snr_tag = f"snr{int(round(snr_db))}dB"
    else:
        snr_tag = "noiseless"

    fig, axes = plt.subplots(
        rows, cols, figsize=(18, 4.5),
        subplot_kw={'projection': 'polar'}
    )
    axes = axes.flatten()

    for plot_i, u in enumerate(users_to_plot):
        ax = axes[plot_i]

        w1 = W_mrt[u, :]
        w2 = W_sinr[u, :]

        w1 = w1.reshape(1, -1)
        w2 = w2.reshape(1, -1)

        bp1 = np.abs((w1 @ array_response).flatten())
        bp2 = np.abs((w2 @ array_response).flatten())

        eps = 1e-12
        bp1_db = 20 * np.log10(bp1 + eps)
        bp2_db = 20 * np.log10(bp2 + eps)
        bp1_db -= np.max(bp1_db)
        bp2_db -= np.max(bp2_db)

        bp1_db = np.maximum(bp1_db, db_floor)
        bp2_db = np.maximum(bp2_db, db_floor)

        ax.plot(theta_rad, bp1_db, linewidth=2, label="MRT")
        ax.plot(theta_rad, bp2_db, linewidth=2, linestyle="--", label="SINR-opt")

        ax.set_thetamin(-90)
        ax.set_thetamax(90)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction('anticlockwise')

        ax.set_rlim(db_floor, 0)
        ax.grid(True, alpha=0.6)

        ax.set_xticks(np.linspace(-np.pi/2, np.pi/2, 7))
        ax.set_xticklabels(['-90deg', '-60deg', '-30deg', '0deg', '30deg', '60deg', '90deg'], fontsize=10)
        r_ticks = np.arange(db_floor, 1, 10)
        ax.set_yticks(r_ticks)
        ax.set_yticklabels([f'{t} dB' for t in r_ticks], fontsize=9)

        ax.set_title(f"User {u}  |  {snr_tag}", fontsize=12)

        ax.legend(loc="lower left", bbox_to_anchor=(0.0, -0.15), fontsize=10, frameon=False)

    for ax in axes[num_plots:]:
        ax.axis('off')

    plt.tight_layout()

    if save:
        folder = getattr(cfg, "folder_name", ".")
        scenario = getattr(cfg, "scenario", "scenario")
        out_dir = os.path.join(folder, scenario, "debug_beam_patterns", snr_tag)
        os.makedirs(out_dir, exist_ok=True)
        filename = f"{scenario}_{snr_tag}_group-{sample_idx:04d}.png"
        out_path = os.path.join(out_dir, filename)

        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        log_info(f"[Saved] {out_path}", global_rank=global_rank)

    return fig, axes

def plot_beam_pattern_super_figure(
    H,
    W_mrt,
    W_sinr,
    cfg=None,
    sample_idx=0,
    users_to_plot=None,
    theta_deg=None,
    db_floor=-40,
    save=True,
    global_rank=0
):
    """
    Super debug figure with 4 columns per user row:
      [MRT vs SINR overlay | SINR only | MRT only | channel coupling heatmap]
    H:      (K, M) for one group
    W_mrt:  (U, M) for one group
    W_sinr: (U, M) for one group
    """
    assert H.ndim == 2 and W_mrt.ndim == 2 and W_sinr.ndim == 2, "H/W should be 2D"
    K, M = H.shape
    U, M2 = W_mrt.shape
    assert M == M2 and W_sinr.shape == (U, M), "shape mismatch among H/W"

    if users_to_plot is None:
        users_to_plot = list(range(min(4, U)))
    else:
        users_to_plot = list(users_to_plot)

    if theta_deg is None:
        theta_deg = np.linspace(-90, 90, 361)
    theta_rad = np.deg2rad(theta_deg)

    d_lambda = float(getattr(cfg, "bs_antenna_spacing", 0.5))
    n = np.arange(M).reshape(-1, 1)
    array_response = np.exp(1j * 2 * np.pi * d_lambda * n * np.sin(np.deg2rad(theta_deg)))

    snr_db = getattr(cfg, "target_snr", None)
    snr_tag = f"snr{int(round(snr_db))}dB" if snr_db is not None else "noiseless"

    eps = 1e-12

    Hn = H / (np.linalg.norm(H, axis=1, keepdims=True) + eps)
    C = np.abs(Hn @ Hn.conj().T)
    np.fill_diagonal(C, 1.0)

    nrows = len(users_to_plot)
    fig = plt.figure(figsize=(22, 5.2 * nrows))
    gs = fig.add_gridspec(nrows=nrows, ncols=4, wspace=0.32, hspace=0.45)

    for r, u in enumerate(users_to_plot):
        w_mrt = W_mrt[u, :].reshape(1, -1)
        w_sinr = W_sinr[u, :].reshape(1, -1)

        bp_mrt = np.abs((w_mrt @ array_response).flatten())
        bp_sinr = np.abs((w_sinr @ array_response).flatten())

        bp_mrt_db = 20 * np.log10(bp_mrt + eps)
        bp_sinr_db = 20 * np.log10(bp_sinr + eps)
        bp_mrt_db -= np.max(bp_mrt_db)
        bp_sinr_db -= np.max(bp_sinr_db)
        bp_mrt_db = np.maximum(bp_mrt_db, db_floor)
        bp_sinr_db = np.maximum(bp_sinr_db, db_floor)

        # col 1: overlay
        ax0 = fig.add_subplot(gs[r, 0], projection='polar')
        ax0.plot(theta_rad, bp_sinr_db, linewidth=2, linestyle='--', label='SINR-opt')
        ax0.plot(theta_rad, bp_mrt_db, linewidth=2, label='MRT')
        ax0.set_title(f"User {u} overlay")
        ax0.set_thetamin(-90); ax0.set_thetamax(90)
        ax0.set_theta_zero_location('N'); ax0.set_theta_direction('anticlockwise')
        ax0.set_rlim(db_floor, 0); ax0.grid(True, alpha=0.6)
        ax0.legend(loc='lower left', bbox_to_anchor=(0.0, -0.15), fontsize=9, frameon=False)

        # col 2: SINR only
        ax1 = fig.add_subplot(gs[r, 1], projection='polar')
        ax1.plot(theta_rad, bp_sinr_db, linewidth=2, linestyle='--', label='SINR-opt', color='tab:orange')
        ax1.set_title(f"User {u} SINR-opt")
        ax1.set_thetamin(-90); ax1.set_thetamax(90)
        ax1.set_theta_zero_location('N'); ax1.set_theta_direction('anticlockwise')
        ax1.set_rlim(db_floor, 0); ax1.grid(True, alpha=0.6)

        # col 3: MRT only
        ax2 = fig.add_subplot(gs[r, 2], projection='polar')
        ax2.plot(theta_rad, bp_mrt_db, linewidth=2, label='MRT', color='tab:blue')
        ax2.set_title(f"User {u} MRT")
        ax2.set_thetamin(-90); ax2.set_thetamax(90)
        ax2.set_theta_zero_location('N'); ax2.set_theta_direction('anticlockwise')
        ax2.set_rlim(db_floor, 0); ax2.grid(True, alpha=0.6)

        # col 4: channel coupling (repeat each row as requested)
        ax3 = fig.add_subplot(gs[r, 3])
        im = ax3.imshow(C, aspect='auto')
        ax3.set_title(f"Group coupling | User {u} row")
        ax3.set_xlabel('User j')
        ax3.set_ylabel('User i')
        fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    fig.suptitle(f"{getattr(cfg, 'scenario', 'scenario')} | group={sample_idx} | {snr_tag}", fontsize=14)

    if save:
        folder = getattr(cfg, "folder_name", ".")
        scenario = getattr(cfg, "scenario", "scenario")
        out_dir = os.path.join(folder, scenario, "debug_beam_super", snr_tag)
        os.makedirs(out_dir, exist_ok=True)
        filename = f"{scenario}_{snr_tag}_group-{sample_idx:04d}_super.png"
        out_path = os.path.join(out_dir, filename)
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        log_info(f"[Saved] {out_path}", global_rank=global_rank)

    return fig

def channel_coupling_analysis(H, eps=1e-12, sample_idx=0, plot=False, verbose=True, save=False, cfg=None, global_rank=0):
    """
    H: (K, M) complex numpy array
    """

    assert H.ndim == 2, "H must be (K, M)"

    K, M = H.shape

    norms = np.linalg.norm(H, axis=1)
    if np.any(norms < eps):
        raise ValueError("Some channel norms are too small.")

    Hn = H / (norms[:, None] + eps)

    G = Hn @ Hn.conj().T
    C = np.abs(G)
    np.fill_diagonal(C, 1.0)

    off = C[~np.eye(K, dtype=bool)]
    rho_mean = off.mean() if off.size > 0 else 0.0
    rho_max  = off.max()  if off.size > 0 else 0.0

    evals = np.linalg.eigvalsh(G)
    lam_min = np.maximum(evals[0].real, 0.0)
    lam_max = np.maximum(evals[-1].real, 0.0)
    kappa = lam_max / (lam_min + eps)

    s = np.sum(np.maximum(evals.real, 0.0))
    if s < eps:
        r_eff = 0.0
    else:
        p = np.maximum(evals.real, 0.0) / s
        p = np.clip(p, eps, 1.0)
        r_eff = np.exp(-np.sum(p * np.log(p)))

    nonorth = np.linalg.norm(G - np.eye(K), ord='fro') / np.sqrt(max(K*(K-1), 1))

    if save:
        fig = plt.figure(figsize=(6, 5), dpi=140)
        plt.imshow(C, aspect='auto')
        plt.colorbar(label="|<h_i, h_j>|")
        plt.title("User Channel Coupling (Normalized)")
        plt.xlabel("User j")
        plt.ylabel("User i")
        plt.tight_layout()

        folder = getattr(cfg, "folder_name", ".") if cfg is not None else "."
        scenario = getattr(cfg, "scenario", "scenario") if cfg is not None else "scenario"
        snr_db = getattr(cfg, "target_snr", None)
        snr_tag = f"snr{int(round(snr_db))}dB" if snr_db is not None else "noiseless"

        out_dir = os.path.join(folder, scenario, "debug_channel_coupling", snr_tag)
        os.makedirs(out_dir, exist_ok=True)

        filename = f"{scenario}_{snr_tag}_group-{sample_idx:04d}.png"
        out_path = os.path.join(out_dir, filename)
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        log_info(f"[Saved] {out_path}", global_rank=global_rank)
        plt.close(fig)

    return {
        "C": C,
        "rho_mean": float(rho_mean),
        "rho_max": float(rho_max),
        "kappa": float(kappa),
        "r_eff": float(r_eff),
        "nonorth": float(nonorth)
    }
