import numpy as np
import torch
from config.logging_config import log_info


def dft_codebook_generation(bs_antenna_num, M=64, normalize=True):
    antennas = torch.arange(bs_antenna_num)
    beams = torch.arange(M)
    f = torch.exp(-1j * 2 * np.pi * antennas[:, None] * beams / M)
    if normalize:
        f = f / torch.linalg.norm(f, dim=0)
    return f.numpy()


def generate_probing_matrix(dft_codebook, dft_select_codebook_size, global_rank=0):
    log_info(f"Generating probing matrix with {dft_select_codebook_size} beams", global_rank=global_rank)
    num_ant, num_beams = dft_codebook.shape
    if dft_select_codebook_size > num_beams:
        raise ValueError("dft_select_codebook_size > codebook beams")
    selected = np.linspace(0, num_beams - 1, dft_select_codebook_size, dtype=int)
    probing = np.zeros((num_ant, dft_select_codebook_size), dtype=complex)
    for i, b in enumerate(selected):
        probing[:, i] = dft_codebook[:, b]
    return probing


def compute_power_measurement(probing, H_group, cfg, global_rank=0, eps=1e-12):
    log_info("Computing probing power (groupwise)", global_rank=global_rank)
    Y = H_group @ probing
    clean = np.abs(Y)**2

    if cfg.target_snr is None:
        return clean.astype(np.float32)

    p_users = np.sum(np.abs(H_group)**2, axis=2)
    P_ref_g = np.median(p_users, axis=1)
    P_ref_g = np.maximum(P_ref_g, eps)

    noise_power_g = P_ref_g / (10 ** (cfg.target_snr / 10))
    std_g = np.sqrt(noise_power_g / 2.0)

    n = (np.random.normal(0, std_g[:, None, None], clean.shape) +
         1j*np.random.normal(0, std_g[:, None, None], clean.shape))

    noisy = np.abs(Y + n)**2
    return noisy.astype(np.float32)
