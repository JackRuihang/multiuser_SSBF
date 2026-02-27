import os
import copy
import json
import numpy as np
import deepmimo as dm

from config.config import Config
from config.logging_config import setup_logging, logger


SCENARIO_DEFAULT_SETS = {
    'i2_28b': {'tx_sets': [1], 'rx_sets': [2]},
    'o1b_28': {'tx_sets': [2], 'rx_sets': [0]},
    'boston5g_28': {'tx_sets': [2], 'rx_sets': [1]},
    'city_3_houston_3p5': {'tx_sets': [3], 'rx_sets': [0]},
    'asu_campus_3p5': {'tx_sets': None, 'rx_sets': None},
}


def setup_channel_parameters(scenario, cfg):
    ch = dm.ChannelParameters()

    ch.bs_antenna.shape = np.array([int(getattr(cfg, 'bs_antenna_num', 64)), 1])
    ch.bs_antenna.spacing = float(getattr(cfg, 'bs_antenna_spacing', 0.5))
    ch.bs_antenna.rotation = getattr(cfg, 'bs_antenna_rotation', [0, 0, 0])

    ch.ue_antenna.shape = np.array([int(getattr(cfg, 'ue_antenna_num', 1)), 1])
    ch.ue_antenna.spacing = float(getattr(cfg, 'ue_antenna_spacing', 0.5))
    ch.ue_antenna.rotation = getattr(cfg, 'ue_antenna_rotation', [0, 0, 0])

    ch.ofdm.subcarriers = int(getattr(cfg, 'ofdm_subcarriers', 512))
    ch.ofdm.bandwidth = float(getattr(cfg, 'ofdm_bandwidth', 10e6))
    ch.ofdm.selected_subcarriers = getattr(cfg, 'ofdm_selected_subcarriers', [0])

    ch.doppler = bool(getattr(cfg, 'doppler', False))
    ch.freq_domain = bool(getattr(cfg, 'freq_domain', True))
    ch.num_paths = int(getattr(cfg, 'path_depth', 5))

    tx_sets = getattr(cfg, 'tx_sets', None)
    rx_sets = getattr(cfg, 'rx_sets', None)
    if tx_sets is None or rx_sets is None:
        default = SCENARIO_DEFAULT_SETS.get(scenario, {'tx_sets': None, 'rx_sets': None})
        tx_sets = default['tx_sets']
        rx_sets = default['rx_sets']

    cfg.tx_sets = tx_sets
    cfg.rx_sets = rx_sets

    if tx_sets is None or rx_sets is None:
        logger.info(f"[{scenario}] using DeepMIMO default tx/rx sets")
    else:
        logger.info(f"[{scenario}] using tx_sets={tx_sets}, rx_sets={rx_sets}")

    return cfg, ch


def _scenario_output_path(base_folder, scenario, suffix=None):
    folder = os.path.join(base_folder, scenario)
    os.makedirs(folder, exist_ok=True)
    fname = f"{scenario}_channels.npy" if not suffix else f"{scenario}_channels_{suffix}.npy"
    return folder, os.path.join(folder, fname)


def _generate_one(scenario, cfg, suffix=None, skip_if_exists=False):
    base_folder = getattr(cfg, 'folder_name', '/home/ruihang/dataset/DeepMIMO/')
    _, out_path = _scenario_output_path(base_folder, scenario, suffix=suffix)

    if skip_if_exists and os.path.exists(out_path):
        arr = np.load(out_path, mmap_mode='r')
        logger.info(f"[{scenario}] skipped existing file: {out_path}")
        return {
            'scenario': scenario,
            'path': out_path,
            'shape': tuple(arr.shape),
            'tx_sets': getattr(cfg, 'tx_sets', None),
            'rx_sets': getattr(cfg, 'rx_sets', None),
            'skipped': True,
        }

    cfg, ch_params = setup_channel_parameters(scenario, cfg)

    load_params = {}
    if cfg.tx_sets is not None and cfg.rx_sets is not None:
        load_params = {'tx_sets': cfg.tx_sets, 'rx_sets': cfg.rx_sets}

    logger.info(f"[{scenario}] generating channels")
    dataset = dm.generate(scenario, load_params=load_params, ch_params=ch_params)
    channels = dataset.channels

    np.save(out_path, channels)
    logger.info(f"[{scenario}] saved {out_path}, shape={channels.shape}")

    return {
        'scenario': scenario,
        'path': out_path,
        'shape': tuple(channels.shape),
        'tx_sets': cfg.tx_sets,
        'rx_sets': cfg.rx_sets,
        'skipped': False,
    }


def compute_channels(scenario, cfg, skip_if_exists=False):
    rec = _generate_one(scenario, cfg, suffix=None, skip_if_exists=skip_if_exists)
    return np.load(rec['path'])


def compute_channels_batch(scenario_specs, cfg, skip_if_exists=False, save_manifest=True):
    results = []

    for spec in scenario_specs:
        cfg_i = copy.deepcopy(cfg)

        if isinstance(spec, str):
            scenario = spec
            suffix = None
        elif isinstance(spec, dict):
            scenario = spec['scenario']
            suffix = spec.get('suffix', None)
            if 'tx_sets' in spec:
                cfg_i.tx_sets = spec['tx_sets']
            if 'rx_sets' in spec:
                cfg_i.rx_sets = spec['rx_sets']
        else:
            raise ValueError(f"Unsupported scenario spec: {spec}")

        rec = _generate_one(scenario, cfg_i, suffix=suffix, skip_if_exists=skip_if_exists)
        results.append(rec)

    if save_manifest:
        base_folder = getattr(cfg, 'folder_name', '/home/ruihang/dataset/DeepMIMO/')
        mani_dir = os.path.join(base_folder, '_manifests')
        os.makedirs(mani_dir, exist_ok=True)
        mani_path = os.path.join(mani_dir, 'channel_generation_manifest.json')
        with open(mani_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info(f"manifest saved: {mani_path}")

    return results


if __name__ == '__main__':
    setup_logging('/home/ruihang/DeepMIMO/DeepMIMO/clawbot_codes/log/channel_generation_log.txt')

    cfg = Config()
    cfg.folder_name = getattr(cfg, 'folder_name', '/home/ruihang/dataset/DeepMIMO/')

    scenario_specs = [
        {'scenario': 'boston5g_28', 'tx_sets': [2], 'rx_sets': [1], 'suffix': 'tx2_rx1'},
        {'scenario': 'o1b_28', 'tx_sets': [2], 'rx_sets': [0], 'suffix': 'tx2_rx0'},
        {'scenario': 'i2_28b', 'tx_sets': [1], 'rx_sets': [0], 'suffix': 'tx1_rx0'},
        {'scenario': 'city_3_houston_3p5', 'tx_sets': [3], 'rx_sets': [0], 'suffix': 'tx3_rx0'},
        {'scenario': 'asu_campus_3p5', 'suffix': 'default_sets'},
    ]

    out = compute_channels_batch(scenario_specs, cfg, skip_if_exists=False, save_manifest=True)
    logger.info(f"finished {len(out)} scenarios")
