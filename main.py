# -*- coding: utf-8 -*-
"""主入口 —— 控制带宽实验批量运行。

运行方式:
    python main.py

实验设计:
    - 2 波长 (1.064 μm, 1.55 μm) × 5 种子
    - 4 噪声间隔 (10, 50, 100, 500) 每种子
    - 共 40 次独立仿真, 每次 2000 轮 SPGD 迭代
    - 输出至 simulation_results/bandwidth/
"""

from simulations.bandwidth_experiment import run_bandwidth_experiment
from config import Config

if __name__ == "__main__":
    cfg = Config()
    SEEDS = [2003, 12, 6, 2005, 5, 21, 42, 2026, 2022, 650]
    INTERVALS = [1, 5, 10, 20, 50, 100]
    WAVELENGTHS = [1.064e-6, 1.55e-6]

    for wl in WAVELENGTHS:
        for seed in SEEDS:
            cfg.reset()
            cfg.N_pts = 512
            cfg.target_metric = 1
            cfg.wavelength = wl
            cfg.seed = seed
            cfg.dynamic_noise_std = 0.1
            run_bandwidth_experiment(cfg, INTERVALS)