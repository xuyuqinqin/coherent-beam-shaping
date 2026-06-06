# -*- coding: utf-8 -*-
"""控制带宽实验 —— 在不同动态噪声间隔下运行 SPGD，分析收敛性能。

每组实验:
    1. 共享相同的初始相位状态（保证可复现）
    2. 按不同 dynamic_noise_interval 注入高斯噪声 (std = dynamic_noise_std)
    3. 输出每个 interval 的收敛曲线 pkl 和对比图

科学问题:
    噪声注入间隔越短，SPGD 校正带宽越不足以跟踪相位变化 → 残余 PIB 损失越大。
"""

import os, time, pickle, logging
import numpy as np

from simulations.pipeline import SPGDPipeline
from simulations.spgd_helpers import make_pib_eval
from visualization.plot_convergence_trend import plot_convergence_trend

LOG = logging.getLogger("simulation")


def run_bandwidth_experiment(cfg, intervals):
    """运行控制带宽实验。

    参数:
        cfg:       Config 实例（需设置 seed / wavelength / dynamic_noise_std 等）.
        intervals: 噪声注入间隔列表，如 [10, 50, 100, 500].

    输出:
        每个 interval 的 dynamic_history.pkl 和收敛趋势图.
    """
    from optimizers.spgd_with_noise import DynamicNoiseOptimizer

    t_start = time.time()

    # ---- 共享初始化（Stage 0+1 只跑一次） ----
    pipeline = SPGDPipeline(cfg, output_subdir="bandwidth")
    state = pipeline.prepare_shared_state()

    save_dir    = state["save_path"]
    screen      = state["screen"]
    analyzer    = state["analyzer"]
    I_center    = state["I_center"]
    noisy_df    = state["noisy_df"]
    init_phases = state["initial_phases"]
    base_df     = state["base_df"]
    z_dist      = state["z_distance"]

    n_elements = len(base_df)
    n_intervals = len(intervals)

    LOG.info("Bandwidth | seed=%d, N=%d, lambda=%.2fu, noise_std=%.3f, intervals=%s",
             cfg.seed, cfg.n, cfg.wavelength * 1e6, cfg.dynamic_noise_std, intervals)

    # ---- 各 interval 动态噪声优化 ----
    results = {}
    for iv in intervals:
        t_iv = time.time()
        LOG.info("  interval=%d ...", iv)

        df = noisy_df.copy()
        buf = init_phases.copy()

        opt = DynamicNoiseOptimizer(
            n_elements, cfg,
            noise_interval=iv,
            noise_std=cfg.dynamic_noise_std,
        )

        _, dhist = opt.optimize(
            init_phases.copy(),
            make_pib_eval(screen, z_dist, analyzer, I_center, df, buf),
        )

        iv_dir = cfg.create_output_dir("bandwidth", interval=iv)
        cfg.save(iv_dir)
        with open(os.path.join(iv_dir, "dynamic_history.pkl"), "wb") as f:
            pickle.dump(dhist, f)
        plot_convergence_trend(dhist, cfg.target_metric, iv_dir, "Convergence_Dynamic")

        dbest = np.array(dhist["best_metrics"])
        results[iv] = dbest[-1]
        LOG.info("    done in %.1fs", time.time() - t_iv)
        LOG.debug("  interval=%d → final PIB = %.6f", iv, dbest[-1])

    # ---- 汇总 ----
    elapsed = time.time() - t_start
    LOG.info("Bandwidth done | seed=%d | %.1fs", cfg.seed, elapsed)
    parts = []
    for iv in intervals:
        if iv in results:
            parts.append(f"int={iv}:{results[iv]:.4f}")
    LOG.info("  PIB: %s", " | ".join(parts))
    LOG.debug("Results saved to: %s", save_dir)
