# -*- coding: utf-8 -*-
"""动态噪声 SPGD 相位优化仿真（每轮注入高斯相位抖动）。"""

from optimizers.spgd_with_noise import DynamicNoiseOptimizer
from simulations.pipeline import SPGDPipeline


def run_spgd_noise_simulation(cfg):
    """运行带动态高斯噪声的 SPGD 优化仿真。

    参数:
        cfg: Config 实例（需设置 dynamic_noise_std 和 dynamic_noise_interval）.
    """
    pipeline = SPGDPipeline(cfg, output_subdir="spgd_with_noise")
    pipeline.stage0_ideal_beam()
    pipeline.stage1_add_noise()
    optimizer = DynamicNoiseOptimizer(n_elements=len(pipeline.base_df), config=cfg)
    pipeline.stage2_optimize(optimizer,
                             stage_title="Dynamic Noise Optimization",
                             history_filename="dynamic_noise_optimization_history.pkl")
    res_opt = pipeline.stage3_compare_optimized()
    if cfg.scan_x != 0 or cfg.scan_y != 0:
        pipeline.stage4_steer(res_opt)
    return pipeline.finish()