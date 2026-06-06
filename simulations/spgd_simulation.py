# -*- coding: utf-8 -*-
"""静态 SPGD 相位优化仿真（无动态噪声）。"""

from optimizers.spgd import SPGD
from simulations.pipeline import SPGDPipeline


def run_spgd_simulation(cfg):
    """运行标准 SPGD 优化仿真（Stage 0~4）。

    参数:
        cfg: Config 实例.
    """
    pipeline = SPGDPipeline(cfg, output_subdir="spgd")
    pipeline.stage0_ideal_beam()
    pipeline.stage1_add_noise()
    optimizer = SPGD(n_elements=len(pipeline.base_df), config=cfg)
    pipeline.stage2_optimize(optimizer, stage_title="SPGD Phase Optimization")
    res_opt = pipeline.stage3_compare_optimized()
    if cfg.scan_x != 0 or cfg.scan_y != 0:
        pipeline.stage4_steer(res_opt)
    return pipeline.finish()