# -*- coding: utf-8 -*-
"""SPGD 仿真公共辅助函数。

提供:
    - make_pib_eval: 构建 PIB 评估闭包（供 SPGD 优化器使用）
    - plot_full_beam_set: 单阶段完整出图（3×2D + 2×1D）
    - analyze_phase_noise: 相位噪声统计 + CSV 输出
"""

import os, logging
import numpy as np
import pandas as pd

from core.propagator import propagate
from visualization.plot_beam_2D import plot_beam_2d_pro
from visualization.plot_beam_1D import plot_beam_1d_pro, plot_beam_1d_pro_mark

LOG = logging.getLogger("simulation")


def make_pib_eval(screen, z_distance, analyzer, I_center, df, buf):
    """创建 PIB 评估闭包（供 SPGD 优化器使用）。

    参数:
        screen:     观察屏对象（含 X, Y 坐标网格）.
        z_distance: 传播距离 (m).
        analyzer:   BeamAnalyzer 实例.
        I_center:   理想中心光束强度分布（用于 PIB 基准）.
        df:         阵列 DataFrame（phase 列在每轮被更新）.
        buf:        (N,) 相位缓冲区 (CPU)，每轮被同步.

    返回:
        eval_func: callable，输入 GPU 相位数组，返回 PIB 指标.
    """
    def eval_func(phases_gpu):
        buf[:] = phases_gpu.get()
        df["phase"] = buf
        E = propagate(screen.X, screen.Y, z_distance, df)
        I = np.abs(E) ** 2
        return float(analyzer.get_pib_metric(I, I_center))
    return eval_func


def plot_full_beam_set(I_norm, res, prefix, save_path, angle_limit, ref_res=None):
    """绘制单阶段的完整光束图集（3 张 2D + 2 张 1D）。

    参数:
        I_norm:      (H, W) 归一化强度.
        res:         分析结果字典（来自 BeamAnalyzer.analyze）.
        prefix:      文件名前缀，如 "00_Before_Deflection".
        save_path:   输出目录.
        angle_limit: 视场半角 (deg).
        ref_res:     参考分析结果（默认 = res）.
    """
    plot_beam_2d_pro(I_norm, res, angle_limit, f"{prefix}_NoMark",
                     save_path, show_bucket=False, show_main_lobe=False)
    plot_beam_2d_pro(I_norm, res, angle_limit, f"{prefix}_MainLobe",
                     save_path, show_bucket=False, show_main_lobe=True)
    plot_beam_2d_pro(I_norm, res, angle_limit, f"{prefix}_bucket",
                     save_path, show_bucket=True, show_main_lobe=False)

    plot_beam_1d_pro(I_norm, angle_limit, ref_res or res, prefix, save_path)
    plot_beam_1d_pro_mark(I_norm, angle_limit, ref_res or res, prefix, save_path)


def analyze_phase_noise(base_df, distorted_df, phase_std_rad, save_path):
    """计算相位噪声统计并保存为 CSV。

    参数:
        base_df:      无噪声基准 DataFrame.
        distorted_df: 加噪后 DataFrame.
        phase_std_rad: 设定的噪声标准差 (rad).
        save_path:    输出目录.
    """
    phase_error = distorted_df['phase'].values - base_df['phase'].values

    stats = {
        'phase_std_set_rad': phase_std_rad,
        'phase_std_set_deg': np.rad2deg(phase_std_rad),
        'error_mean_rad': float(phase_error.mean()),
        'error_std_rad': float(phase_error.std(ddof=1)),
        'error_rms_rad': float(np.sqrt(np.mean(phase_error**2))),
        'error_max_rad': float(phase_error.max()),
        'error_min_rad': float(phase_error.min()),
    }

    pd.DataFrame([stats]).to_csv(os.path.join(save_path, "phase_noise_statistics.csv"), index=False)

    LOG.debug("Phase noise: sigma_set=%.1f deg, actual_std=%.4f rad, rms=%.4f rad",
              stats['phase_std_set_deg'], stats['error_std_rad'], stats['error_rms_rad'])
