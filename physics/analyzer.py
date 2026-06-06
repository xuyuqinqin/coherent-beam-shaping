# -*- coding: utf-8 -*-
"""光束质量分析器 —— 像素级指标 → 物理指标转换。

提供:
    - BeamAnalyzer: 封装 Strehl Ratio, PIB, FWHM, 质心等指标的计算。
"""

import numpy as np
from typing import Dict, Any, Tuple
from .metrics import (
    calculate_strehl_ratio,
    calculate_bucket,
    calculate_power_in_bucket,
    calculate_fwhm,
)


class BeamAnalyzer:
    """光束质量分析器：将像素指标转换为物理指标（角度单位）。"""

    def __init__(self, angle_limit: float, n_pts: int):
        """初始化分析器。

        参数:
            angle_limit: 观察屏半视场角 (deg).
            n_pts:       观察屏采样点数.
        """
        self.angle_limit = angle_limit
        self.n_pts = n_pts
        self.deg_per_px = (2.0 * angle_limit) / (n_pts - 1)

    def analyze(self, I: np.ndarray, I_ideal: np.ndarray) -> Dict[str, Any]:
        """全面分析当前光束质量。

        参数:
            I:       当前光束强度分布 (H, W).
            I_ideal: 理想参考光束强度分布 (H, W).

        返回字典字段:
            sr:               Strehl Ratio (峰值比).
            bucket_radius_deg: 包围圆半径 (deg).
            pib_ratio:        桶中功率比 (以理想光束桶为基准).
            fwhm_deg:         半高全宽 (deg).
            center_deg:       质心位置 (theta_x, theta_y) (deg).
            raw_pixels:       像素级原始指标（供绘图使用）。
        """
        # 1. 参考光束特征（作为桶定义基准）
        ref_bucket_px, ref_center_px = calculate_bucket(I_ideal)
        pib_ideal = calculate_power_in_bucket(I_ideal, ref_bucket_px, ref_center_px)

        # 2. 当前光束原始指标（像素单位）
        sr = calculate_strehl_ratio(I, I_ideal)
        bucket_px, center_px = calculate_bucket(I)
        pib_actual = calculate_power_in_bucket(I, ref_bucket_px, ref_center_px)
        fwhm_px = calculate_fwhm(I)

        # 3. 像素 → 角度单位转换
        bucket_deg = bucket_px * self.deg_per_px
        fwhm_deg = fwhm_px * self.deg_per_px
        cx_deg = -self.angle_limit + center_px[0] * self.deg_per_px
        cy_deg = -self.angle_limit + center_px[1] * self.deg_per_px

        return {
            'sr': float(sr),
            'bucket_radius_deg': float(bucket_deg),
            'pib_ratio': float(pib_actual / pib_ideal) if pib_ideal > 0 else 0.0,
            'fwhm_deg': float(fwhm_deg),
            'center_deg': (float(cx_deg), float(cy_deg)),
            'raw_pixels': {
                'bucket_radius': bucket_px,
                'center': center_px,
                'ref_bucket_radius': ref_bucket_px,
                'ref_center': ref_center_px,
            },
        }

    def get_pib_metric(self, I: np.ndarray, I_ideal: np.ndarray) -> float:
        """轻量级 PIB 评估接口（专为 SPGD 优化迭代设计）。

        参数:
            I:       当前强度分布.
            I_ideal: 理想参考强度分布.

        返回:
            PIB 比值 (0~1)。
        """
        if not hasattr(self, '_ref_bucket_px'):
            self._ref_bucket_px, self._ref_center_px = calculate_bucket(I_ideal)
            self._pib_ideal = calculate_power_in_bucket(I_ideal, self._ref_bucket_px, self._ref_center_px)
        pib_actual = calculate_power_in_bucket(I, self._ref_bucket_px, self._ref_center_px)
        return float(pib_actual / self._pib_ideal) if self._pib_ideal > 0 else 0.0