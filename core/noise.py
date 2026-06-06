# -*- coding: utf-8 -*-
"""系统噪声注入模块 —— 为阵列引入相位 / 振幅 / 波长误差。

提供:
    - NoiseGenerator: 截断高斯噪声生成器（类方法）
    - apply_system_noise: 高层便捷接口（相位 + 可选振幅噪声）
"""

import numpy as np
import pandas as pd
from scipy.stats import truncnorm
from typing import Tuple, Optional, Any


class NoiseGenerator:
    """噪声生成器：为阵列引入相位、振幅和波长方向的误差。"""

    @staticmethod
    def add_phase_noise(source_df: pd.DataFrame,
                        std: float = 0.5,
                        noise_range: Tuple[float, float] = (-np.pi, np.pi),
                        seed: Optional[int] = None) -> pd.DataFrame:
        """向 source_df 的 'phase' 列添加截断高斯噪声。

        参数:
            source_df:   原始阵列 DataFrame.
            std:         噪声标准差 (rad).
            noise_range: 噪声截断范围 (rad)，默认 [-π, π].
            seed:        随机种子（可复现）.

        返回:
            新 DataFrame（不修改原数据）。
        """
        df = source_df.copy()
        noise = NoiseGenerator._generate_truncated_normal(
            size=len(df), std=std, bounds=noise_range, seed=seed)
        df['phase'] = df['phase'].values + noise
        return df

    @staticmethod
    def add_amplitude_noise(source_df: pd.DataFrame,
                            relative_std: float = 0.05,
                            seed: Optional[int] = None) -> pd.DataFrame:
        """向 source_df 的 'A' 列添加相对振幅噪声。

        参数:
            source_df:    原始阵列 DataFrame.
            relative_std: 振幅起伏相对标准差（如 0.05 = 5%）.
            seed:         随机种子.

        返回:
            新 DataFrame.
        """
        df = source_df.copy()
        if seed is not None:
            np.random.seed(seed)
        factor = NoiseGenerator._generate_truncated_normal(
            size=len(df), std=relative_std, bounds=(-0.5, 0.5), seed=seed)
        df['A'] = np.asarray(df['A'].values) * (1 + factor)
        return df

    @staticmethod
    def add_wavelength_jitter(source_df: pd.DataFrame,
                              std_nm: float = 0.1,
                              seed: Optional[int] = None) -> pd.DataFrame:
        """向 source_df 的 'wavelength' 列添加波长抖动。

        参数:
            source_df: 原始阵列 DataFrame.
            std_nm:    波长抖动标准差 (nm).
            seed:      随机种子.

        返回:
            新 DataFrame.
        """
        df = source_df.copy()
        if seed is not None:
            np.random.seed(seed)
        std_m = std_nm * 1e-9
        noise = np.random.normal(0, std_m, size=len(df))
        df['wavelength'] = np.asarray(df['wavelength'].values) + noise
        return df

    @staticmethod
    def _generate_truncated_normal(size: int, std: float,
                                   bounds: Tuple[float, float],
                                   seed: Optional[int] = None) -> np.ndarray:
        """内部工具：生成截断正态分布随机数。

        参数:
            size:   样本数.
            std:    标准差.
            bounds: (low, high) 截断边界.
            seed:   随机种子.

        返回:
            (size,) np.ndarray.
        """
        if seed is not None:
            np.random.seed(seed)

        low, high = bounds
        alpha = (low - 0) / std
        beta = (high - 0) / std
        rvs_data = truncnorm.rvs(alpha, beta, loc=0, scale=std, size=size)
        return np.asarray(rvs_data)


def apply_system_noise(source_df: pd.DataFrame,
                       phase_std: float = 1.0,
                       amp_std: float = 0.0,
                       seed: int = 42) -> pd.DataFrame:
    """高层便捷接口：一次调用完成相位（+ 可选振幅）噪声注入。

    参数:
        source_df: 原始阵列 DataFrame.
        phase_std: 相位噪声标准差 (rad).
        amp_std:   振幅噪声相对标准差（0 = 不添加振幅噪声）.
        seed:      随机种子.

    返回:
        新 DataFrame（含噪声）。
    """
    df = NoiseGenerator.add_phase_noise(source_df, std=phase_std, seed=seed)
    if amp_std > 0:
        df = NoiseGenerator.add_amplitude_noise(df, relative_std=amp_std, seed=seed)
    return df