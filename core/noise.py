import numpy as np
import pandas as pd
from scipy.stats import truncnorm
from typing import Tuple, Optional, Any

class NoiseGenerator:
    """噪声生成类：为阵列引入相位、振幅和波长方向的误差"""

    @staticmethod
    def add_phase_noise(source_df: pd.DataFrame, 
                        std: float = 0.5, 
                        noise_range: Tuple[float, float] = (-np.pi, np.pi),
                        seed: Optional[int] = None) -> pd.DataFrame:
        df = source_df.copy()
        # 调用生成器并确保结果是数组
        noise = NoiseGenerator._generate_truncated_normal(
            size=len(df), std=std, bounds=noise_range, seed=seed
        )
        df['phase'] = df['phase'].values + noise
        return df

    @staticmethod
    def add_amplitude_noise(source_df: pd.DataFrame, 
                             relative_std: float = 0.05, 
                             seed: Optional[int] = None) -> pd.DataFrame:
        df = source_df.copy()
        if seed is not None: np.random.seed(seed)
        
        # 生成相对于标准差的起伏系数
        factor = NoiseGenerator._generate_truncated_normal(
            size=len(df), std=relative_std, bounds=(-0.5, 0.5), seed=seed
        )
        df['A'] = np.asarray(df['A'].values) * (1 + factor)
        return df

    @staticmethod
    def add_wavelength_jitter(source_df: pd.DataFrame, 
                               std_nm: float = 0.1, 
                               seed: Optional[int] = None) -> pd.DataFrame:
        df = source_df.copy()
        if seed is not None: np.random.seed(seed)
        
        std_m = std_nm * 1e-9 
        noise = np.random.normal(0, std_m, size=len(df))
        df['wavelength'] = np.asarray(df['wavelength'].values) + noise
        return df

    @staticmethod
    def _generate_truncated_normal(size: int, std: float, 
                                   bounds: Tuple[float, float], 
                                   seed: Optional[int] = None) -> np.ndarray:
        """
        通用的截断高斯随机数生成工具
        """
        if seed is not None: np.random.seed(seed)
        
        low, high = bounds
        alpha = (low - 0) / std
        beta = (high - 0) / std
        
        # 核心修复：使用 np.asarray 确保返回类型始终为 np.ndarray
        rvs_data = truncnorm.rvs(alpha, beta, loc=0, scale=std, size=size)
        return np.asarray(rvs_data)

def apply_system_noise(source_df: pd.DataFrame, 
                       phase_std: float = 1.0, 
                       amp_std: float = 0.0,
                       seed: int = 42) -> pd.DataFrame:
    df = NoiseGenerator.add_phase_noise(source_df, std=phase_std, seed=seed)
    if amp_std > 0:
        df = NoiseGenerator.add_amplitude_noise(df, relative_std=amp_std, seed=seed)
    return df