# -*- coding: utf-8 -*-
"""阵列工厂 —— 生成不同几何结构的阵元配置 DataFrame。

支持的阵列模式:
    - grid:      矩形网格 (n x n)
    - 1d:        一维线阵 (n 个阵元)
    - circular:  环形阵列 (n 环)
    - hexagonal: 六角密排阵列 (n 环)

输出 DataFrame 列:
    ['x0', 'y0', 'phase', 'wavelength', 'omega_0', 'A']
"""

import numpy as np
import pandas as pd
from typing import Optional


class ArrayFactory:
    """阵列工厂类：负责生成不同几何结构的阵元配置。"""

    @staticmethod
    def create_grid_array(n: int, spacing: float, wavelength: float, omega_0: float) -> pd.DataFrame:
        """生成矩形 / 正方形网格阵列 (n x n 阵元)。

        参数:
            n:          每边阵元数（总数为 n^2）.
            spacing:    阵元中心间距 (m).
            wavelength: 激光波长 (m).
            omega_0:    束腰半径 (m).

        返回:
            DataFrame, 包含 n^2 个阵元的配置。
        """
        n_side = n
        limit = (n_side - 1) * spacing / 2
        pos = np.linspace(-limit, limit, n_side)
        X_src, Y_src = np.meshgrid(pos, pos)
        x0 = X_src.flatten()
        y0 = Y_src.flatten()
        return ArrayFactory._build_dataframe(x0, y0, wavelength, omega_0)

    @staticmethod
    def create_linear_array(n: int, spacing: float, wavelength: float, omega_0: float) -> pd.DataFrame:
        """生成一维线阵（沿 x 轴排列）。

        参数同 create_grid_array.
        """
        limit = (n - 1) * spacing / 2
        x0 = np.linspace(-limit, limit, n)
        y0 = np.zeros_like(x0)
        return ArrayFactory._build_dataframe(x0, y0, wavelength, omega_0)

    @staticmethod
    def create_circular_array(n: int, spacing: float, wavelength: float, omega_0: float) -> pd.DataFrame:
        """生成环形阵列（n 环，含中心点）。

        参数同 create_grid_array.
        """
        x0 = [0.0]
        y0 = [0.0]

        for r in range(1, n + 1):
            radius = r * spacing
            n_in_ring = int(2 * np.pi * radius / spacing)
            angles = np.linspace(0, 2 * np.pi, n_in_ring, endpoint=False)
            x0.extend(radius * np.cos(angles))
            y0.extend(radius * np.sin(angles))

        return ArrayFactory._build_dataframe(np.array(x0), np.array(y0), wavelength, omega_0)

    @staticmethod
    def create_hexagonal_array(n: int, spacing: float, wavelength: float, omega_0: float) -> pd.DataFrame:
        """生成六角密排阵列（n 环，含中心点）。

        参数同 create_grid_array.
        """
        x0 = [0.0]
        y0 = [0.0]

        directions = np.array([
            [1, 0], [0.5, np.sqrt(3) / 2], [-0.5, np.sqrt(3) / 2],
            [-1, 0], [-0.5, -np.sqrt(3) / 2], [0.5, -np.sqrt(3) / 2],
        ])

        for ring in range(1, n + 1):
            pos = directions[4] * ring
            for side in range(6):
                for _ in range(ring):
                    x0.append(pos[0] * spacing)
                    y0.append(pos[1] * spacing)
                    pos += directions[side]

        return ArrayFactory._build_dataframe(np.array(x0), np.array(y0), wavelength, omega_0)

    @staticmethod
    def create_from_custom_positions(x0: np.ndarray, y0: np.ndarray, wavelength: float, omega_0: float) -> pd.DataFrame:
        """从自定义坐标生成阵列配置。

        参数:
            x0, y0: (N,) 阵元中心坐标 (m).
            wavelength, omega_0: 同 create_grid_array.
        """
        return ArrayFactory._build_dataframe(x0, y0, wavelength, omega_0)

    @staticmethod
    def _build_dataframe(x0: np.ndarray, y0: np.ndarray, wavelength: float, omega_0: float) -> pd.DataFrame:
        """内部辅助：统一封装为 DataFrame。

        参数:
            x0, y0: (N,) 坐标数组.

        返回:
            DataFrame，列 = ['x0','y0','phase','wavelength','omega_0','A']，
            相位初始化为 0，振幅初始化为 1。
        """
        n_elements = len(x0)
        return pd.DataFrame({
            'x0': x0,
            'y0': y0,
            'phase': np.zeros(n_elements),
            'wavelength': np.full(n_elements, wavelength),
            'omega_0': np.full(n_elements, omega_0),
            'A': np.ones(n_elements),
        })


# 向后兼容别名
ArrayFactory.create_from_custom_pos = ArrayFactory.create_from_custom_positions


def get_array_config(mode: str, **kwargs) -> pd.DataFrame:
    """便捷接口：按模式字符串获取阵列配置。

    用法:
        get_array_config('grid', n=8, spacing=125e-6, wavelength=1.55e-6, omega_0=5e-6)

    参数:
        mode: 'grid' | '1d' | 'circular' | 'hexagonal'.
        **kwargs: 传递给对应 create_* 方法的参数.

    返回:
        DataFrame 阵列配置。
    """
    if mode == 'grid':
        return ArrayFactory.create_grid_array(kwargs['n'], kwargs['spacing'], kwargs['wavelength'], kwargs['omega_0'])
    elif mode == '1d':
        return ArrayFactory.create_linear_array(kwargs['n'], kwargs['spacing'], kwargs['wavelength'], kwargs['omega_0'])
    elif mode == 'circular':
        return ArrayFactory.create_circular_array(kwargs['n'], kwargs['spacing'], kwargs['wavelength'], kwargs['omega_0'])
    elif mode == 'hexagonal':
        return ArrayFactory.create_hexagonal_array(kwargs['n'], kwargs['spacing'], kwargs['wavelength'], kwargs['omega_0'])
    else:
        raise ValueError(f"不支持的阵列模式: {mode}")