import numpy as np
import pandas as pd
from typing import Optional

class ArrayFactory:
    """阵列工厂类：负责生成不同几何结构的阵元配置"""

    @staticmethod
    def create_grid_array(n: int, spacing: float, wavelength: float, omega_0: float) -> pd.DataFrame:
        """
        生成矩形/正方形阵列 (Grid)
        
        参数:
            n_side: 每条边上的阵元数量 (总数 = n_side^2)
            spacing: 阵元间距 (中心到中心)
            wavelength: 激光波长
            omega_0: 束腰半径
        """
        n_side = n

        # 生成对称的一维坐标轴
        limit = (n_side - 1) * spacing / 2
        pos = np.linspace(-limit, limit, n_side)
        
        # 生成网格
        X_src, Y_src = np.meshgrid(pos, pos)
        x0 = X_src.flatten()
        y0 = Y_src.flatten()
        
        return ArrayFactory._build_dataframe(x0, y0, wavelength, omega_0)

    @staticmethod
    def create_linear_array(n: int, spacing: float, wavelength: float, omega_0: float) -> pd.DataFrame:
        """
        生成一维线阵 (1D Line)
        """
        n_count = n

        limit = (n_count - 1) * spacing / 2
        x0 = np.linspace(-limit, limit, n_count)
        y0 = np.zeros_like(x0)
        
        return ArrayFactory._build_dataframe(x0, y0, wavelength, omega_0)

    @staticmethod
    def create_circular_array(n: int, spacing: float, wavelength: float, omega_0: float) -> pd.DataFrame:
        """
        生成圆形/环形阵列
        参数:
            n_rings: 环数 (不含中心点)
        """
        x0 = [0.0]
        y0 = [0.0]
        
        n_rings = n

        for r in range(1, n_rings + 1):
            radius = r * spacing
            # 每环阵元数量随半径增加
            n_in_ring = int(2 * np.pi * radius / spacing)
            angles = np.linspace(0, 2 * np.pi, n_in_ring, endpoint=False)
            x0.extend(radius * np.cos(angles))
            y0.extend(radius * np.sin(angles))
            
        return ArrayFactory._build_dataframe(np.array(x0), np.array(y0), wavelength, omega_0)

    @staticmethod
    def create_hexagonal_array(
        n: int,
        spacing: float,
        wavelength: float,
        omega_0: float
    ) -> pd.DataFrame:
        """
        生成蜂窝型/六角阵列

        参数:
            n_rings:
                六角环数
                0 = 只有中心
                1 = 第一圈
                2 = 第二圈...
        """

        x0 = []
        y0 = []

        n_rings = n

        # 六个方向
        directions = np.array([
            [1, 0],
            [0.5, np.sqrt(3)/2],
            [-0.5, np.sqrt(3)/2],
            [-1, 0],
            [-0.5, -np.sqrt(3)/2],
            [0.5, -np.sqrt(3)/2]
        ])

        # 中心点
        x0.append(0.0)
        y0.append(0.0)

        # 逐环生成
        for ring in range(1, n_rings + 1):

            # 起始点
            pos = directions[4] * ring

            for side in range(6):
                for step in range(ring):

                    x0.append(pos[0] * spacing)
                    y0.append(pos[1] * spacing)

                    pos += directions[side]

        return ArrayFactory._build_dataframe(
            np.array(x0),
            np.array(y0),
            wavelength,
            omega_0
        )


    @staticmethod
    def create_from_custom_positions(x0: np.ndarray, y0: np.ndarray, wavelength: float, omega_0: float) -> pd.DataFrame:
        """从自定义坐标生成阵列"""
        return ArrayFactory._build_dataframe(x0, y0, wavelength, omega_0)

    @staticmethod
    def _build_dataframe(x0: np.ndarray, y0: np.ndarray, wavelength: float, omega_0: float) -> pd.DataFrame:
        """统一封装成 DataFrame 的私有辅助方法"""
        n_elements = len(x0)
        return pd.DataFrame({
            'x0': x0,
            'y0': y0,
            'phase': np.zeros(n_elements),  # 初始相位默认为 0
            'wavelength': np.full(n_elements, wavelength),
            'omega_0': np.full(n_elements, omega_0),
            'A': np.ones(n_elements)        # 初始振幅默认为 1
        })

# 为了向下兼容或快速调用，可以提供一个简单的包装函数
def get_array_config(mode: str, **kwargs) -> pd.DataFrame:
    """
    便捷接口
    用法: get_array_config('grid', n=8, spacing=125e-6, wavelength=1.55e-6, omega_0=5e-6)
    """
    if mode == 'grid':
        return ArrayFactory.create_grid_array(
            kwargs['n'], kwargs['spacing'], kwargs['wavelength'], kwargs['omega_0']
        )
    elif mode == '1d':
        return ArrayFactory.create_linear_array(
            kwargs['n'], kwargs['spacing'], kwargs['wavelength'], kwargs['omega_0']
        )
    elif mode == 'circular':
        return ArrayFactory.create_circular_array(
            kwargs['n'], kwargs['spacing'], kwargs['wavelength'], kwargs['omega_0']
        )
    elif mode == 'hexagonal':
        return ArrayFactory.create_hexagonal_array(
            kwargs['n'], kwargs['spacing'], kwargs['wavelength'], kwargs['omega_0']
        )
    else:
        raise ValueError(f"不支持的阵列模式: {mode}")

# Backward compatibility alias
ArrayFactory.create_from_custom_pos = ArrayFactory.create_from_custom_positions