# -*- coding: utf-8 -*-
"""光束偏转控制 —— 计算并应用线性相位梯度实现光束扫描。

原理:
    在远场中，阵元相位线性梯度 Δφ = -k·(x·sinθx + y·sinθy)
    会将主瓣偏转至 (θx, θy) 方向。
"""

import numpy as np
import pandas as pd


class BeamSteerer:
    """光束偏转控制器。"""

    @staticmethod
    def calculate_steering_phases(source_df: pd.DataFrame,
                                  theta_x_deg: float,
                                  theta_y_deg: float) -> np.ndarray:
        """计算偏转至 (θx, θy) 所需的各阵元补偿相位。

        参数:
            source_df:   阵列 DataFrame，需包含列 ['x0','y0','wavelength'].
            theta_x_deg: X 方向偏转角 (deg).
            theta_y_deg: Y 方向偏转角 (deg).

        返回:
            (N,) 相位数组 (rad)，已归一化至 [0, 2π).
        """
        tx = np.deg2rad(-theta_x_deg)
        ty = np.deg2rad(-theta_y_deg)

        x0 = source_df['x0'].values
        y0 = source_df['y0'].values
        wavelength = source_df['wavelength'].iloc[0]
        k = 2 * np.pi / wavelength

        steering_phases = -k * (x0 * np.sin(tx) + y0 * np.sin(ty))
        return np.mod(steering_phases, 2 * np.pi)

    @staticmethod
    def apply_steering(source_df: pd.DataFrame,
                       theta_x_deg: float,
                       theta_y_deg: float) -> pd.DataFrame:
        """一键应用偏转相位到 DataFrame。

        参数:
            source_df:   阵列 DataFrame.
            theta_x_deg: X 偏转角 (deg).
            theta_y_deg: Y 偏转角 (deg).

        返回:
            新 DataFrame（相位已叠加偏转相位）。
        """
        df = source_df.copy()
        phases = BeamSteerer.calculate_steering_phases(df, theta_x_deg, theta_y_deg)
        df['phase'] = df['phase'] + phases
        return df


# 向后兼容别名
calc_steering_phases = BeamSteerer.calculate_steering_phases