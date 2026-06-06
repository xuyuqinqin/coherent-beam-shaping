# -*- coding: utf-8 -*-
"""观察屏坐标系统 —— 远场衍射仿真的空间坐标系。

提供:
    - Screen: 不可变数据类，封装物理坐标 (X,Y) 和角度坐标 (THETA_X,THETA_Y).
    - generate_screen_coordinates: 旧版兼容包装.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Screen:
    """远场观察屏（不可变数据类）。

    属性:
        X, Y:            (N_pts, N_pts) 物理坐标网格 (m).
        theta_x, theta_y: (N_pts,)      一维角度轴 (deg).
        THETA_X, THETA_Y: (N_pts, N_pts) 二维角度网格 (deg).
    """
    X: np.ndarray
    Y: np.ndarray
    theta_x: np.ndarray
    theta_y: np.ndarray
    THETA_X: np.ndarray
    THETA_Y: np.ndarray

    @classmethod
    def symmetric(cls, angle_limit: float, n_pts: int, z_distance: float):
        """创建关于原点对称的观察屏。

        参数:
            angle_limit: 半视场角 (deg)，屏幕覆盖 [-angle_limit, angle_limit].
            n_pts:       单边采样点数（总像素 = n_pts x n_pts）.
            z_distance:  传播距离 (m).

        返回:
            Screen 实例。
        """
        theta_x = np.linspace(-angle_limit, angle_limit, n_pts)
        theta_y = np.linspace(-angle_limit, angle_limit, n_pts)
        THETA_X, THETA_Y = np.meshgrid(theta_x, theta_y)
        X = z_distance * np.tan(np.deg2rad(THETA_X))
        Y = z_distance * np.tan(np.deg2rad(THETA_Y))
        return cls(X=X, Y=Y, theta_x=theta_x, theta_y=theta_y,
                   THETA_X=THETA_X, THETA_Y=THETA_Y)


def generate_screen_coordinates(angle_limit: float, n_pts: int, z_distance: float):
    """旧版兼容包装，推荐直接使用 Screen.symmetric()。

    返回:
        (X_screen, Y_screen, theta_axis, THETA_X, THETA_Y)
    """
    s = Screen.symmetric(angle_limit, n_pts, z_distance)
    return s.X, s.Y, s.theta_x, s.THETA_X, s.THETA_Y