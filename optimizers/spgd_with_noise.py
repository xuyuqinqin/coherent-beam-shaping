# -*- coding: utf-8 -*-
"""SPGD 动态噪声优化器 —— 在优化过程中按间隔注入高斯相位抖动。

用于研究 SPGD 算法在动态噪声环境下的控制带宽瓶颈。
"""

import numpy as np
import cupy as cp

from optimizers.spgd import SPGD


class DynamicNoiseOptimizer(SPGD):
    """带动态高斯噪声注入的 SPGD 优化器。

    配置参数 (Config 字段):
        dynamic_noise_std:      高斯噪声标准差 (rad)，默认 0.03.
        dynamic_noise_interval: 噪声注入间隔（每 N 轮注入一次），默认 1.

    行为:
        - 第 0 轮不注入噪声（保证起始段与静态 SPGD 完全一致）。
        - 之后每 noise_interval 轮注入一次 N(0, std) 噪声。

    构造函数参数优先级高于 Config 字段.
    """

    def __init__(self, n_elements: int, config,
                 noise_interval: int = None,
                 noise_std: float = None):
        """初始化动态噪声优化器。

        参数:
            n_elements:    阵元数量.
            config:        Config 实例.
            noise_interval: 噪声注入间隔，None 则从 config.dynamic_noise_interval 读取.
            noise_std:      噪声标准差 (rad)，None 则从 config.dynamic_noise_std 读取.
        """
        super().__init__(n_elements, config)
        self.history["gaussian_noise_history"] = []

        self._noise_interval = (noise_interval
                                if noise_interval is not None
                                else getattr(config, "dynamic_noise_interval", 1))
        self._noise_std = (noise_std
                           if noise_std is not None
                           else getattr(config, "dynamic_noise_std", 0.03))

    def _post_iteration_hook(self, curr_phases: cp.ndarray, iteration: int = 0):
        """按间隔注入高斯相位噪声。

        参数:
            curr_phases: 当前相位 (GPU, 原地修改).
            iteration:   当前迭代轮次 (0-based).
        """
        if iteration == 0 or iteration % self._noise_interval != 0:
            return

        noise = cp.asarray(
            np.random.normal(0, self._noise_std, size=self.n_elements),
            dtype=curr_phases.dtype,
        )
        curr_phases += noise
        self.history["gaussian_noise_history"].append(cp.asnumpy(noise.copy()))
