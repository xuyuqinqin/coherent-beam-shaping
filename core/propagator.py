# -*- coding: utf-8 -*-
"""统一远场传播接口 —— 自动选择 CPU / GPU 后端。

使用方式:
    from core.propagator import propagate
    E = propagate(X, Y, z, source_df)                              # 使用全局默认精度
    E = propagate(X, Y, z, source_df, use_float64=True)            # 强制 float64

后端选择规则:
    - 检测到 cupy → 调用 coherent_synthesis_gpu
    - 未检测到 cupy → 回退 coherent_synthesis_vectorized_cpu (float64)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from core.models import coherent_synthesis_gpu, coherent_synthesis_vectorized_cpu

_GPU_AVAILABLE = None


def _has_gpu():
    """惰性检测 GPU 可用性（仅检测一次）."""
    global _GPU_AVAILABLE
    if _GPU_AVAILABLE is None:
        try:
            import cupy
            _GPU_AVAILABLE = True
        except ImportError:
            _GPU_AVAILABLE = False
    return _GPU_AVAILABLE


def propagate(X_screen, Y_screen, z, source_df, *,
              batch_size=None, use_float64: bool = None):
    """远场相干合成传播（自动后端选择）。

    参数:
        X_screen, Y_screen: (H, W) 观察屏物理坐标网格 (m).
        z:                  传播距离 (m).
        source_df:          DataFrame, 列 ['x0','y0','phase','wavelength','omega_0','A'].
        batch_size:         GPU 分批大小, None = 全量（快但费显存）.
        use_float64:        True -> float64/complex128 + kz;
                            False -> float32/complex64 + 无 kz;
                            None -> 从 config.default_cfg.float_precision 读取.

    返回:
        (H, W) 合成复振幅 (CPU).
    """
    # 解析精度参数
    if use_float64 is None:
        from config import default_cfg
        use_float64 = (default_cfg.float_precision == "float64")

    if _has_gpu():
        return coherent_synthesis_gpu(
            X_screen, Y_screen, z, source_df,
            batch_size=batch_size, use_float64=use_float64)
    return coherent_synthesis_vectorized_cpu(X_screen, Y_screen, z, source_df)
