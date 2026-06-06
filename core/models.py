# -*- coding: utf-8 -*-
"""高斯光束相干合成计算引擎（CPU / GPU 双后端）。

本模块提供远场衍射传播的核心数值计算：
- 高斯光束基元（标量衍射近似）
- CPU 逐元循环 + 矢量化两种实现
- GPU (CuPy) 矢量化实现（默认 float32，可选 float64）
- 统一的高层合成接口 coherent_synthesis_gpu / _cpu

精度说明:
    float32 模式（默认）: 丢弃 k*z 共模相位（所有阵元同波长时不影响 |E|^2），速度快。
    float64 模式:         保留完整 k*z 相位项，数值精度更高，适用于验证场景。
"""

import numpy as np
import cupy as cp
from typing import Union, Optional


# ============================================================================
# 工具函数
# ============================================================================

def get_array_module(x):
    """自动判断数组所在后端（numpy 或 cupy）。

    参数:
        x: 任意 numpy / cupy 数组。

    返回:
        对应的数组模块 (numpy 或 cupy)。
    """
    return cp.get_array_module(x)


# ============================================================================
# CPU 逐元循环实现（教学 / 小规模验证用）
# ============================================================================

def calculate_gaussian_beam_cpu(x, y, z, omega_0, wavelength, A=1.0, x0=0, y0=0, phase=0):
    """单阵元高斯光束远场复振幅（CPU 标量版本）。

    参数:
        x, y:       (H, W) 观察屏物理坐标 (m).
        z:          传播距离 (m).
        omega_0:    束腰半径 (m).
        wavelength: 激光波长 (m).
        A:          初始复振幅（默认 1.0）.
        x0, y0:     阵元中心坐标 (m).
        phase:      阵元初始相位 (rad).

    返回:
        (H, W) 复振幅分布，dtype=complex128.
    """
    k = 2 * np.pi / wavelength
    z_R = np.pi * omega_0**2 / wavelength

    omega_z = omega_0 * np.sqrt(1 + (z / z_R)**2)
    inv_R_z = z / (z**2 + z_R**2) if z != 0 else 0
    gouy_phase = np.arctan(z / z_R)

    r_squared = (x - x0)**2 + (y - y0)**2

    amplitude = A * (omega_0 / omega_z) * np.exp(-r_squared / omega_z**2)
    phase_part = k * z + (k * r_squared * inv_R_z / 2) - gouy_phase + phase

    return amplitude * np.exp(1j * phase_part)


def coherent_synthesis_cpu(x, y, z, source_df):
    """CPU 逐元循环相干合成（教学 / 验证用，生产环境请用矢量化版本）。

    参数:
        x, y:       (H, W) 观察屏物理坐标 (m).
        z:          传播距离 (m).
        source_df:  DataFrame, 包含列 ['omega_0','wavelength','A','x0','y0','phase'].

    返回:
        (H, W) 总合成复振幅，dtype=complex128.
    """
    omega_0s = source_df['omega_0'].values
    lams = source_df['wavelength'].values
    As = source_df['A'].values.astype(np.complex128)
    x0s = source_df['x0'].values
    y0s = source_df['y0'].values
    phases = source_df['phase'].values

    H, W = x.shape
    total_field = np.zeros((H, W), dtype=np.complex128)

    for omega_0, lam, A, x0, y0, phase in zip(omega_0s, lams, As, x0s, y0s, phases):
        total_field += calculate_gaussian_beam_cpu(x, y, z, omega_0, lam, A, x0, y0, phase)

    return total_field


# ============================================================================
# CPU 矢量化实现（生产环境 / GPU 不可用时的回退）
# ============================================================================

def calculate_gaussian_beam_vectorized_cpu(x, y, z, omega_0s, lams, As, x0s, y0s, phases):
    """CPU 矢量化高斯光束计算（全阵元一次广播）。

    参数:
        x, y:       (H, W) 观察屏物理坐标.
        omega_0s 等: (N,) 各阵元物理参数数组.

    返回:
        (H, W, N) 三维复振幅张量，dtype=complex128.
    """
    x_exp = x[..., np.newaxis]
    y_exp = y[..., np.newaxis]

    omega_0s = omega_0s.reshape(1, 1, -1)
    lams = lams.reshape(1, 1, -1)
    As = As.reshape(1, 1, -1)
    x0s = x0s.reshape(1, 1, -1)
    y0s = y0s.reshape(1, 1, -1)
    phases = phases.reshape(1, 1, -1)

    k = 2 * np.pi / lams
    z_R = np.pi * omega_0s**2 / lams
    omega_z = omega_0s * np.sqrt(1 + (z / z_R)**2)
    inv_R_z = z / (z**2 + z_R**2) if z != 0 else 0
    gouy_phase = np.arctan(z / z_R)

    r_squared = (x_exp - x0s)**2 + (y_exp - y0s)**2

    amplitude = As * (omega_0s / omega_z) * np.exp(-r_squared / omega_z**2)
    phase_total = k * z + (k * r_squared * inv_R_z / 2) - gouy_phase + phases

    return amplitude * np.exp(1j * phase_total)


def coherent_synthesis_vectorized_cpu(x, y, z, source_df):
    """CPU 矢量化相干合成入口。

    参数:
        x, y:       (H, W) 观察屏物理坐标.
        z:          传播距离 (m).
        source_df:  DataFrame.

    返回:
        (H, W) 总合成复振幅 (CPU, complex128).
    """
    omega_0s = source_df['omega_0'].values
    lams = source_df['wavelength'].values
    As = source_df['A'].values.astype(np.complex128)
    x0s = source_df['x0'].values
    y0s = source_df['y0'].values
    phases = source_df['phase'].values

    all_fields = calculate_gaussian_beam_vectorized_cpu(
        x, y, z, omega_0s, lams, As, x0s, y0s, phases)
    return np.sum(all_fields, axis=-1)


# ============================================================================
# GPU (CuPy) 矢量化实现（主要生产路径）
# ============================================================================

def calculate_gaussian_beam_vectorized_gpu(x, y, z, omega_0s, lams, As, x0s, y0s, phases,
                                           use_float64: bool = False):
    """GPU 矢量化高斯光束计算。

    参数:
        x, y:        (H, W) GPU 坐标数组.
        z:           传播距离 (m)，标量.
        omega_0s 等: (N,) GPU 参数数组.
        use_float64: True -> float64/complex128 + kz; False -> float32/complex64 + 无 kz.

    返回:
        (H, W, N) 三维复振幅张量 (GPU).
    """
    x_exp = x[..., cp.newaxis]
    y_exp = y[..., cp.newaxis]

    k = (2 * cp.pi / lams).reshape(1, 1, -1)
    z_R = (cp.pi * omega_0s**2 / lams).reshape(1, 1, -1)
    omega_0s = omega_0s.reshape(1, 1, -1)
    As = As.reshape(1, 1, -1)
    x0s = x0s.reshape(1, 1, -1)
    y0s = y0s.reshape(1, 1, -1)
    phases = phases.reshape(1, 1, -1)

    omega_z = omega_0s * cp.sqrt(1 + (z / z_R)**2)

    if isinstance(z, (int, float)):
        inv_R_z = z / (z**2 + z_R**2) if z != 0 else 0
    else:
        inv_R_z = cp.where(z != 0, z / (z**2 + z_R**2), 0)

    gouy_phase = cp.arctan(z / z_R)

    r_squared = (x_exp - x0s)**2 + (y_exp - y0s)**2

    amplitude = As * (omega_0s / omega_z) * cp.exp(-r_squared / omega_z**2)

    # 相位项
    if use_float64:
        # 完整精度：包含 k*z（绝对相位准确）
        phase_total = k * z + (k * r_squared * inv_R_z / 2) - gouy_phase + phases
    else:
        # 快速模式：丢弃 k*z 共模相位（同波长时不影响 |E|^2）
        phase_total = (k * r_squared * inv_R_z / 2) - gouy_phase + phases

    return amplitude * cp.exp(1j * phase_total)


def coherent_synthesis_gpu(x_cpu, y_cpu, z_cpu, source_df,
                           batch_size=None, use_float64: bool = False):
    """GPU 相干合成高层接口。

    流程:
        1. 观察屏坐标一次性搬入 GPU 显存.
        2. 阵元参数按 batch_size 分批搬入 GPU 计算.
        3. 各批结果在 GPU 上累加，最后一次性搬回 CPU.

    参数:
        x_cpu, y_cpu: (H, W) CPU 坐标数组 (m).
        z_cpu:        传播距离 (m)，标量.
        source_df:    DataFrame，包含列 ['omega_0','wavelength','A','x0','y0','phase'].
        batch_size:   每批处理的阵元数，None = 一次性全张量计算（快但费显存）.
        use_float64:  True -> float64/complex128; False -> float32/complex64.

    返回:
        (H, W) 总合成复振幅 (CPU, complex128 if float64 else complex64).
    """
    n_elem = len(source_df)
    H, W = x_cpu.shape

    if use_float64:
        xp_dtype = cp.float64
        xp_cdtype = cp.complex128
        np_cdtype = np.complex128
    else:
        xp_dtype = cp.float32
        xp_cdtype = cp.complex64
        np_cdtype = np.complex64

    x_gpu = cp.asarray(x_cpu, dtype=xp_dtype)
    y_gpu = cp.asarray(y_cpu, dtype=xp_dtype)
    total_field_gpu = cp.zeros((H, W), dtype=xp_cdtype)

    if batch_size is None:
        batch_size = n_elem

    for start in range(0, n_elem, batch_size):
        end = min(start + batch_size, n_elem)
        batch_df = source_df.iloc[start:end]

        omega_0s = cp.asarray(batch_df['omega_0'].values, dtype=xp_dtype)
        lams = cp.asarray(batch_df['wavelength'].values, dtype=xp_dtype)
        As = cp.asarray(batch_df['A'].values, dtype=xp_cdtype)
        x0s = cp.asarray(batch_df['x0'].values, dtype=xp_dtype)
        y0s = cp.asarray(batch_df['y0'].values, dtype=xp_dtype)
        phases = cp.asarray(batch_df['phase'].values, dtype=xp_dtype)

        batch_fields = calculate_gaussian_beam_vectorized_gpu(
            x_gpu, y_gpu, z_cpu, omega_0s, lams, As, x0s, y0s, phases,
            use_float64=use_float64)
        total_field_gpu += cp.sum(batch_fields, axis=-1)

    return cp.asnumpy(total_field_gpu)


# ============================================================================
# 强度后处理工具
# ============================================================================

def get_intensity(field):
    """从复振幅计算强度分布 I = |E|^2。

    参数:
        field: (H, W) 复振幅数组.

    返回:
        (H, W) 强度分布（dtype 随输入）.
    """
    return np.abs(field)**2


def get_normalized_intensity(field):
    """计算归一化强度分布（峰值归一化至 1）。

    参数:
        field: (H, W) 复振幅数组.

    返回:
        (H, W) 归一化强度（dtype 随输入）.
    """
    I = get_intensity(field)
    if np.max(I) == 0:
        return I
    return I / np.max(I)
