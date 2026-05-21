import numpy as np
import cupy as cp
from typing import Union

def get_array_module(x):
    """自动判断是使用 numpy 还是 cupy"""
    return cp.get_array_module(x)

def calculate_gaussian_beam_cpu(x, y, z, omega_0, wavelength, A=1.0, x0=0, y0=0, phase=0):
    """
    基础高斯光束公式 (CPU版本)
    """
    k = 2 * np.pi / wavelength
    z_R = np.pi * omega_0**2 / wavelength
    
    # 束腰随传播距离的演变
    omega_z = omega_0 * np.sqrt(1 + (z / z_R)**2)
    # 波前曲率半径的倒数
    inv_R_z = z / (z**2 + z_R**2) if z != 0 else 0
    # 勾伊相位
    gouy_phase = np.arctan(z / z_R)
    
    # 横向距离平方
    r_squared = (x - x0)**2 + (y - y0)**2
    
    # 振幅分布
    amplitude = A * (omega_0 / omega_z) * np.exp(-r_squared / omega_z**2)
    # 相位分布
    phase_part = k * z + (k * r_squared * inv_R_z / 2) - gouy_phase + phase

    return amplitude * np.exp(1j * phase_part)


def coherent_synthesis_cpu(x, y, z, source_df):
    omega_0s = source_df['omega_0'].values
    lams = source_df['wavelength'].values
    As = source_df['A'].values.astype(np.complex128)
    x0s = source_df['x0'].values
    y0s = source_df['y0'].values
    phases = source_df['phase'].values

    H, W = x.shape
    total_field = np.zeros((H, W), dtype=np.complex128)

    # 循环叠加每个阵元
    for omega_0, lam, A, x0, y0, phase in zip(omega_0s, lams, As, x0s, y0s, phases):
        total_field += calculate_gaussian_beam_cpu(x, y, z, omega_0, lam, A, x0, y0, phase)

    return total_field


def calculate_gaussian_beam_vectorized_cpu(x, y, z, omega_0s, lams, As, x0s, y0s, phases):
    """
    向量化 CPU 高斯光束计算
    x, y: (H, W)
    omega_0s, lams, As, x0s, y0s, phases: (N,)
    返回: (H, W, N) 光场
    """
    # 扩展坐标维度 (H, W, 1)
    x_exp = x[..., np.newaxis]
    y_exp = y[..., np.newaxis]

    # 扩展阵元参数 (1, 1, N)
    omega_0s = omega_0s.reshape(1, 1, -1)
    lams = lams.reshape(1, 1, -1)
    As = As.reshape(1, 1, -1)
    x0s = x0s.reshape(1, 1, -1)
    y0s = y0s.reshape(1, 1, -1)
    phases = phases.reshape(1, 1, -1)

    # 1. 波数与瑞利长度
    k = 2 * np.pi / lams
    z_R = np.pi * omega_0s**2 / lams

    # 2. 束腰演变
    omega_z = omega_0s * np.sqrt(1 + (z / z_R)**2)

    # 3. 波前曲率倒数
    inv_R_z = z / (z**2 + z_R**2) if z != 0 else 0

    # 4. 勾伊相位
    gouy_phase = np.arctan(z / z_R)

    # 5. 离轴距离平方
    r_squared = (x_exp - x0s)**2 + (y_exp - y0s)**2

    # 6. 振幅与相位
    amplitude = As * (omega_0s / omega_z) * np.exp(-r_squared / omega_z**2)
    phase_total = k * z + (k * r_squared * inv_R_z / 2) - gouy_phase + phases

    return amplitude * np.exp(1j * phase_total)


def coherent_synthesis_vectorized_cpu(x, y, z, source_df):
    """
    CPU 端相干叠加接口
    """
    omega_0s = source_df['omega_0'].values
    lams = source_df['wavelength'].values
    As = source_df['A'].values.astype(np.complex128)
    x0s = source_df['x0'].values
    y0s = source_df['y0'].values
    phases = source_df['phase'].values

    # 向量化计算每个阵元光场 (H, W, N)
    all_fields = calculate_gaussian_beam_vectorized_cpu(
        x, y, z,
        omega_0s, lams, As, x0s, y0s, phases
    )

    # 相干叠加 (沿阵元维度 N 求和)
    total_field = np.sum(all_fields, axis=-1)

    return total_field


def calculate_gaussian_beam_vectorized_gpu(x, y, z, omega_0s, lams, As, x0s, y0s, phases):
    """
    向量化GPU高斯光束计算 (修正了标量 z 引起的 cp.where 报错)
    """
    # 扩展坐标维度以适配阵元维度: (H, W, 1)
    x_exp = x[..., cp.newaxis]
    y_exp = y[..., cp.newaxis]
    
    # 确保参数为 (1, 1, N) 结构以便广播
    k = (2 * cp.pi / lams).reshape(1, 1, -1)
    z_R = (cp.pi * omega_0s**2 / lams).reshape(1, 1, -1)
    omega_0s = omega_0s.reshape(1, 1, -1)
    As = As.reshape(1, 1, -1)
    x0s = x0s.reshape(1, 1, -1)
    y0s = y0s.reshape(1, 1, -1)
    phases = phases.reshape(1, 1, -1)

    # 1. 束腰演变 (H, W, N)
    omega_z = omega_0s * cp.sqrt(1 + (z / z_R)**2)
    
    # 2. 处理波前曲率半径倒数 (修复点)
    # 如果 z 是标量，直接使用 if/else；如果 z 是数组，才需要处理
    if isinstance(z, (int, float)):
        inv_R_z = z / (z**2 + z_R**2) if z != 0 else 0
    else:
        # 兼容 z 是数组的情况
        inv_R_z = cp.where(z != 0, z / (z**2 + z_R**2), 0)
    
    # 3. 勾伊相位 (1, 1, N)
    gouy_phase = cp.arctan(z / z_R)
    
    # 4. 离轴距离平方 (H, W, 1) - (1, 1, N) -> (H, W, N)
    r_squared = (x_exp - x0s)**2 + (y_exp - y0s)**2
    
    # 5. 振幅与相位计算
    amplitude = As * (omega_0s / omega_z) * cp.exp(-r_squared / omega_z**2)
    phase_total = k * z + (k * r_squared * inv_R_z / 2) - gouy_phase + phases
    
    return amplitude * cp.exp(1j * phase_total)


def coherent_synthesis_gpu(x_cpu, y_cpu, z_cpu, source_df, batch_size=None):
    """
    高层合成接口：负责数据调度和最终求和

    batch_size: 元素分批大小，None=全张量一次性计算(快但费显存)
                对大 N_pts 推荐 8 或 16
    """
    n_elem = len(source_df)
    H, W = x_cpu.shape

    # 1. 搬运坐标到 GPU (只搬一次)
    x_gpu = cp.asarray(x_cpu, dtype=cp.float32)
    y_gpu = cp.asarray(y_cpu, dtype=cp.float32)
    total_field_gpu = cp.zeros((H, W), dtype=cp.complex64)

    if batch_size is None:
        batch_size = n_elem

    # 2. 分批计算 + 累加
    for start in range(0, n_elem, batch_size):
        end = min(start + batch_size, n_elem)
        batch_df = source_df.iloc[start:end]

        omega_0s = cp.asarray(batch_df['omega_0'].values, dtype=cp.float32)
        lams = cp.asarray(batch_df['wavelength'].values, dtype=cp.float32)
        As = cp.asarray(batch_df['A'].values, dtype=cp.complex64)
        x0s = cp.asarray(batch_df['x0'].values, dtype=cp.float32)
        y0s = cp.asarray(batch_df['y0'].values, dtype=cp.float32)
        phases = cp.asarray(batch_df['phase'].values, dtype=cp.float32)

        batch_fields = calculate_gaussian_beam_vectorized_gpu(
            x_gpu, y_gpu, z_cpu,
            omega_0s, lams, As, x0s, y0s, phases
        )
        total_field_gpu += cp.sum(batch_fields, axis=-1)

    return cp.asnumpy(total_field_gpu)





def get_intensity(field):
    """计算强度分布"""
    return np.abs(field)**2

def get_normalized_intensity(field):
    """计算归一化强度分布"""
    I = get_intensity(field)
    if np.max(I) == 0:
        return I
    return I / np.max(I)