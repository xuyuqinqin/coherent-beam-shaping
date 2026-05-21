import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.ticker import AutoMinorLocator

from config import default_cfg as cfg
from core.factory import get_array_config
from core.models import coherent_synthesis_gpu
from physics.analyzer import BeamAnalyzer

from visualization.style import setup_publication_style
from visualization.plot_beam_1D import plot_beam_1d_multiple

setup_publication_style()


def coherent_synthesis_1d_analytical(theta, n, d, wavelength, omega_0):
    """
    一维等间距相控阵远场光强解析解
    theta: 角度数组 (rad)
    n: 阵元数
    d: 阵元间距 (m)
    wavelength: 波长 (m)
    omega_0: 束腰半径 (m)
    """
    k = 2 * np.pi / wavelength
    sin_theta = np.sin(theta)
    
    # 单阵元衍射因子
    diffraction_factor = np.sinc(k * omega_0 * sin_theta / np.pi) ** 2
    
    # 阵列因子
    array_factor_numerator = np.sin(n * np.pi * d * sin_theta / wavelength)
    array_factor_denominator = n * np.sin(np.pi * d * sin_theta / wavelength)
    # 处理分母为0的情况（主瓣位置）
    array_factor_denominator[array_factor_denominator == 0] = 1e-10
    array_factor = (array_factor_numerator / array_factor_denominator) ** 2
    
    return diffraction_factor * array_factor

def run_fwhm_simulation(n_list):
    """
    使用解析解计算一维光场，完全避免采样问题
    """
    print("Running FWHM simulation (analytical)...")
    save_path = cfg.create_output_dir("fwhm_comparison_with_n_analytical")

    fixed_angle_limit = 0.05
    # 直接使用足够高的采样点数
    N_pts = 8192
    theta_axis_deg = np.linspace(-fixed_angle_limit, fixed_angle_limit, N_pts)
    theta_axis_rad = np.deg2rad(theta_axis_deg)

    I_norm_dict = {}

    for n in n_list:
        I = coherent_synthesis_1d_analytical(
            theta_axis_rad, 
            n, 
            cfg.spacing, 
            cfg.wavelength, 
            cfg.omega_0
        )
        I_norm = I / np.max(I)
        # 转换为二维数组，保持与原函数接口一致
        I_norm_dict[n] = I_norm.reshape(1, -1)

    plot_beam_1d_multiple(I_norm_dict, fixed_angle_limit, save_path, "n_comparison_analytical")