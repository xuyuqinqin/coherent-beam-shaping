import os
import numpy as np
import cupy as cp
import pandas as pd

# 导入自定义模块
from config import default_cfg as cfg
from core.factory import ArrayFactory,get_array_config
from core.noise import apply_system_noise
from core.models import coherent_synthesis_gpu
from physics.analyzer import BeamAnalyzer
from physics.screen import generate_screen_coordinates
from control.steering import BeamSteerer

from visualization.plot_beam_2D import plot_beam_2d_pro
from visualization.plot_beam_1D import plot_beam_1d_pro, plot_beam_1d_pro_mark, plot_beam_1d_comparison



def run_noised_farfield_simulation():
    # 1. 环境准备与坐标初始化
    print(f"=== Noised Far-Field Simulation Started: {cfg.run_id} ===")
    save_path = cfg.create_output_dir(
        "noised_farfield"
    )

    cfg.save(save_path)

    np.random.seed(cfg.seed)
    cp.random.seed(cfg.seed)
    
    # 生成观察屏物理坐标
    X_screen, Y_screen, theta_axis, THETA_X, THETA_Y = generate_screen_coordinates(
        cfg.angle_limit, cfg.N_pts, cfg.z_distance
    )
    
    analyzer = BeamAnalyzer(angle_limit=cfg.angle_limit, n_pts=cfg.N_pts)
    
    # 2. 生成基础阵列 (中心位置)
    print(f"Generating base {cfg.mode} array...")
    base_df = get_array_config(
        mode=cfg.mode,
        n=cfg.n, spacing=cfg.spacing,
        wavelength=cfg.wavelength, omega_0=cfg.omega_0
    )

    base_df = BeamSteerer.apply_steering(base_df, cfg.scan_x, cfg.scan_y)

    E_center = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, base_df)
    I_center = np.abs(E_center)**2
    # 修复：先定义强度，再归一化，使用 np.max()
    I_center_max = np.max(I_center)
    I_center_norm = I_center / I_center_max if I_center_max > 0 else I_center
    
    res_center = analyzer.analyze(I_center, I_center)
    plot_beam_2d_pro(I_center_norm, res_center, cfg.angle_limit, "00_No_Noise", save_path, show_bucket=False, show_main_lobe= True)
    plot_beam_1d_pro(I_center_norm, cfg.angle_limit, res_center, "00_No_Noise", save_path)
    plot_beam_1d_pro_mark(I_center_norm, cfg.angle_limit, res_center, "00_No_Noise", save_path)



    distorted_df = apply_system_noise(base_df, phase_std=cfg.initial_phase_std, seed=cfg.seed)

    E_noised = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, distorted_df)
    I_noised = np.abs(E_noised)**2
    I_noised_max = np.max(I_noised)
    I_noised_norm = I_noised / I_noised_max if I_noised_max > 0 else I_noised
    
    I_noised_norm_with_ideal = I_noised / I_center_max if I_center_max > 0 else I_center

    plot_beam_2d_pro(I_noised_norm_with_ideal, res_center, cfg.angle_limit, "02_Noised_Beam", save_path, show_bucket=False, show_main_lobe= True)
    plot_beam_1d_pro(I_noised_norm_with_ideal, cfg.angle_limit, res_center, "02_Noised_Beam", save_path)


    comparison_dict = {
        'Ideal': I_center_norm,
        'Noised': I_noised_norm_with_ideal
    }
    
    plot_beam_1d_comparison(
        profiles_dict=comparison_dict,
        angle_limit=cfg.angle_limit,
        results=res_center,
        title_suffix="Ideal_vs_Noised",
        save_path=save_path
    )