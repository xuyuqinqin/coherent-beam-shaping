import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.ticker import AutoMinorLocator


from config import default_cfg as cfg
from core.factory import get_array_config
from core.models import coherent_synthesis_gpu
from physics.screen import generate_screen_coordinates


from visualization.style import setup_publication_style

setup_publication_style()


from visualization.plot_beam_1D import plot_beam_1d_multiple


def run_fwhm_vary_d_simulation(spacing_list):
    print("=== Running FWHM Simulation ===")

    save_path = cfg.create_output_dir("fwhm_vary_d")

    fixed_angle_limit = 90
    cfg.angle_limit = fixed_angle_limit
    
    # 生成观察屏物理坐标
    X_screen, Y_screen, theta_axis, THETA_X, THETA_Y = generate_screen_coordinates(
        cfg.angle_limit, cfg.N_pts, cfg.z_distance
    )
    

    cfg.n = 16
    cfg.mode = "1d"
    cfg.angle_limit = 90
    cfg.omega_0 = 0.5e-6


    I_norm_dict = {}

    for i, spacing in enumerate(spacing_list):
        cfg.spacing = spacing

        base_df = get_array_config(
            mode=cfg.mode,
            n=cfg.n, 
            spacing=cfg.spacing, 
            wavelength=cfg.wavelength, 
            omega_0=cfg.omega_0
        )

        E_center = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, base_df)
        I_center = np.abs(E_center)**2
        I_center_max = np.max(I_center)
        I_center_norm = I_center / I_center_max if I_center_max > 0 else I_center

        I_norm_dict[i] = I_center_norm
    
    labels = [f'd={s:.2e} m' for s in spacing_list]
    plot_beam_1d_multiple(I_norm_dict, cfg.angle_limit, save_path, "n_comparison", label_list=labels)
        