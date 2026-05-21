import numpy as np

from config import default_cfg as cfg
from core.factory import ArrayFactory, get_array_config
from core.models import coherent_synthesis_gpu
from physics.analyzer import BeamAnalyzer
from physics.screen import generate_screen_coordinates
from visualization.plot_beam_1D import plot_beam_1d_pro, plot_beam_1d_pro_mark, plot_beam_1d_comparison
from visualization.plot_beam_2D import plot_beam_2d_pro
from visualization.plot_beam_1D_2D import plot_beam_combined_2d_1d_mark

def run_basic_farfield_simulation():
    print("=== Running Basic Far-Field Simulation ===")
    save_path = cfg.create_output_dir(
        "basic_farfield"
    )

    cfg.save(save_path)
    
    # 生成观察屏物理坐标
    X_screen, Y_screen, theta_axis, THETA_X, THETA_Y = generate_screen_coordinates(
        cfg.angle_limit, cfg.N_pts, cfg.z_distance
    )
    
    analyzer = BeamAnalyzer(angle_limit=cfg.angle_limit, n_pts=cfg.N_pts)
    
    # 生成基础阵列 (中心位置)
    print(f"Generating base {cfg.mode} array...")
    base_df = get_array_config(
        mode = cfg.mode,
        n=cfg.n, spacing=cfg.spacing, 
        wavelength=cfg.wavelength, omega_0=cfg.omega_0
    )

    # 计算中心理想束
    print("Calculating Central Ideal Beam...")
    E_center = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, base_df)
    I_center = np.abs(E_center)**2
    I_center_max = np.max(I_center)
    I_center_norm = I_center / I_center_max if I_center_max > 0 else I_center
    
    res_center = analyzer.analyze(I_center, I_center)
    plot_beam_2d_pro(I_center_norm, res_center, cfg.angle_limit, "00_Before_Deflection", save_path, show_bucket=False)
    plot_beam_1d_pro(I_center_norm, cfg.angle_limit, res_center, "00_Before_Deflection", save_path)
    plot_beam_1d_pro_mark(I_center_norm, cfg.angle_limit, res_center, "00_Before_Deflection", save_path, show_main_lobe_angle=False, show_sidelobe_info=True)

    #plot_beam_combined_2d_1d(I_center_norm, cfg.angle_limit, res_center, "00_Before_Deflection", save_path)
    # plot_beam_combined_2d_1d_mark(I_center_norm, cfg.angle_limit, res_center, "00_Before_Deflection", save_path, show_main_lobe_angle=False, show_sidelobe_info=True)
