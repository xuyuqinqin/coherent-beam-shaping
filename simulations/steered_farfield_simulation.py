import numpy as np

from config import default_cfg as cfg
from core.factory import ArrayFactory, get_array_config
from core.models import coherent_synthesis_gpu
from physics.analyzer import BeamAnalyzer
from physics.screen import generate_screen_coordinates
from visualization.plot_beam_2D import plot_beam_2d_pro
from visualization.plot_beam_1D import plot_beam_1d_pro, plot_beam_1d_pro_mark
from visualization.plot_array_phase import plot_array_phase_grid
from control.steering import BeamSteerer


def run_steered_farfield_simulation():
    print("=== Running Steered Far-Field Simulation ===")
    save_path = cfg.create_output_dir(
        f"steered_farfield"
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
    steered_ideal_df = BeamSteerer.apply_steering(base_df, cfg.scan_x, cfg.scan_y)
    
    E_steered = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, steered_ideal_df)
    I_steered = np.abs(E_steered)**2
    I_steered_max = np.max(I_steered)
    I_steered_norm = I_steered / I_steered_max if I_steered_max > 0 else I_steered
    
    res_steered = analyzer.analyze(I_steered, I_steered)

    plot_beam_2d_pro(I_steered_norm, res_steered, cfg.angle_limit, "01_After_Deflection", save_path, show_bucket=False, show_main_lobe= False)
    plot_beam_2d_pro(I_steered_norm, res_steered, cfg.angle_limit, "01_After_Deflection_Mark", save_path, show_bucket=False, show_main_lobe= True)

    plot_beam_1d_pro(I_steered_norm, cfg.angle_limit, res_steered, "01_After_Deflection", save_path)
    plot_beam_1d_pro_mark(I_steered_norm, cfg.angle_limit, res_steered, "01_After_Deflection", save_path, show_main_lobe_angle=True, show_sidelobe_info=False)
    
    plot_array_phase_grid(steered_ideal_df, save_path, "Steered_Array_Phase")