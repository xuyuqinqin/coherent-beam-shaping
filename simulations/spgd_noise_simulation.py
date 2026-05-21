import os
import numpy as np
import cupy as cp
import pandas as pd
import pickle

# 导入自定义模块
from config import default_cfg as cfg
from core.factory import get_array_config
from core.noise import apply_system_noise
from core.models import coherent_synthesis_gpu
from physics.analyzer import BeamAnalyzer
from physics.screen import generate_screen_coordinates
from optimizers.spgd import SPGD
from control.steering import BeamSteerer
from visualization.plot_convergence_trend import plot_convergence_trend
from visualization.plot_beam_2D import plot_beam_2d_pro
from visualization.plot_beam_1D import plot_beam_1d_pro, plot_beam_1d_pro_mark, plot_beam_1d_comparison
from visualization.plot_array_phase import plot_array_phase_grid

def run_spgd_noise_simulation():
    """
    执行完整的 SPGD 相位优化仿真流程

    新流程：理想中心波束 → 加初始大噪声 → 动态噪声优化(目标:中心光束) → 后偏转 → 结果分析
    """
    print(f"=== SPGD Simulation Started: {cfg.run_id} ===")

    # ====================== 1. 初始化与准备 ======================
    save_path = cfg.create_output_dir(f"spgd_with_noise")
    cfg.save(save_path)

    np.random.seed(cfg.seed)
    cp.random.seed(cfg.seed)


    # 生成观察屏坐标
    X_screen, Y_screen, theta_axis, THETA_X, THETA_Y = generate_screen_coordinates(
        cfg.angle_limit, cfg.N_pts, cfg.z_distance
    )

    analyzer = BeamAnalyzer(angle_limit=cfg.angle_limit, n_pts=cfg.N_pts)

    print(f"Generating {cfg.mode} array with {cfg.n}x{cfg.n} elements...")
    base_df = get_array_config(
        mode=cfg.mode,
        n=cfg.n,
        spacing=cfg.spacing,
        wavelength=cfg.wavelength,
        omega_0=cfg.omega_0
    )

    # ====================== STAGE 0: Ideal Central Beam ======================
    print("\n" + "="*60)
    print("STAGE 0: Ideal Central Beam (No Steering, No Noise)")
    print("="*60)

    E_center = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, base_df)
    I_center = np.abs(E_center)**2
    I_center_max = np.max(I_center)
    I_center_norm = I_center / I_center_max if I_center_max > 0 else I_center

    res_center = analyzer.analyze(I_center, I_center)

    plot_full_beam_set(I_center_norm, res_center, "00_Before_Deflection",
                       save_path, cfg.angle_limit, res_center)

    # ====================== STAGE 1: 先加初始大噪声 (无偏转) ======================
    print("\n" + "="*60)
    print(f"STAGE 1: Adding Initial Phase Noise (sigma = {cfg.initial_phase_std:.4f} rad)")
    print("="*60)

    # 对基础阵列(相位=0)加噪声，尚未偏转
    distorted_df = apply_system_noise(base_df,
                                      phase_std=cfg.initial_phase_std,
                                      seed=cfg.seed)

    # --- 相位噪声统计 ---
    analyze_phase_noise(base_df, distorted_df, cfg.initial_phase_std, save_path)

    plot_array_phase_grid(distorted_df, save_path, "Noised_Array_Phase")

    E_noised = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, distorted_df)
    I_noised = np.abs(E_noised)**2
    I_noised_norm = I_noised / I_center_max if I_center_max > 0 else I_noised

    res_noised = analyzer.analyze(I_noised, I_center)

    plot_full_beam_set(I_noised_norm, res_noised, "01_Noised_Beam",
                       save_path, cfg.angle_limit, res_noised)

    # ====================== STAGE 2: 动态噪声优化 (目标: 中心理想光束) ======================
    print("\n" + "="*60)
    print("STAGE 2: Dynamic Noise Optimization (Target: Central Ideal Beam)")
    print("="*60)

    initial_phases = np.asarray(distorted_df['phase'].to_numpy(), dtype=np.float64)
    phase_buffer = initial_phases.copy()

    def eval_func(phases_gpu):
        """优化目标函数：以中心理想光束为基准"""
        phase_buffer[:] = phases_gpu.get()
        distorted_df['phase'] = phase_buffer
        E = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, distorted_df)
        I = np.abs(E)**2
        return float(analyzer.get_pib_metric(I, I_center))

    # 使用动态噪声优化器
    from optimizers.spgd_with_noise import DynamicNoiseOptimizer

    optimizer = DynamicNoiseOptimizer(n_elements=len(base_df), config=cfg)
    optimized_phases, history = optimizer.run_optimization_with_noise(
        initial_phases=initial_phases,
        eval_func=eval_func
    )

    # 保存优化历史
    with open(os.path.join(save_path, "dynamic_noise_optimization_history.pkl"), 'wb') as f:
        pickle.dump(history, f)

    # ====================== STAGE 3: 先比较 — 优化结果 vs 中心理想光束 ======================
    print("\n" + "="*60)
    print("STAGE 3: Compare Optimized Beam vs Central Ideal Beam")
    print("="*60)

    # 用优化后的相位直接算远场（未偏转）
    distorted_df['phase'] = optimized_phases
    E_opt_unsteered = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, distorted_df)
    I_opt_unsteered = np.abs(E_opt_unsteered)**2
    I_opt_unsteered_norm = I_opt_unsteered / I_center_max if I_center_max > 0 else I_opt_unsteered

    res_opt_unsteered = analyzer.analyze(I_opt_unsteered, I_center)

    plot_full_beam_set(I_opt_unsteered_norm, res_opt_unsteered, "02_Optimized_Unsteered",
                       save_path, cfg.angle_limit, res_opt_unsteered)

    # 1D 对比：Ideal Center vs Noised vs Optimized (均未偏转)
    comparison_dict_center = {
        'Ideal Center': I_center_norm,
        'Noised': I_noised_norm,
        'Optimized': I_opt_unsteered_norm
    }

    plot_beam_1d_comparison(
        profiles_dict=comparison_dict_center,
        angle_limit=cfg.angle_limit,
        results=res_center,
        title_suffix="Center_Ideal_Noised_Opt",
        save_path=save_path
    )



    # 打印优化前后对比报告
    print("\n" + "="*70)
    print(f"{'Metric':<25} | {'Noised':<12} | {'Optimized':<12} | {'Improvement'}")
    print("-" * 70)
    print(f"{'Strehl Ratio':<25} | {res_noised['sr']:.4f}      | {res_opt_unsteered['sr']:.4f}      | "
          f"{(res_opt_unsteered['sr']/res_noised['sr']-1)*100:+.1f}%")
    print(f"{'PIB Ratio':<25} | {res_noised['pib_ratio']:.4f}      | {res_opt_unsteered['pib_ratio']:.4f}      | "
          f"{(res_opt_unsteered['pib_ratio']/res_noised['pib_ratio']-1)*100:+.1f}%")
    print("="*70)

    # ====================== STAGE 4: 后偏转 — 对优化后相位叠加扫描相位 ======================
    print("\n" + "="*60)
    print(f"STAGE 4: Apply Steering After Optimization -> ({cfg.scan_x} deg, {cfg.scan_y} deg)")
    print("="*60)

    steered_opt_df = BeamSteerer.apply_steering(distorted_df, cfg.scan_x, cfg.scan_y)

    # 理想偏转光束作为对比基准
    steered_ideal_df = BeamSteerer.apply_steering(base_df, cfg.scan_x, cfg.scan_y)
    E_steered_ideal = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, steered_ideal_df)
    I_steered_ideal = np.abs(E_steered_ideal)**2
    I_steered_max = np.max(I_steered_ideal)
    I_steered_norm = I_steered_ideal / I_steered_max if I_steered_max > 0 else I_steered_ideal
    res_steered = analyzer.analyze(I_steered_ideal, I_steered_ideal)

    plot_full_beam_set(I_steered_norm, res_steered, "03_Ideal_Steered_Ref",
                       save_path, cfg.angle_limit, res_steered)

    E_opt_steered = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, steered_opt_df)
    I_opt_steered = np.abs(E_opt_steered)**2
    I_opt_steered_norm = I_opt_steered / I_steered_max if I_steered_max > 0 else I_opt_steered

    res_opt_steered = analyzer.analyze(I_opt_steered, I_steered_ideal)

    plot_full_beam_set(I_opt_steered_norm, res_opt_steered, "04_Optimized_Steered",
                       save_path, cfg.angle_limit, res_steered)

    plot_full_beam_set(I_opt_steered_norm, res_steered, "04_Optimized_Steered_with_Ref",
                       save_path, cfg.angle_limit, res_steered)

    # 1D 对比：Ideal Steered vs Optimized+Steered
    comparison_dict_steered = {
        'Ideal Steered': I_steered_norm,
        'Optimized+Steered': I_opt_steered_norm
    }

    plot_beam_1d_comparison(
        profiles_dict=comparison_dict_steered,
        angle_limit=cfg.angle_limit,
        results=res_steered,
        title_suffix="Steered_Opt_vs_Ideal",
        save_path=save_path
    )

    # 打印偏转后性能报告
    print("\n" + "="*70)
    print(f"{'Metric':<25} | {'Optimized':<12} | {'Optimized+Steered':<12}")
    print("-" * 70)
    print(f"{'Strehl Ratio':<25} | {res_opt_unsteered['sr']:.4f}      | {res_opt_steered['sr']:.4f}")
    print(f"{'PIB Ratio':<25} | {res_opt_unsteered['pib_ratio']:.4f}      | {res_opt_steered['pib_ratio']:.4f}")
    print("="*70)

    print(f"\nSimulation completed successfully!")
    print(f"Results saved to: {save_path}")
    return save_path


from simulations._spgd_helpers import plot_full_beam_set, analyze_phase_noise



