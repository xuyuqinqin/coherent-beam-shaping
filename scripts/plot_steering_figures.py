"""
批量画 Steering 性能图：seed_42, 两个波长, 10个角度, 静态+动态噪声
- 取最后一次迭代的相位
- 512×512, ±1°
- 显示主瓣方框，不显示 bucket
- 输出: analysis/figures/steering_plots/
"""
import json
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import default_cfg as cfg
from core.factory import get_array_config
from core.models import coherent_synthesis_gpu
from control.steering import BeamSteerer
from physics.analyzer import BeamAnalyzer
from visualization.plot_beam_2D import plot_beam_2d_pro

ANALYSIS_DIR = os.path.join(PROJECT_ROOT, "analysis")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "analysis", "figures", "steering_plots")

N_PTS = 512
ANGLE_LIMIT = 1.0  # ±1°

SCAN_ANGLES = [
    (0.0, 0.0),
    (0.1, 0.0), (0.2, 0.0), (0.3, 0.0),
    (0.0, 0.1), (0.0, 0.2), (0.0, 0.3),
    (0.1, 0.1), (0.2, 0.2), (0.3, 0.3),
]


def setup_screen(cfg_dict):
    """生成观察屏坐标"""
    theta = np.linspace(-ANGLE_LIMIT, ANGLE_LIMIT, N_PTS)
    THETA_X, THETA_Y = np.meshgrid(theta, theta)
    X = cfg_dict["z_distance"] * np.tan(np.deg2rad(THETA_X))
    Y = cfg_dict["z_distance"] * np.tan(np.deg2rad(THETA_Y))
    return X, Y, theta


def load_experiment(exp_dir):
    """加载实验 config + 最终相位"""
    with open(os.path.join(exp_dir, "config.json"), "r") as f:
        cfg_dict = json.load(f)
    pkl_files = [x for x in os.listdir(exp_dir) if x.endswith(".pkl")]
    with open(os.path.join(exp_dir, pkl_files[0]), "rb") as f:
        history = pickle.load(f)
    final_phases = history["phases"][-1]
    return cfg_dict, final_phases


def process_and_plot(wl, condition_label, exp_dir):
    """对一个实验画全部角度的图"""
    cfg_dict, final_phases = load_experiment(exp_dir)

    # 设置全局波长（plot_beam_2d_pro 需要读取来决定配色）
    cfg.wavelength = cfg_dict["wavelength"]

    X_screen, Y_screen, theta = setup_screen(cfg_dict)
    analyzer = BeamAnalyzer(angle_limit=ANGLE_LIMIT, n_pts=N_PTS)

    # 基础阵列 (phase=0)
    base_df = get_array_config(
        mode=cfg_dict["mode"], n=cfg_dict["n"],
        spacing=cfg_dict["spacing"], wavelength=cfg_dict["wavelength"],
        omega_0=cfg_dict["omega_0"],
    )

    # 归一化基准：理想中心光束 (phase=0)
    E_ideal = coherent_synthesis_gpu(X_screen, Y_screen, cfg_dict["z_distance"], base_df)
    I_ideal_max = float(np.max(np.abs(E_ideal) ** 2))

    # 应用最终相位
    base_df["phase"] = final_phases

    wl_short = wl.replace("um", "").replace(".", "p")

    for sx, sy in SCAN_ANGLES:
        if sx == 0.0 and sy == 0.0:
            steered_df = base_df.copy()
        else:
            steered_df = BeamSteerer.apply_steering(base_df.copy(), sx, sy)

        E = coherent_synthesis_gpu(X_screen, Y_screen, cfg_dict["z_distance"], steered_df)
        I = np.abs(E) ** 2
        I_norm = I / I_ideal_max

        results = analyzer.analyze(I, I)

        angle_label = f"x{sx:.1f}_y{sy:.1f}"
        title_suffix = f"{condition_label}_{wl_short}_{angle_label}"
        save_dir = os.path.join(OUTPUT_DIR, condition_label, wl_short)

        plot_beam_2d_pro(
            I_norm, results, ANGLE_LIMIT,
            title_suffix, save_dir,
            show_bucket=False, show_main_lobe=True, show_main_lobe_label=False,
            main_lobe_center=(sx, sy),
        )

    print(f"  {wl} {condition_label} 完成 ({len(SCAN_ANGLES)} 张图)")


def main():
    for wl in ["1.06um", "1.55um"]:

        # 静态 SPGD
        static_dir = os.path.join(ANALYSIS_DIR, "spgd", wl, "seed_42")
        if os.path.isdir(static_dir):
            process_and_plot(wl, "static", static_dir)
        else:
            print(f"  跳过 static/{wl}/seed_42（不存在）")

        # 动态噪声 SPGD
        dynamic_dir = os.path.join(ANALYSIS_DIR, "spgd_with_noise", wl, "seed_42")
        if os.path.isdir(dynamic_dir):
            process_and_plot(wl, "dynamic", dynamic_dir)
        else:
            print(f"  跳过 dynamic/{wl}/seed_42（不存在）")

    print(f"\n全部完成 → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
