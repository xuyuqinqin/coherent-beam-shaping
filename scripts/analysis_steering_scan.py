"""
对 analysis/spgd/ 下每个实验，提取最佳 phase，仿真 9 个偏转角的远场光强，
以中心光束 (0,0) 的最大值为 1 做统一归一化。

输出: analysis/spgd/{波长}/seed_{seed}/steering_scan/
"""
import os
import json
import pickle
import sys
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.factory import get_array_config
from core.models import coherent_synthesis_gpu
from control.steering import BeamSteerer

ANALYSIS_DIR = os.path.join(PROJECT_ROOT, "analysis", "spgd")

# 9 个偏转角度
SCAN_ANGLES = [
    (0.1, 0.1), (0.1, 0.2), (0.1, 0.3),
    (0.2, 0.1), (0.2, 0.2), (0.2, 0.3),
    (0.3, 0.1), (0.3, 0.2), (0.3, 0.3),
]


def process_one(wl: str, seed: str):
    exp_dir = os.path.join(ANALYSIS_DIR, wl, f"seed_{seed}")
    config_path = os.path.join(exp_dir, "config.json")

    with open(config_path, "r") as f:
        cfg = json.load(f)

    # 找 pkl
    pkl_files = [f for f in os.listdir(exp_dir) if f.endswith(".pkl")]
    if not pkl_files:
        print(f"  {wl}/seed_{seed}: 无 pkl，跳过")
        return
    with open(os.path.join(exp_dir, pkl_files[0]), "rb") as f:
        history = pickle.load(f)

    # 最佳迭代的相位
    metrics = history["metrics"]
    best_idx = int(np.argmax(metrics))
    best_phases = history["phases"][best_idx]
    print(f"  {wl}/seed_{seed}: best iter={best_idx}, metric={metrics[best_idx]:.4f}")

    # 生成阵列
    base_df = get_array_config(
        mode=cfg["mode"], n=cfg["n"],
        spacing=cfg["spacing"], wavelength=cfg["wavelength"], omega_0=cfg["omega_0"],
    )
    base_df["phase"] = best_phases

    # 观察屏坐标
    theta_axis = np.linspace(-cfg["angle_limit"], cfg["angle_limit"], cfg["N_pts"])
    THETA_X, THETA_Y = np.meshgrid(theta_axis, theta_axis)
    X_screen = cfg["z_distance"] * np.tan(np.deg2rad(THETA_X))
    Y_screen = cfg["z_distance"] * np.tan(np.deg2rad(THETA_Y))

    # 计算中心光束 (0,0) 的最大值作为归一化基准
    E_center = coherent_synthesis_gpu(X_screen, Y_screen, cfg["z_distance"], base_df)
    I_center = np.abs(E_center) ** 2
    I_center_max = float(np.max(I_center))

    # 输出目录
    out_dir = os.path.join(exp_dir, "steering_scan")
    os.makedirs(out_dir, exist_ok=True)

    # 保存中心光束
    results = {
        "config": cfg,
        "best_iter": best_idx,
        "best_metric": float(metrics[best_idx]),
        "I_center_max": I_center_max,
        "scans": {},
    }

    # 9 个偏转角
    for sx, sy in SCAN_ANGLES:
        steered_df = BeamSteerer.apply_steering(base_df.copy(), sx, sy)
        E = coherent_synthesis_gpu(X_screen, Y_screen, cfg["z_distance"], steered_df)
        I = np.abs(E) ** 2
        I_norm = I / I_center_max  # 以中心光束最大值为 1 归一化

        key = f"x{sx:.1f}_y{sy:.1f}"
        results["scans"][key] = {
            "scan_x": sx,
            "scan_y": sy,
            "I_norm": I_norm,
        }
        print(f"    scan ({sx}, {sy}) max={I_norm.max():.4f}")

    # 保存
    np.savez_compressed(
        os.path.join(out_dir, "steering_scan_results.npz"),
        I_center_max=I_center_max,
        best_phases=best_phases,
        **{f"I_norm_{k}": results["scans"][k]["I_norm"] for k in results["scans"]},
    )

    # 同时保存偏转角信息
    with open(os.path.join(out_dir, "scan_info.json"), "w") as f:
        json.dump({
            "best_iter": best_idx,
            "best_metric": float(metrics[best_idx]),
            "I_center_max": I_center_max,
            "scan_angles": [[sx, sy] for sx, sy in SCAN_ANGLES],
            "wl": wl,
            "seed": seed,
        }, f, indent=2)

    print(f"    已保存至 {out_dir}")


def main():
    for wl in os.listdir(ANALYSIS_DIR):
        wl_dir = os.path.join(ANALYSIS_DIR, wl)
        if not os.path.isdir(wl_dir):
            continue
        for seed_dir in os.listdir(wl_dir):
            if not seed_dir.startswith("seed_"):
                continue
            seed = seed_dir.replace("seed_", "")
            process_one(wl, seed)


if __name__ == "__main__":
    main()
