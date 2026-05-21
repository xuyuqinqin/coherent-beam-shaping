"""
偏转性能分析：
1. 对每个 spgd 实验，用最佳相位仿真 9 个偏转角 + 中心光束
2. 每束计算：峰值位置、峰值强度、FWHM、PIB、指向误差
3. 按波长、偏转角汇总 10 个 seed 的均值±方差

输出: analysis/spgd/steering_analysis/
"""
import os
import json
import sys
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.factory import get_array_config
from core.models import coherent_synthesis_gpu
from control.steering import BeamSteerer
from physics.analyzer import BeamAnalyzer

ANALYSIS_DIR = os.path.join(PROJECT_ROOT, "analysis", "spgd")
OUT_DIR = os.path.join(ANALYSIS_DIR, "steering_analysis")

OVERRIDE_N_PTS = 1024  # 覆盖实验配置的 N_pts，提高采样精度
SCREEN_X_RANGE = (-0.1, 0.5)  # 观察屏 x 范围 (deg)
SCREEN_Y_RANGE = (-0.1, 0.5)  # 观察屏 y 范围 (deg)
BATCH_SIZE = 8  # GPU 元素分批，降低显存峰值

# 10 个角度（含中心），每个波长一条记录
SCAN_ANGLES = [
    (0.0, 0.0),            # 中心
    (0.1, 0.0), (0.2, 0.0), (0.3, 0.0),   # x 方向
    (0.0, 0.1), (0.0, 0.2), (0.0, 0.3),   # y 方向
    (0.1, 0.1), (0.2, 0.2), (0.3, 0.3),   # 对角线
]


def _deg_to_px(deg, angle_min, angle_max, n_pts):
    deg_per_px = (angle_max - angle_min) / (n_pts - 1)
    return int((deg - angle_min) / deg_per_px + 0.5)


def _px_to_deg(px, angle_min, angle_max, n_pts):
    deg_per_px = (angle_max - angle_min) / (n_pts - 1)
    return angle_min + px * deg_per_px


def _deg_per_px(angle_min, angle_max, n_pts):
    return (angle_max - angle_min) / (n_pts - 1)


def find_peak_deg_windowed(I: np.ndarray,
                           x_range: tuple, y_range: tuple, n_pts: int,
                           expected_x: float, expected_y: float, window: float = 0.15) -> tuple:
    """在期望位置 ±window° 内找主瓣峰值，避开栅瓣"""
    x_min, x_max = x_range
    y_min, y_max = y_range
    dpx = _deg_per_px(x_min, x_max, n_pts)
    cx_px = _deg_to_px(expected_x, x_min, x_max, n_pts)
    cy_px = _deg_to_px(expected_y, y_min, y_max, n_pts)
    half_win = int(window / dpx + 0.5)

    rows, cols = I.shape
    x1 = max(0, cx_px - half_win)
    x2 = min(cols, cx_px + half_win + 1)
    y1 = max(0, cy_px - half_win)
    y2 = min(rows, cy_px + half_win + 1)

    sub = I[y1:y2, x1:x2]
    local_idx = np.unravel_index(np.argmax(sub), sub.shape)
    px = float(x1 + local_idx[1])
    py = float(y1 + local_idx[0])
    return _px_to_deg(px, x_min, x_max, n_pts), _px_to_deg(py, y_min, y_max, n_pts)


def compute_fwhm_area_deg(I: np.ndarray,
                          x_range: tuple, y_range: tuple, n_pts: int,
                          expected_x: float, expected_y: float, window: float = 0.2) -> tuple:
    """面积等效法 FWHM (deg)，在期望位置窗口内计算，避免栅瓣干扰"""
    x_min, x_max = x_range
    y_min, y_max = y_range
    dpx_x = _deg_per_px(x_min, x_max, n_pts)
    dpx_y = _deg_per_px(y_min, y_max, n_pts)
    cx_px = _deg_to_px(expected_x, x_min, x_max, n_pts)
    cy_px = _deg_to_px(expected_y, y_min, y_max, n_pts)
    half_win_x = int(window / dpx_x + 0.5)
    half_win_y = int(window / dpx_y + 0.5)

    rows, cols = I.shape
    x1 = max(0, cx_px - half_win_x)
    x2 = min(cols, cx_px + half_win_x + 1)
    y1 = max(0, cy_px - half_win_y)
    y2 = min(rows, cy_px + half_win_y + 1)

    sub = I[y1:y2, x1:x2]
    peak = np.max(sub)
    mask = sub >= (peak / 2.0)
    area = np.sum(mask)
    radius_px = np.sqrt(area / np.pi)
    fw_x = radius_px * dpx_x
    fw_y = radius_px * dpx_y
    return (fw_x + fw_y) / 2.0, (fw_x + fw_y) / 2.0


def process_one_experiment(wl: str, seed: str, ideal_steered_cache: dict, ideal_metrics: dict, I_ideal_center: dict):
    """处理单个实验，返回所有角度的指标字典"""
    import pickle

    exp_dir = os.path.join(ANALYSIS_DIR, wl, f"seed_{seed}")
    with open(os.path.join(exp_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    pkl_files = [x for x in os.listdir(exp_dir) if x.endswith(".pkl")]
    with open(os.path.join(exp_dir, pkl_files[0]), "rb") as f:
        history = pickle.load(f)

    metrics_arr = history["metrics"]
    best_idx = int(np.argmax(metrics_arr))
    best_phases = history["phases"][best_idx]

    # 阵列 (相位=0 用于计算理想中心光束基准)
    base_df = get_array_config(
        mode=cfg["mode"], n=cfg["n"],
        spacing=cfg["spacing"], wavelength=cfg["wavelength"], omega_0=cfg["omega_0"],
    )

    # 观察屏（覆盖采样点以提高精度，使用不对称屏幕 [-0.1, 0.5]°）
    x_range = SCREEN_X_RANGE
    y_range = SCREEN_Y_RANGE
    n_pts = OVERRIDE_N_PTS
    theta_x = np.linspace(x_range[0], x_range[1], n_pts)
    theta_y = np.linspace(y_range[0], y_range[1], n_pts)
    THETA_X, THETA_Y = np.meshgrid(theta_x, theta_y)
    X_screen = cfg["z_distance"] * np.tan(np.deg2rad(THETA_X))
    Y_screen = cfg["z_distance"] * np.tan(np.deg2rad(THETA_Y))

    analyzer = BeamAnalyzer(angle_limit=(x_range[1] - x_range[0]) / 2.0, n_pts=n_pts)

    # 归一化基准: 理想中心光束 (相位=0)
    I_center_ideal = I_ideal_center[wl]

    # 将优化相位应用到阵列上
    base_df["phase"] = best_phases

    results = {
        "wl": wl,
        "seed": seed,
        "best_iter": best_idx,
        "best_metric": float(metrics_arr[best_idx]),
        "I_center_ideal": I_center_ideal,
        "scans": {},
    }

    # 所有角度（含中心 0,0）
    for sx, sy in SCAN_ANGLES:
        key = f"x{sx:.1f}_y{sy:.1f}"
        if sx == 0.0 and sy == 0.0:
            steered_df = base_df.copy()  # 无偏转
        else:
            steered_df = BeamSteerer.apply_steering(base_df.copy(), sx, sy)
        E = coherent_synthesis_gpu(X_screen, Y_screen, cfg["z_distance"], steered_df, batch_size=BATCH_SIZE)
        I = np.abs(E) ** 2

        px, py = find_peak_deg_windowed(I, x_range, y_range, n_pts, sx, sy)
        fw, _ = compute_fwhm_area_deg(I, x_range, y_range, n_pts, sx, sy)

        ideal_key = (wl, f"{sx:.1f}", f"{sy:.1f}")
        I_ideal = ideal_steered_cache.get(ideal_key)
        im = ideal_metrics.get(ideal_key, {})
        if I_ideal is not None:
            res_steer = analyzer.analyze(I, I_ideal)
            pib = res_steer["pib_ratio"]
            sr = res_steer["sr"]
        else:
            pib = float('nan')
            sr = float('nan')

        results["scans"][key] = {
            "scan_x": sx, "scan_y": sy,
            "peak_x_deg": px, "peak_y_deg": py,
            "pointing_error_x_deg": px - sx,
            "pointing_error_y_deg": py - sy,
            "pointing_error_mag_deg": np.sqrt((px - sx)**2 + (py - sy)**2),
            "peak_intensity_norm": float(np.max(I)) / I_center_ideal,
            "fwhm_deg": fw,
            "pib_ratio": pib,
            "sr": sr,
            # 理想偏转对比
            "ideal_peak_x_deg": im.get("peak_x_deg", float('nan')),
            "ideal_peak_y_deg": im.get("peak_y_deg", float('nan')),
            "ideal_peak_intensity_norm": im.get("peak_intensity", 0.0) / I_center_ideal,
            "ideal_fwhm_deg": im.get("fwhm_deg", float('nan')),
        }

    # 保存单个实验的结果
    out_dir = os.path.join(exp_dir, "steering_scan")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating,)) else x)

    return results


def compute_ideal_steered(wl: str, cfg: dict) -> tuple:
    """预计算理想偏转光束 (无优化相位, 仅偏转); 返回 (cache, I_ideal_center_max, ideal_metrics)"""
    base_df = get_array_config(
        mode=cfg["mode"], n=cfg["n"],
        spacing=cfg["spacing"], wavelength=cfg["wavelength"], omega_0=cfg["omega_0"],
    )
    x_range = SCREEN_X_RANGE
    y_range = SCREEN_Y_RANGE
    n_pts = OVERRIDE_N_PTS
    theta_x = np.linspace(x_range[0], x_range[1], n_pts)
    theta_y = np.linspace(y_range[0], y_range[1], n_pts)
    THETA_X, THETA_Y = np.meshgrid(theta_x, theta_y)
    X_screen = cfg["z_distance"] * np.tan(np.deg2rad(THETA_X))
    Y_screen = cfg["z_distance"] * np.tan(np.deg2rad(THETA_Y))

    cache = {}
    ideal_metrics = {}
    I_ideal_center_max = None
    for sx, sy in SCAN_ANGLES:
        steered_df = BeamSteerer.apply_steering(base_df.copy(), sx, sy)
        E = coherent_synthesis_gpu(X_screen, Y_screen, cfg["z_distance"], steered_df, batch_size=BATCH_SIZE)
        I = np.abs(E) ** 2
        key = (wl, f"{sx:.1f}", f"{sy:.1f}")
        cache[key] = I

        # 理想偏转光束的峰值位置与强度
        px, py = find_peak_deg_windowed(I, x_range, y_range, n_pts, sx, sy)
        fw, _ = compute_fwhm_area_deg(I, x_range, y_range, n_pts, sx, sy)
        ideal_metrics[key] = {
            "peak_x_deg": px, "peak_y_deg": py,
            "peak_intensity": float(np.max(I)),
            "fwhm_deg": fw,
        }
        if sx == 0.0 and sy == 0.0:
            I_ideal_center_max = float(np.max(I))

    return cache, I_ideal_center_max, ideal_metrics


def aggregate_across_seeds(all_results: list):
    """按波长、偏转角汇总统计"""
    # 分组: (wl, angle_key) -> list of scan dicts
    scan_summary = {}

    for r in all_results:
        wl = r["wl"]
        for key, scan in r["scans"].items():
            k = (wl, key)
            if k not in scan_summary:
                scan_summary[k] = []
            scan_summary[k].append(scan)

    # ============================
    # 1. 中心光束 (0,0) 绝对强度统计
    # ============================
    seeds_1p06 = sorted([r for r in all_results if r["wl"] == "1.06um"], key=lambda r: int(r["seed"]))
    seeds_1p55 = sorted([r for r in all_results if r["wl"] == "1.55um"], key=lambda r: int(r["seed"]))
    ic_106 = np.array([r["I_center_ideal"] for r in seeds_1p06])
    ic_155 = np.array([r["I_center_ideal"] for r in seeds_1p55])

    print("\n" + "=" * 80)
    print("  IDEAL CENTER BEAM (phase=0, scan=0,0) — 绝对强度 I_max (归一化基准)")
    print("=" * 80)
    print(f"{'Seed':<10} {'1.06um':>15} {'1.55um':>15}")
    print("-" * 42)
    for i in range(10):
        print(f"{'seed_'+seeds_1p06[i]['seed']:<10} {ic_106[i]:15.6e} {ic_155[i]:15.6e}")
    print("-" * 42)
    print(f"{'mean±std':<10} {ic_106.mean():15.6e}±{ic_106.std(ddof=1):.2e}  {ic_155.mean():15.6e}±{ic_155.std(ddof=1):.2e}")

    # ============================
    # 2. 偏转性能汇总 (10 angles × 2 wavelengths)
    # ============================
    print("\n" + "=" * 120)
    print("  STEERING PERFORMANCE — 目标 vs 实际 (均值 ± 标准差, N=10 seeds)")
    print("=" * 120)

    for wl in ["1.06um", "1.55um"]:
        print(f"\n{'='*110}")
        print(f"  波长: {wl}  (归一化基准 = 理想中心光束 I_max)")
        print(f"{'='*110}")
        print(f"{'Target':<10} {'Opt_x':>8} {'Ideal_x':>8} {'Opt_y':>8} {'Ideal_y':>8} "
              f"{'Err_mag':>8} {'Opt I':>7} {'Ideal I':>7} {'FWHM':>7} {'Ideal FWHM':>8}")
        print("-" * 110)

        for sx, sy in SCAN_ANGLES:
            key = f"x{sx:.1f}_y{sy:.1f}"
            k = (wl, key)
            if k not in scan_summary:
                continue
            seeds = scan_summary[k]

            ax = np.array([s["peak_x_deg"] for s in seeds])
            ay = np.array([s["peak_y_deg"] for s in seeds])
            em = np.array([s["pointing_error_mag_deg"] for s in seeds])
            pi = np.array([s["peak_intensity_norm"] for s in seeds])
            fw = np.array([s["fwhm_deg"] for s in seeds])
            # 理想偏转
            ix = np.array([s.get("ideal_peak_x_deg", float('nan')) for s in seeds])
            iy = np.array([s.get("ideal_peak_y_deg", float('nan')) for s in seeds])
            ipi = np.array([s.get("ideal_peak_intensity_norm", float('nan')) for s in seeds])
            ifw = np.array([s.get("ideal_fwhm_deg", float('nan')) for s in seeds])

            label = f"({sx:.1f},{sy:.1f})"
            print(f"{label:<10} {ax.mean():8.4f} {ix.mean():8.4f} {ay.mean():8.4f} {iy.mean():8.4f} "
                  f"{em.mean():8.4f} {pi.mean():7.4f} {ipi.mean():7.4f} {fw.mean():7.5f} {ifw.mean():8.5f}")

    # ============================
    # 3. 保存
    # ============================
    os.makedirs(OUT_DIR, exist_ok=True)
    summary_json = {
        "center_beam": {
            "1.06um": {"I_center_ideal_mean": float(ic_106.mean()), "I_center_ideal_std": float(ic_106.std(ddof=1))},
            "1.55um": {"I_center_ideal_mean": float(ic_155.mean()), "I_center_ideal_std": float(ic_155.std(ddof=1))},
        },
        "steering": {}
    }
    for (wl, key), seeds in scan_summary.items():
        ax = np.array([s["peak_x_deg"] for s in seeds])
        ay = np.array([s["peak_y_deg"] for s in seeds])
        ex = np.array([s["pointing_error_x_deg"] for s in seeds])
        ey = np.array([s["pointing_error_y_deg"] for s in seeds])
        pi = np.array([s["peak_intensity_norm"] for s in seeds])
        fw = np.array([s["fwhm_deg"] for s in seeds])
        ix = np.array([s.get("ideal_peak_x_deg", float('nan')) for s in seeds])
        iy = np.array([s.get("ideal_peak_y_deg", float('nan')) for s in seeds])
        ipi = np.array([s.get("ideal_peak_intensity_norm", float('nan')) for s in seeds])
        ifw = np.array([s.get("ideal_fwhm_deg", float('nan')) for s in seeds])
        sk = f"{wl}/{key}"
        summary_json["steering"][sk] = {
            "wl": wl, "target": key, "n_seeds": len(seeds),
            "optimized": {
                "peak_x": {"mean": float(ax.mean()), "std": float(ax.std(ddof=1))},
                "peak_y": {"mean": float(ay.mean()), "std": float(ay.std(ddof=1))},
                "error_x": {"mean": float(ex.mean()), "std": float(ex.std(ddof=1))},
                "error_y": {"mean": float(ey.mean()), "std": float(ey.std(ddof=1))},
                "peak_intensity_norm": {"mean": float(pi.mean()), "std": float(pi.std(ddof=1))},
                "fwhm_deg": {"mean": float(fw.mean()), "std": float(fw.std(ddof=1))},
            },
            "ideal": {
                "peak_x": {"mean": float(ix.mean()), "std": float(ix.std(ddof=1))},
                "peak_y": {"mean": float(iy.mean()), "std": float(iy.std(ddof=1))},
                "peak_intensity_norm": {"mean": float(ipi.mean()), "std": float(ipi.std(ddof=1))},
                "fwhm_deg": {"mean": float(ifw.mean()), "std": float(ifw.std(ddof=1))},
            }
        }
    with open(os.path.join(OUT_DIR, "steering_summary.json"), "w") as f:
        json.dump(summary_json, f, indent=2)

    return scan_summary


def main():
    # 收集所有实验
    all_results = []
    ideal_cache = {}  # (wl, sx, sy) -> I_ideal
    ideal_metrics_all = {}  # (wl, sx_sy) -> metrics
    I_ideal_center = {}  # wl -> I_ideal_center_max

    for wl in os.listdir(ANALYSIS_DIR):
        wl_dir = os.path.join(ANALYSIS_DIR, wl)
        if not os.path.isdir(wl_dir):
            continue

        # 读取第一个 seed 的 config 用于生成理想偏转光束
        seeds = sorted([d for d in os.listdir(wl_dir) if d.startswith("seed_")],
                       key=lambda x: int(x.replace("seed_", "")))
        if seeds:
            with open(os.path.join(wl_dir, seeds[0], "config.json"), "r") as f:
                sample_cfg = json.load(f)
            print(f"\n预计算 {wl} 理想偏转光束...")
            cache, ic, im = compute_ideal_steered(wl, sample_cfg)
            ideal_cache.update(cache)
            ideal_metrics_all.update(im)
            I_ideal_center[wl] = ic

        for seed_dir in seeds:
            seed = seed_dir.replace("seed_", "")
            print(f"\n处理: {wl} / seed_{seed}")
            r = process_one_experiment(wl, seed, ideal_cache, ideal_metrics_all, I_ideal_center)
            all_results.append(r)

    # 汇总
    print(f"\n\n共处理 {len(all_results)} 个实验，开始汇总...")
    aggregate_across_seeds(all_results)
    print(f"\n汇总结果已保存至: {OUT_DIR}")


if __name__ == "__main__":
    main()
