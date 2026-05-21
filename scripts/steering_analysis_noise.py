"""
动态噪声 SPGD 偏转性能分析：
1. 对每个 seed，从稳态区采样 10 个相位 (iter 1000-1900, 间隔100) + argmax 参考
2. 每个相位仿真 10 个偏转角 + 中心光束
3. 先 seed 内平均 → 再跨 seed 汇总均值±方差

输出: analysis/spgd_with_noise/steering_analysis/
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

ANALYSIS_DIR = os.path.join(PROJECT_ROOT, "analysis", "spgd_with_noise")
OUT_DIR = os.path.join(ANALYSIS_DIR, "steering_analysis")

# 稳态采样参数
STEADY_START = 1000       # 稳态起始迭代
STEADY_SAMPLES = 10       # 采样数
STEADY_INTERVAL = 100     # 采样间隔

OVERRIDE_N_PTS = 1024  # 覆盖实验配置的 N_pts，提高采样精度
SCREEN_X_RANGE = (-0.1, 0.5)  # 观察屏 x 范围 (deg)
SCREEN_Y_RANGE = (-0.1, 0.5)  # 观察屏 y 范围 (deg)
BATCH_SIZE = 8  # GPU 元素分批，降低显存峰值

SCAN_ANGLES = [
    (0.0, 0.0),
    (0.1, 0.0), (0.2, 0.0), (0.3, 0.0),
    (0.0, 0.1), (0.0, 0.2), (0.0, 0.3),
    (0.1, 0.1), (0.2, 0.2), (0.3, 0.3),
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


def compute_one_phase_scan(base_df, best_phases, cfg, X_screen, Y_screen, THETA_X, THETA_Y,
                           I_center_ideal, ideal_steered_cache, ideal_metrics, analyzer,
                           x_range, y_range, n_pts, wl):
    """对单个相位计算所有 10 个角度的扫描指标 (含理想对比)"""
    base_df["phase"] = best_phases
    results = {}
    for sx, sy in SCAN_ANGLES:
        key = f"x{sx:.1f}_y{sy:.1f}"
        if sx == 0.0 and sy == 0.0:
            steered_df = base_df.copy()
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

        results[key] = {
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
    return results


def process_one_experiment(wl: str, seed: str, ideal_steered_cache: dict, ideal_metrics: dict, I_ideal_center: dict):
    """处理一个实验：采样多个稳态相位，返回 seed 内平均值"""
    import pickle

    exp_dir = os.path.join(ANALYSIS_DIR, wl, f"seed_{seed}")
    with open(os.path.join(exp_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    pkl_files = [x for x in os.listdir(exp_dir) if x.endswith(".pkl")]
    with open(os.path.join(exp_dir, pkl_files[0]), "rb") as f:
        history = pickle.load(f)

    metrics_arr = history["metrics"]
    phases_history = history["phases"]
    n_iter = len(metrics_arr)

    # 基础阵列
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

    # 归一化基准: 理想中心光束 (phase=0)
    I_center_ideal = I_ideal_center[wl]

    # 确定采样迭代索引
    best_idx = int(np.argmax(metrics_arr))
    sample_indices = list(range(STEADY_START, n_iter, STEADY_INTERVAL))
    # 确保至少 STEADY_SAMPLES 个
    if len(sample_indices) > STEADY_SAMPLES:
        sample_indices = sample_indices[-STEADY_SAMPLES:]

    # 对每个采样相位计算扫描
    all_sample_scans = {}  # angle_key -> list of dicts
    for si in sample_indices:
        phase = phases_history[si]
        scans = compute_one_phase_scan(
            base_df.copy(), phase, cfg, X_screen, Y_screen, THETA_X, THETA_Y,
            I_center_ideal, ideal_steered_cache, ideal_metrics, analyzer, x_range, y_range, n_pts, wl
        )
        for key, val in scans.items():
            if key not in all_sample_scans:
                all_sample_scans[key] = []
            all_sample_scans[key].append(val)

    # argmax 作为参考
    best_phase = phases_history[best_idx]
    best_scans = compute_one_phase_scan(
        base_df.copy(), best_phase, cfg, X_screen, Y_screen, THETA_X, THETA_Y,
        I_center_ideal, ideal_steered_cache, ideal_metrics, analyzer, x_range, y_range, n_pts, wl
    )

    # ---- seed 内汇总 ----
    seed_summary = {
        "wl": wl, "seed": seed,
        "n_iter": n_iter, "best_iter": best_idx,
        "best_metric": float(metrics_arr[best_idx]),
        "I_center_ideal": I_center_ideal,
        "sample_indices": sample_indices,
        "best_phase_scans": best_scans,
        "steady_scans": {},
    }

    for key, scans in all_sample_scans.items():
        ax = np.array([s["peak_x_deg"] for s in scans])
        ay = np.array([s["peak_y_deg"] for s in scans])
        ex = np.array([s["pointing_error_x_deg"] for s in scans])
        ey = np.array([s["pointing_error_y_deg"] for s in scans])
        em = np.array([s["pointing_error_mag_deg"] for s in scans])
        pi = np.array([s["peak_intensity_norm"] for s in scans])
        fw = np.array([s["fwhm_deg"] for s in scans])
        pib = np.array([s["pib_ratio"] for s in scans])
        sr = np.array([s["sr"] for s in scans])
        # 理想值 (所有稳态样本的理想值相同)
        ix = scans[0].get("ideal_peak_x_deg", float('nan'))
        iy = scans[0].get("ideal_peak_y_deg", float('nan'))
        ipi = scans[0].get("ideal_peak_intensity_norm", float('nan'))
        ifw = scans[0].get("ideal_fwhm_deg", float('nan'))

        seed_summary["steady_scans"][key] = {
            "scan_x": scans[0]["scan_x"], "scan_y": scans[0]["scan_y"],
            "n_samples": len(scans),
            # 优化值
            "peak_x_deg": {"mean": float(ax.mean()), "std": float(ax.std(ddof=1))},
            "peak_y_deg": {"mean": float(ay.mean()), "std": float(ay.std(ddof=1))},
            "pointing_error_x_deg": {"mean": float(ex.mean()), "std": float(ex.std(ddof=1))},
            "pointing_error_y_deg": {"mean": float(ey.mean()), "std": float(ey.std(ddof=1))},
            "pointing_error_mag_deg": {"mean": float(em.mean()), "std": float(em.std(ddof=1))},
            "peak_intensity_norm": {"mean": float(pi.mean()), "std": float(pi.std(ddof=1))},
            "fwhm_deg": {"mean": float(fw.mean()), "std": float(fw.std(ddof=1))},
            "pib_ratio": {"mean": float(np.nanmean(pib)), "std": float(np.nanstd(pib))},
            "sr": {"mean": float(np.nanmean(sr)), "std": float(np.nanstd(sr))},
            # 理想偏转对比
            "ideal_peak_x_deg": ix,
            "ideal_peak_y_deg": iy,
            "ideal_peak_intensity_norm": ipi,
            "ideal_fwhm_deg": ifw,
        }

    # 保存单个实验
    out_dir = os.path.join(exp_dir, "steering_scan")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "seed_summary.json"), "w") as f:
        json.dump(seed_summary, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating,)) else x)

    return seed_summary

    # 保存单个实验
    out_dir = os.path.join(exp_dir, "steering_scan")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "seed_summary.json"), "w") as f:
        json.dump(seed_summary, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating,)) else x)

    return seed_summary


def compute_ideal_steered(wl: str, cfg: dict) -> tuple:
    """预计算理想偏转光束 (无噪声, 无优化, 仅偏转); 返回 (cache, I_ideal_center_max, ideal_metrics)"""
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


def aggregate_across_seeds(all_summaries: list):
    """按波长、偏转角汇总统计"""

    # 按波长分组
    summaries_by_wl = {"1.06um": [], "1.55um": []}
    for s in all_summaries:
        summaries_by_wl[s["wl"]].append(s)

    # ============================
    # 1. 理想中心光束绝对强度 (归一化基准)
    # ============================
    print("\n" + "=" * 80)
    print("  IDEAL CENTER BEAM (phase=0) — 绝对强度 I_max (归一化基准)")
    print("=" * 80)
    for wl in ["1.06um", "1.55um"]:
        ic = np.array([s["I_center_ideal"] for s in summaries_by_wl[wl]])
        print(f"\n{wl}:  {ic[0]:.6e}  (所有 seed 相同)")
        print(f"  mean±std:  {ic.mean():.6e} ± {ic.std(ddof=1):.2e}")

    # ============================
    # 2. 稳态偏转性能汇总
    # ============================
    print("\n" + "=" * 120)
    print("  STEERING PERFORMANCE (稳态采样, N=10 seeds)")
    print("  每个 seed 内平均 {0} 个稳态相位 (iter {1}-{2}, 间隔{3})".format(
        STEADY_SAMPLES, STEADY_START,
        STEADY_START + STEADY_SAMPLES * STEADY_INTERVAL,
        STEADY_INTERVAL))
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
            seed_means_x, seed_means_y, seed_means_em = [], [], []
            seed_means_pi, seed_means_fw = [], []
            seed_ideal_pi, seed_ideal_fw = [], []
            ideal_x, ideal_y = None, None

            for s in summaries_by_wl[wl]:
                if key in s["steady_scans"]:
                    sc = s["steady_scans"][key]
                    seed_means_x.append(sc["peak_x_deg"]["mean"])
                    seed_means_y.append(sc["peak_y_deg"]["mean"])
                    seed_means_em.append(sc["pointing_error_mag_deg"]["mean"])
                    seed_means_pi.append(sc["peak_intensity_norm"]["mean"])
                    seed_means_fw.append(sc["fwhm_deg"]["mean"])
                    seed_ideal_pi.append(sc.get("ideal_peak_intensity_norm", float('nan')))
                    seed_ideal_fw.append(sc.get("ideal_fwhm_deg", float('nan')))
                    if ideal_x is None:
                        ideal_x = sc.get("ideal_peak_x_deg", float('nan'))
                        ideal_y = sc.get("ideal_peak_y_deg", float('nan'))

            ax = np.array(seed_means_x)
            ay = np.array(seed_means_y)
            em = np.array(seed_means_em)
            pi = np.array(seed_means_pi)
            fw = np.array(seed_means_fw)
            ipi = np.array(seed_ideal_pi)
            ifw = np.array(seed_ideal_fw)

            label = f"({sx:.1f},{sy:.1f})"
            print(f"{label:<10} {ax.mean():8.4f} {ideal_x:8.4f} {ay.mean():8.4f} {ideal_y:8.4f} "
                  f"{em.mean():8.4f} {pi.mean():7.4f} {ipi.mean():7.4f} {fw.mean():7.5f} {ifw.mean():8.5f}")

    # ============================
    # 3. argmax vs 稳态对比
    # ============================
    print("\n" + "=" * 90)
    print("  ARGMAX vs STEADY-STATE — 指向误差幅值 (deg)")
    print("=" * 90)
    for wl in ["1.06um", "1.55um"]:
        print(f"\n{':-'*40}")
        print(f"  波长: {wl}")
        print(f"  {'Target':<14} {'argmax_err':>10} {'steady_err':>10}")
        print(f"  {'-'*36}")
        for sx, sy in SCAN_ANGLES:
            key = f"x{sx:.1f}_y{sy:.1f}"
            best_ems = []
            steady_ems = []
            for s in summaries_by_wl[wl]:
                if key in s["best_phase_scans"]:
                    best_ems.append(s["best_phase_scans"][key]["pointing_error_mag_deg"])
                if key in s["steady_scans"]:
                    steady_ems.append(s["steady_scans"][key]["pointing_error_mag_deg"]["mean"])
            if best_ems and steady_ems:
                label = f"({sx:.1f},{sy:.1f})"
                print(f"  {label:<14} {np.mean(best_ems):10.4f} {np.mean(steady_ems):10.4f}")

    # ============================
    # 4. 保存汇总 JSON
    # ============================
    os.makedirs(OUT_DIR, exist_ok=True)
    summary_json = {
        "params": {
            "steady_start": STEADY_START,
            "steady_samples": STEADY_SAMPLES,
            "steady_interval": STEADY_INTERVAL,
        },
        "center_beam": {},
        "steering": {},
    }

    for wl in ["1.06um", "1.55um"]:
        ic = np.array([s["I_center_ideal"] for s in summaries_by_wl[wl]])
        summary_json["center_beam"][wl] = {
            "I_center_ideal_mean": float(ic.mean()),
            "I_center_ideal_std": float(ic.std(ddof=1)),
        }

        for sx, sy in SCAN_ANGLES:
            key = f"x{sx:.1f}_y{sy:.1f}"
            sm = {"x": [], "y": [], "em": [], "pi": [], "fw": [],
                  "ix": None, "iy": None, "ipi": [], "ifw": []}
            for s in summaries_by_wl[wl]:
                if key in s["steady_scans"]:
                    sc = s["steady_scans"][key]
                    sm["x"].append(sc["peak_x_deg"]["mean"])
                    sm["y"].append(sc["peak_y_deg"]["mean"])
                    sm["em"].append(sc["pointing_error_mag_deg"]["mean"])
                    sm["pi"].append(sc["peak_intensity_norm"]["mean"])
                    sm["fw"].append(sc["fwhm_deg"]["mean"])
                    sm["ipi"].append(sc.get("ideal_peak_intensity_norm", float('nan')))
                    sm["ifw"].append(sc.get("ideal_fwhm_deg", float('nan')))
                    if sm["ix"] is None:
                        sm["ix"] = sc.get("ideal_peak_x_deg", float('nan'))
                        sm["iy"] = sc.get("ideal_peak_y_deg", float('nan'))
            ax = np.array(sm["x"]); ay = np.array(sm["y"]); aem = np.array(sm["em"])
            api = np.array(sm["pi"]); afw = np.array(sm["fw"])
            aipi = np.array(sm["ipi"]); aifw = np.array(sm["ifw"])

            sk = f"{wl}/{key}"
            summary_json["steering"][sk] = {
                "wl": wl, "target": key, "n_seeds": len(sm["x"]),
                "optimized": {
                    "peak_x": {"mean": float(ax.mean()), "std": float(ax.std(ddof=1))},
                    "peak_y": {"mean": float(ay.mean()), "std": float(ay.std(ddof=1))},
                    "pointing_error_mag": {"mean": float(aem.mean()), "std": float(aem.std(ddof=1))},
                    "peak_intensity_norm": {"mean": float(api.mean()), "std": float(api.std(ddof=1))},
                    "fwhm_deg": {"mean": float(afw.mean()), "std": float(afw.std(ddof=1))},
                },
                "ideal": {
                    "peak_x": sm["ix"],
                    "peak_y": sm["iy"],
                    "peak_intensity_norm": {"mean": float(aipi.mean()), "std": float(aipi.std(ddof=1))},
                    "fwhm_deg": {"mean": float(aifw.mean()), "std": float(aifw.std(ddof=1))},
                }
            }

    with open(os.path.join(OUT_DIR, "steering_summary.json"), "w") as f:
        json.dump(summary_json, f, indent=2)

    return summary_json


def main():
    all_summaries = []
    ideal_cache = {}
    ideal_metrics_all = {}
    I_ideal_center = {}

    for wl in os.listdir(ANALYSIS_DIR):
        wl_dir = os.path.join(ANALYSIS_DIR, wl)
        if not os.path.isdir(wl_dir):
            continue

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
            print(f"\n处理: {wl} / seed_{seed} (稳态采样 {STEADY_SAMPLES} 个相位)...")
            s = process_one_experiment(wl, seed, ideal_cache, ideal_metrics_all, I_ideal_center)
            all_summaries.append(s)

    print(f"\n\n共处理 {len(all_summaries)} 个实验，开始汇总...")
    aggregate_across_seeds(all_summaries)
    print(f"\n汇总结果已保存至: {OUT_DIR}")


if __name__ == "__main__":
    main()
