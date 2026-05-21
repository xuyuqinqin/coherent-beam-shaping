"""
Peak Intensity & Recovery Efficiency — 顶刊风格
从 steering_summary.json 读取数据，每条件一张独立图

图1: Peak Intensity — 理论值 vs 优化值
  理论值（Ideal）: 实线 + 空心圆 ○
  优化值（Optimized）: 实心圆 ● + error bar (±1σ)

图2: Recovery Efficiency η = PIB_opt / PIB_ideal
  理想恢复线 η = 1.0
  η 值 + error bar (误差传播: σ_η = σ_opt / ideal)
"""

import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import AutoMinorLocator

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import default_cfg as cfg

# ─── 顶刊风格全局设置 ───
from visualization.style import setup_publication_style

setup_publication_style()

# ─── 配色 (viridis) ───
COLOR_1064 = '#35b779'   # viridis — 1064nm
COLOR_1550 = '#3b528b'   # viridis — 1550nm
COLOR_IDEAL = '#222222'  # 近黑 — 理论值

# ─── 标记样式 ───
MARKER_SIZE = 12
MARKER_SIZE_IDEAL = 13
ERROR_CAP_SIZE = 5
ERROR_LW = 1.8
LINE_WIDTH = 3.0
LINE_WIDTH_IDEAL = 2.5

# ─── 输出 ───
ANALYSIS_DIR = os.path.join(PROJECT_ROOT, "analysis")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "analysis", "figures", "peak_intensity")
OUTPUT_DIR_ETA = os.path.join(PROJECT_ROOT, "analysis", "figures", "recovery_efficiency")
OUTPUT_DIR_POINTING = os.path.join(PROJECT_ROOT, "analysis", "figures", "pointing_error")

# ─── 扫描分类 ───
CENTER_KEYS = ["x0.0_y0.0"]
XSCAN_KEYS  = ["x0.1_y0.0", "x0.2_y0.0", "x0.3_y0.0"]
YSCAN_KEYS  = ["x0.0_y0.1", "x0.0_y0.2", "x0.0_y0.3"]
DIAG_KEYS   = ["x0.1_y0.1", "x0.2_y0.2", "x0.3_y0.3"]

def _scan_category(key):
    if key in CENTER_KEYS: return 'Center'
    if key in XSCAN_KEYS:  return 'X-scan'
    if key in YSCAN_KEYS:  return 'Y-scan'
    if key in DIAG_KEYS:   return 'Diagonal'
    return None

SCAN_MARKERS = {'Center': 's', 'X-scan': 'o', 'Y-scan': '^', 'Diagonal': 'D'}
SCAN_SIZES   = {'Center': 11, 'X-scan': 9, 'Y-scan': 9, 'Diagonal': 9}
# Jitter: 极小人为偏移，纯视觉分离，不改变数据含义
SCAN_JITTER  = {'Center': (0, 0), 'X-scan': (-0.0003, 0), 'Y-scan': (+0.0003, 0), 'Diagonal': (0, +0.0003)}

# ─── 数据路径 ───
STATIC_JSON = os.path.join(ANALYSIS_DIR, "spgd", "steering_analysis", "steering_summary.json")
DYNAMIC_JSON = os.path.join(ANALYSIS_DIR, "spgd_with_noise", "steering_analysis", "steering_summary.json")

# ─── 角度排序: 中心 → x方向 → y方向 → 对角线 ───
ANGLE_ORDER = [
    "x0.0_y0.0",
    "x0.1_y0.0", "x0.2_y0.0", "x0.3_y0.0",
    "x0.0_y0.1", "x0.0_y0.2", "x0.0_y0.3",
    "x0.1_y0.1", "x0.2_y0.2", "x0.3_y0.3",
]

# ─── X 轴标签 ───
ANGLE_LABELS = {
    "x0.0_y0.0":  "(0, 0)",
    "x0.1_y0.0":  "(0.1, 0)",
    "x0.2_y0.0":  "(0.2, 0)",
    "x0.3_y0.0":  "(0.3, 0)",
    "x0.0_y0.1":  "(0, 0.1)",
    "x0.0_y0.2":  "(0, 0.2)",
    "x0.0_y0.3":  "(0, 0.3)",
    "x0.1_y0.1":  "(0.1, 0.1)",
    "x0.2_y0.2":  "(0.2, 0.2)",
    "x0.3_y0.3":  "(0.3, 0.3)",
}


def load_data(json_path, wavelength, angle_order):
    """从 JSON 提取一波长的 peak_intensity_norm 数据"""
    with open(json_path, 'r') as f:
        data = json.load(f)

    labels = []
    ideal_means = []
    opt_means = []
    opt_stds = []

    for key in angle_order:
        full_key = f"{wavelength}/{key}"
        entry = data["steering"].get(full_key)
        if entry is None:
            continue

        labels.append(ANGLE_LABELS.get(key, key))

        ide = entry["ideal"]["peak_intensity_norm"]
        ide_val = ide["mean"] if isinstance(ide, dict) else ide
        ideal_means.append(float(ide_val))

        opt = entry["optimized"]["peak_intensity_norm"]
        opt_means.append(float(opt["mean"]))
        opt_stds.append(float(opt["std"]))

    return labels, np.array(ideal_means), np.array(opt_means), np.array(opt_stds)


def plot_one_condition(ax, x, ideal, opt_mean, opt_std, color, label_ideal, label_opt):
    """在一张图中画 Ideal + Optimized 两条线"""
    # 理论值：实线 + 空心圆
    ax.plot(x, ideal, color=COLOR_IDEAL, linewidth=LINE_WIDTH_IDEAL,
            marker='o', markerfacecolor='white', markeredgecolor=COLOR_IDEAL,
            markeredgewidth=2.0, markersize=MARKER_SIZE_IDEAL,
            label=label_ideal, zorder=5)

    # 优化值：实线 + 实心圆 + error bar
    ax.errorbar(x, opt_mean, yerr=opt_std,
                color=color, linewidth=LINE_WIDTH,
                marker='o', markerfacecolor=color, markeredgecolor=color,
                markersize=MARKER_SIZE, capsize=ERROR_CAP_SIZE,
                capthick=ERROR_LW, elinewidth=ERROR_LW,
                label=label_opt, zorder=10)


def setup_axes(ax, x_labels, wavelength_label, condition_label):
    """统一的坐标轴样式设置"""
    n = len(x_labels)
    x_idx = np.arange(n)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels, fontsize=24, rotation=30, ha='right')
    ax.set_xlim(-0.4, n - 0.4)

    ax.set_xlabel('Target Steering Angle ' + r'$(\theta_x, \theta_y)$ / deg',
                  fontsize=28, labelpad=12)
    ax.set_ylabel('Normalized Peak Intensity', fontsize=28, labelpad=12)

    # 刻度
    ax.tick_params(axis='both', labelsize=24)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='major', direction='in', length=6, width=0.8)
    ax.tick_params(which='minor', direction='in', length=3, width=0.6)

    # 网格
    ax.grid(True, linestyle='--', linewidth=0.4, alpha=0.25, color='#aaaaaa')

    # 去掉上右边框
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    # Y 轴范围
    ax.set_ylim(0.75, 1.07)

    # 图例
    ax.legend(loc='lower left', frameon=True, shadow=False,
              fontsize=20, edgecolor='#cccccc',
              borderpad=0.6, labelspacing=0.3, handlelength=2.0)


def save_figure(fig, basename):
    """保存 PNG + PDF"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.tight_layout(pad=0.8)
    fig.savefig(os.path.join(OUTPUT_DIR, f"{basename}.png"),
                dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(OUTPUT_DIR, f"{basename}.pdf"),
                format='pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  → {basename}.png / .pdf")


def make_figure(wavelength, condition, json_path, color):
    """画一张完整的 Peak Intensity 对比图"""
    labels, ideal, opt_mean, opt_std = load_data(json_path, wavelength, ANGLE_ORDER)
    x_idx = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=cfg.figure_size)

    cond_label = 'SPGD (Static)' if condition == 'static' else 'SPGD (Dynamic)'
    plot_one_condition(ax, x_idx, ideal, opt_mean, opt_std, color,
                       label_ideal='Ideal (Theory)',
                       label_opt=cond_label)

    wl_display = wavelength.replace("um", " μm")
    setup_axes(ax, labels, wl_display, cond_label)

    wl_tag = wavelength.replace("um", "").replace(".", "p")
    basename = f"Fig1_PeakIntensity_{condition}_{wl_tag}"
    save_figure(fig, basename)


# ═══════════════════════════════════════════════════════════════
#  Recovery Efficiency η
# ═══════════════════════════════════════════════════════════════

ETA_YLIM = (0.78, 1.04)


def make_eta_figure(wavelength, condition, json_path, color):
    """画 Recovery Efficiency η = PIB_opt / PIB_ideal"""
    labels, ideal, opt_mean, opt_std = load_data(json_path, wavelength, ANGLE_ORDER)
    x_idx = np.arange(len(labels))

    # η = opt / ideal
    eta = opt_mean / ideal
    eta_std = opt_std / ideal   # 误差传播: ideal 为常数

    fig, ax = plt.subplots(figsize=cfg.figure_size)

    # 理想恢复线 η = 1.0
    ax.axhline(y=1.0, color=COLOR_IDEAL, linestyle='--', linewidth=LINE_WIDTH_IDEAL,
               alpha=0.7, label=r'$\eta = 1$ (Ideal)', zorder=3)

    cond_label = 'SPGD (Static)' if condition == 'static' else 'SPGD (Dynamic)'

    # η 值: 实线 + 实心圆 + error bar
    ax.errorbar(x_idx, eta, yerr=eta_std,
                color=color, linewidth=LINE_WIDTH,
                marker='o', markerfacecolor=color, markeredgecolor=color,
                markersize=MARKER_SIZE, capsize=ERROR_CAP_SIZE,
                capthick=ERROR_LW, elinewidth=ERROR_LW,
                label=cond_label, zorder=10)

    # 坐标轴
    n = len(labels)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels, fontsize=24, rotation=30, ha='right')
    ax.set_xlim(-0.4, n - 0.4)

    ax.set_xlabel('Target Steering Angle ' + r'$(\theta_x, \theta_y)$ / deg',
                  fontsize=28, labelpad=12)
    ax.set_ylabel(r'Recovery Efficiency $\eta$', fontsize=28, labelpad=12)

    ax.tick_params(axis='both', labelsize=24)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='major', direction='in', length=6, width=0.8)
    ax.tick_params(which='minor', direction='in', length=3, width=0.6)

    ax.grid(True, linestyle='--', linewidth=0.4, alpha=0.25, color='#aaaaaa')

    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    ax.set_ylim(*ETA_YLIM)

    ax.legend(loc='lower left', frameon=True, shadow=False,
              fontsize=20, edgecolor='#cccccc',
              borderpad=0.6, labelspacing=0.3, handlelength=2.0)

    wl_tag = wavelength.replace("um", "").replace(".", "p")
    basename = f"Fig2_RecoveryEfficiency_{condition}_{wl_tag}"
    _save_efficiency_figure(fig, basename)


def _save_efficiency_figure(fig, basename):
    """保存 Recovery Efficiency 图"""
    os.makedirs(OUTPUT_DIR_ETA, exist_ok=True)
    fig.tight_layout(pad=0.8)
    fig.savefig(os.path.join(OUTPUT_DIR_ETA, f"{basename}.png"),
                dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(OUTPUT_DIR_ETA, f"{basename}.pdf"),
                format='pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  → {basename}.png / .pdf")


# ═══════════════════════════════════════════════════════════════
#  Pointing Error Scatter
# ═══════════════════════════════════════════════════════════════

def load_pointing_data(json_path, wavelength, angle_order):
    """提取 error_x, error_y (mean ± std)"""
    with open(json_path, 'r') as f:
        data = json.load(f)

    results = []
    for key in angle_order:
        full_key = f"{wavelength}/{key}"
        entry = data["steering"].get(full_key)
        if entry is None:
            continue

        opt = entry["optimized"]
        # static 用 error_x/error_y, dynamic 用 peak_x/y 减 target
        if "error_x" in opt:
            ex_mean = float(opt["error_x"]["mean"])
            ex_std  = float(opt["error_x"]["std"])
            ey_mean = float(opt["error_y"]["mean"])
            ey_std  = float(opt["error_y"]["std"])
        else:
            # fallback: peak - target
            tx, ty = _parse_target(key)
            ex_mean = float(opt["peak_x"]["mean"]) - tx
            ex_std  = float(opt["peak_x"]["std"])
            ey_mean = float(opt["peak_y"]["mean"]) - ty
            ey_std  = float(opt["peak_y"]["std"])

        label = ANGLE_LABELS.get(key, key)
        cat = _scan_category(key)
        results.append((key, label, cat, ex_mean, ex_std, ey_mean, ey_std))

    return results


def _parse_target(key):
    """从 'x0.1_y0.2' 解析目标角度"""
    parts = key.split('_')
    tx = float(parts[0][1:])
    ty = float(parts[1][1:])
    return tx, ty


def make_pointing_figure(wavelength, condition, json_path, color):
    """2D 指向误差散点图：viridis colorbar 映射偏转角大小 + 十字误差棒"""
    entries = load_pointing_data(json_path, wavelength, ANGLE_ORDER)

    fig, ax = plt.subplots(figsize=(9, 9))

    # 计算每个角度对应的偏转大小 |θ| = sqrt(tx² + ty²)
    angles_mag = []
    for e in entries:
        tx, ty = _parse_target(e[0])
        angles_mag.append(np.sqrt(tx ** 2 + ty ** 2))

    amag = np.array(angles_mag)
    norm = plt.Normalize(vmin=0, vmax=amag.max())
    smap = plt.cm.ScalarMappable(norm=norm, cmap='viridis')

    for i, e in enumerate(entries):
        x = e[3]; y = e[5]
        sx = e[4]; sy = e[6]
        c = smap.to_rgba(amag[i])

        ax.errorbar([x], [y], xerr=[sx], yerr=[sy],
                    fmt='o', color=c,
                    markerfacecolor='white', markeredgecolor=c,
                    markersize=10, capsize=3, capthick=1.4,
                    elinewidth=1.4, markeredgewidth=1.8,
                    alpha=0.85, zorder=10)

    # 原点
    ax.axhline(y=0, color='#999999', linestyle='--', linewidth=1.0, alpha=0.5, zorder=1)
    ax.axvline(x=0, color='#999999', linestyle='--', linewidth=1.0, alpha=0.5, zorder=1)
    ax.scatter([0], [0], marker='+', color='#333333', s=200, linewidths=2.0, zorder=15)

    # colorbar 映射 |θ|
    cbar = fig.colorbar(smap, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r'Steering Magnitude $|\theta|$ (deg)', fontsize=22, labelpad=12)
    cbar.ax.tick_params(labelsize=18, direction='in', length=4, width=0.8)

    ax.set_xlabel(r'Pointing Error $\varepsilon_x$ (deg)', fontsize=28, labelpad=12)
    ax.set_ylabel(r'Pointing Error $\varepsilon_y$ (deg)', fontsize=28, labelpad=12)

    ax.tick_params(axis='both', labelsize=24)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='major', direction='in', length=6, width=0.8)
    ax.tick_params(which='minor', direction='in', length=3, width=0.6)

    ax.grid(True, linestyle='--', linewidth=0.4, alpha=0.25, color='#aaaaaa')

    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    all_x = [abs(e[3]) + e[4] for e in entries]
    all_y = [abs(e[5]) + e[6] for e in entries]
    lim = max(max(all_x), max(all_y)) * 1.6
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')

    wl_tag = wavelength.replace("um", "").replace(".", "p")
    basename = f"Fig3_PointingError_{condition}_{wl_tag}"
    _save_pointing(fig, basename)


def _save_pointing(fig, basename):
    os.makedirs(OUTPUT_DIR_POINTING, exist_ok=True)
    fig.tight_layout(pad=0.8)
    fig.savefig(os.path.join(OUTPUT_DIR_POINTING, f"{basename}.png"),
                dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(OUTPUT_DIR_POINTING, f"{basename}.pdf"),
                format='pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  → {basename}.png / .pdf")


def main():
    print("Peak Intensity & Recovery Efficiency 对比图")
    print("=" * 60)

    configs = [
        ("1.06um", "static",  STATIC_JSON,  COLOR_1064),
        ("1.06um", "dynamic", DYNAMIC_JSON, COLOR_1064),
        ("1.55um", "static",  STATIC_JSON,  COLOR_1550),
        ("1.55um", "dynamic", DYNAMIC_JSON, COLOR_1550),
    ]

    for wl, cond, jpath, color in configs:
        if not os.path.exists(jpath):
            print(f"  跳过 {wl} {cond}（JSON 不存在）")
            continue
        print(f"  {wl} {cond} ...")
        make_figure(wl, cond, jpath, color)
        make_eta_figure(wl, cond, jpath, color)
        make_pointing_figure(wl, cond, jpath, color)

    print(f"\nPeak Intensity     → {OUTPUT_DIR}")
    print(f"Recovery Efficiency → {OUTPUT_DIR_ETA}")
    print(f"Pointing Error     → {OUTPUT_DIR_POINTING}")


if __name__ == "__main__":
    main()
