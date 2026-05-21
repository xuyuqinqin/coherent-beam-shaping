import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.ticker import AutoMinorLocator

from config import default_cfg as cfg


from visualization.style import setup_publication_style

setup_publication_style()


def plot_convergence_trend(history, target_val, save_path, basename="04_Convergence_Trend"):
    """
    单次 SPGD 实验的收敛曲线（供 single_run_analysis 调用）
    """
    metrics = history['metrics']
    metrics_best_sofar = history['best_metrics']
    iters = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=cfg.figure_size)

    ax.plot(iters, metrics, color='#1f78b4', linewidth=1.5, label='SPGD iterate')
    ax.plot(iters, metrics_best_sofar, color='#ff7f00', alpha=0.75,
            linewidth=2.0, label='Best achieved')
    ax.axhline(y=target_val, color='#333333', linestyle='--', linewidth=1.5,
               alpha=0.7, label=f'Target ({target_val})')

    ax.set_xlabel('Iteration', fontsize=28)
    ax.set_ylabel(r'PIB Ratio ($P_{bucket} / P_{ideal}$)', fontsize=28)
    ax.set_xlim(0, len(metrics) - 1)
    ax.set_ylim(-0.05, 1.00)

    ax.grid(True, linestyle='--', linewidth=0.4, alpha=0.25, color='#aaaaaa')
    ax.legend(loc='lower right', frameon=True, shadow=False,
              fontsize=20, edgecolor='#cccccc',
              borderpad=0.6, labelspacing=0.3, handlelength=2.0)
    ax.tick_params(axis='both', labelsize=24)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='major', direction='in', length=6, width=0.8)
    ax.tick_params(which='minor', direction='in', length=3, width=0.6)

    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    os.makedirs(save_path, exist_ok=True)
    plt.tight_layout(pad=0.8)
    plt.savefig(os.path.join(save_path, f"{basename}.png"),
                dpi=600, bbox_inches='tight', facecolor='white')
    plt.savefig(os.path.join(save_path, f"{basename}.pdf"),
                format='pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════
# 论文 Figure 1：SPGD 收敛曲线（顶刊画法）
#   个体实验细线淡色铺底 + 均值粗线 + ±SEM 半透明带
#   每个波长 × scan 3 张图
# ═══════════════════════════════════════════════════════════════

COLOR_STATIC  = '#1f78b4'
COLOR_DYNAMIC = '#e31a1c'

INDIVIDUAL_ALPHA = 0.18
INDIVIDUAL_LW    = 0.50
MEAN_LW          = 3.5
SEM_ALPHA        = 0.18
TARGET_PIB       = 0.95


# ─── Figure 1a: 对比图（静态噪声 + 动态噪声） ───

def plot_convergence_comparison(res_static, res_dynamic, wavelength, scan_label, save_path):
    if res_static is None and res_dynamic is None:
        return

    fig, ax = plt.subplots(figsize=cfg.figure_size)
    max_iter = _common_setup(ax, res_static, res_dynamic)
    iters = np.arange(max_iter)

    if res_static is not None:
        _draw_one_condition(ax, iters, res_static['metrics_array'],
                            COLOR_STATIC, 'SPGD (static)')
    if res_dynamic is not None:
        _draw_one_condition(ax, iters, res_dynamic['metrics_array'],
                            COLOR_DYNAMIC, 'SPGD (dynamic)')

    ax.axhline(y=TARGET_PIB, color='#333333', linestyle='--', linewidth=1.5,
               alpha=0.7, label=f'Target ({TARGET_PIB})')
    _draw_legend(ax)
    wl_tag = _wl_tag(wavelength)
    _save_fig(fig, save_path, f"Fig1a_Compare_wl_{wl_tag}_{scan_label}")


# ─── Figure 1b / 1c: 单条件图 ───

def plot_convergence_single(res, wavelength, condition, scan_label, save_path):
    if res is None:
        return
    color = COLOR_STATIC if condition == 'static' else COLOR_DYNAMIC
    label = 'SPGD (static)' if condition == 'static' else 'SPGD (dynamic)'

    fig, ax = plt.subplots(figsize=cfg.figure_size)
    max_iter = _common_setup(ax, res, None)
    iters = np.arange(max_iter)

    _draw_one_condition(ax, iters, res['metrics_array'], color, label)

    ax.axhline(y=TARGET_PIB, color='#333333', linestyle='--', linewidth=1.5,
               alpha=0.7, label=f'Target ({TARGET_PIB})')
    _draw_legend(ax)
    wl_tag = _wl_tag(wavelength)
    cond_tag = 'Static' if condition == 'static' else 'Dynamic'
    _save_fig(fig, save_path, f"Fig1{chr(98 if condition == 'static' else 99)}_{cond_tag}_wl_{wl_tag}_{scan_label}")


# ═══════════════════════════════════════════════════════════════
# 内部共用函数
# ═══════════════════════════════════════════════════════════════

def _common_setup(ax, *results):
    max_iter = 0
    for r in results:
        if r is not None:
            max_iter = max(max_iter, r['metrics_array'].shape[1])

    ax.set_xlabel('Iteration', fontsize=28)
    ax.set_ylabel(r'PIB Ratio ($P_{bucket} / P_{ideal}$)', fontsize=28)
    ax.set_xlim(0, max_iter - 1)
    ax.set_ylim(-0.05, 1.00)

    ax.grid(True, linestyle='--', linewidth=0.4, alpha=0.25, color='#aaaaaa')
    ax.tick_params(axis='both', labelsize=24)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='major', direction='in', length=6, width=0.8)
    ax.tick_params(which='minor', direction='in', length=3, width=0.6)

    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    return max_iter


def _draw_one_condition(ax, iters, metrics_array, color, label):
    n_runs, n_iters = metrics_array.shape
    x = iters[:n_iters]

    # ① 个体实验细线淡色铺底
    for i in range(n_runs):
        y = metrics_array[i, :]
        if np.all(np.isnan(y)):
            continue
        ax.plot(x, y, color=color, linewidth=INDIVIDUAL_LW,
                alpha=INDIVIDUAL_ALPHA, rasterized=True)

    # ② 均值粗线
    mean = np.nanmean(metrics_array, axis=0)
    ax.plot(x, mean, color=color, linewidth=MEAN_LW, label=label, zorder=10)

    # ③ ±1σ 半透明带
    std = np.nanstd(metrics_array, axis=0)
    ax.fill_between(x, mean - std, mean + std, color=color,
                    alpha=SEM_ALPHA, linewidth=0, zorder=5)


def _draw_legend(ax):
    ax.legend(loc='lower right', frameon=True, shadow=False,
              fontsize=20, edgecolor='#cccccc',
              borderpad=0.6, labelspacing=0.3, handlelength=2.0)


def _wl_tag(wavelength):
    return f"{wavelength:.2f}um".replace('.', '_')


def _save_fig(fig, save_path, basename):
    os.makedirs(save_path, exist_ok=True)
    plt.tight_layout(pad=0.8)
    fig.savefig(os.path.join(save_path, f"{basename}.png"),
                dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(save_path, f"{basename}.pdf"),
                format='pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════
# 跨波长汇总数据结构
#   all_results: { wavelength: {'static': res | None, 'dynamic': res | None} }
# ═══════════════════════════════════════════════════════════════

BAR_WIDTH = 0.35


def _collect_wavelengths(all_results):
    """返回按波长排序的列表"""
    return sorted(all_results.keys())
