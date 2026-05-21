import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from scipy.signal import find_peaks
import matplotlib.patches as patches

from config import default_cfg as cfg
from visualization.style import setup_publication_style

setup_publication_style()


figure_size = cfg.figure_size


color_map_short = 'viridis'
color_map_long = 'plasma'


color_mark_short = '#e31a1c'   # 顶刊常用红
color_mark_long = 'white'


def plot_beam_2d_pro(I_norm, results, angle_limit, title_suffix, save_path,
                     show_bucket=True, show_main_lobe=False, show_main_lobe_label=True,
                     main_lobe_center=None):
    """
    绘制二维光束分布，支持bucket圆圈、主瓣方框。

    参数:
        I_norm: 2D归一化光强数组
        results: 分析结果字典，需包含 'center_deg' 和 'raw_pixels'
        angle_limit: 观察角度范围 (deg)
        title_suffix: 保存文件名后缀
        save_path: 保存路径
        show_bucket: 是否显示 bucket 圆圈
        show_main_lobe: 是否显示主瓣方框
        show_main_lobe_label: 是否显示 "Main Lobe" 文字（需要 show_main_lobe=True）
        main_lobe_center: 主瓣方框中心 (deg_x, deg_y)，None=使用 results['center_deg']
    """

    color_map = color_map_short if cfg.wavelength < 1.2e-6 else color_map_long
    color_mark = color_mark_short if cfg.wavelength <1.2e-6 else color_mark_long

    cmap = color_map
    fig, ax = plt.subplots(figsize=figure_size)
    lim = float(angle_limit)
    extent = (-lim, lim, -lim, lim)

    # 绘制光强图
    im = ax.imshow(I_norm, extent=extent, cmap=cmap, origin='lower', interpolation='bicubic')

    rows, cols = I_norm.shape
    deg_per_px = (2.0 * lim) / (cols - 1)

    # 主瓣方框中心：优先使用传入的理论偏转角，否则用 results 的质心
    if main_lobe_center is not None:
        lobe_cx_deg, lobe_cy_deg = main_lobe_center
    else:
        lobe_cx_deg, lobe_cy_deg = results['center_deg']

    # bucket 圆圈
    if show_bucket:
        raw = results['raw_pixels']
        bucket_radius_deg = float(raw['bucket_radius']) * deg_per_px
        cx_deg, cy_deg = results['center_deg']

        circle = patches.Circle((cx_deg, cy_deg), bucket_radius_deg,
                                edgecolor=color_mark, facecolor='none',
                                linestyle='--', linewidth=2)
        ax.add_patch(circle)
        ax.text(cx_deg, cy_deg + bucket_radius_deg + 0.01*lim, 'Bucket', color=color_mark, fontsize=28, ha='center')

    # 主瓣方框
    if show_main_lobe:
        x_span = 2 * lim
        y_span = 2 * lim
        box_width = 0.05 * x_span
        box_height = 0.05 * y_span

        rect = patches.Rectangle(
            (lobe_cx_deg - box_width/2, lobe_cy_deg - box_height/2),
            box_width,
            box_height,
            linewidth=2,
            edgecolor=color_mark,
            facecolor='none'
        )
        ax.add_patch(rect)
        if show_main_lobe_label:
            ax.text(lobe_cx_deg, lobe_cy_deg + box_height/2 + 0.01*y_span,
                    'Main Lobe', color=color_mark, fontsize=28, ha='center')

    # 坐标轴细节
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='both', direction='in')
    ax.tick_params(which='minor', length=5, width=1.5, color='white')
    ax.tick_params(which='major', length=8, width=1.5, color='white')

    ax.set_xlabel(r'$\theta_x$ (deg)', labelpad=10, fontsize=28)
    ax.set_ylabel(r'$\theta_y$ (deg)', labelpad=10, fontsize=28)

    ticks = np.linspace(-lim, lim, 5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"{t:.1f}" for t in ticks], fontsize=24, rotation=45)
    ax.set_yticklabels([f"{t:.1f}" for t in ticks], fontsize=24)

    # 颜色条
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=24, direction='in', length=5, width=1)
    cbar.set_label('Normalized Intensity', fontsize=28, labelpad=15)

    # 保存文件
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, f"Beam_2D_{title_suffix}.png"), dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(save_path, f"Beam_2D_{title_suffix}.pdf"), format='pdf', bbox_inches='tight')
    plt.close(fig)
