import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
import os
import numpy as np

from matplotlib.ticker import AutoMinorLocator
from scipy.signal import find_peaks

# ====================== 全局配置 ======================

try:
    from config import default_cfg as cfg
    figure_size = cfg.figure_size
except ImportError:
    figure_size = (12, 10)
    print("未找到config模块，使用默认figure_size:", figure_size)

from visualization.style import setup_publication_style

setup_publication_style()
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 2D + 1D 完全对齐组合图（推荐论文版）
# ============================================================

def plot_beam_combined_2d_1d_mark(
        I_norm,
        angle_limit,
        results,
        title_suffix,
        save_path,

        show_bucket=False,
        show_grid=False,
        show_main_lobe=False,

        show_main_lobe_angle=True,
        show_sidelobe_info=True,

        height_scale=1.8
):
    """
    论文级：
    1. 上图严格正方形
    2. 上下x轴严格对齐
    3. colorbar 轻量化（Optica / Nature Photonics 风格）
    4. 极致紧凑布局
    """

    cmap = "viridis"
    lim = float(angle_limit)
    extent = (-lim, lim, -lim, lim)

    combined_figsize = (
        figure_size[0],
        figure_size[1] * height_scale
    )

    # ============================================================
    # GridSpec - 关键修改在这里
    # ============================================================

    fig = plt.figure(
        figsize=combined_figsize,
        dpi=600
    )

    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1, 0.028],   # ← 重点缩小
        height_ratios=[1, 1],
        hspace=0.30,
        wspace=0.015               # ← 重点缩小
    )

    ax_2d = fig.add_subplot(gs[0, 0])
    ax_1d = fig.add_subplot(gs[1, 0], sharex=ax_2d)
    cax = fig.add_subplot(gs[0, 1])

    # 右下角空白占位
    ax_blank = fig.add_subplot(gs[1, 1])
    ax_blank.axis('off')

    # ============================================================
    # 2D 图
    # ============================================================

    im = ax_2d.imshow(
        I_norm,
        extent=extent,
        cmap=cmap,
        origin='lower',
        interpolation='nearest',
        aspect='equal'
    )

    if show_grid:
        ax_2d.grid(True, color='white', alpha=0.15, linestyle='--', linewidth=0.8)

    # bucket 圆
    if show_bucket:
        raw = results['raw_pixels']
        deg_per_px = (2.0 * lim) / (I_norm.shape[0] - 1)
        bucket_radius_deg = float(raw['bucket_radius']) * deg_per_px
        cx_deg, cy_deg = results['center_deg']

        circle = patches.Circle(
            (cx_deg, cy_deg), bucket_radius_deg,
            edgecolor='red', facecolor='none', linestyle='--', linewidth=2
        )
        ax_2d.add_patch(circle)
        ax_2d.text(
            cx_deg, cy_deg + bucket_radius_deg + 0.01 * lim,
            'Bucket', color='red', fontsize=28, ha='center'
        )

    # 主瓣方框
    if show_main_lobe:
        cx_deg, cy_deg = results['center_deg']
        x_span = ax_2d.get_xlim()[1] - ax_2d.get_xlim()[0]
        y_span = ax_2d.get_ylim()[1] - ax_2d.get_ylim()[0]

        box_width = 0.05 * x_span
        box_height = 0.05 * y_span

        rect = patches.Rectangle(
            (cx_deg - box_width/2, cy_deg - box_height/2),
            box_width, box_height,
            linewidth=2, edgecolor='red', facecolor='none'
        )
        ax_2d.add_patch(rect)
        ax_2d.text(
            cx_deg, cy_deg + box_height/2 + 0.01 * y_span,
            'Main Lobe', color='red', fontsize=28, ha='center'
        )

    # ============================================================
    # 2D 坐标轴
    # ============================================================

    ticks = np.linspace(-lim, lim, 5)

    ax_2d.set_ylabel(r'$\theta_y$ (deg)', fontsize=28, labelpad=10)
    ax_2d.set_yticks(ticks)
    ax_2d.set_yticklabels([f"{t:.1f}" for t in ticks], fontsize=24)

    ax_2d.tick_params(which='both', direction='in')
    ax_2d.tick_params(which='major', length=8, width=1.5, color='white')
    ax_2d.tick_params(which='minor', length=5, width=1.2, color='white')

    ax_2d.xaxis.set_minor_locator(AutoMinorLocator())
    ax_2d.yaxis.set_minor_locator(AutoMinorLocator())

    plt.setp(ax_2d.get_xticklabels(), visible=False)

    # ============================================================
    # Colorbar - 优化后样式
    # ============================================================

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([0, 0.5, 1.0])

    cbar.ax.tick_params(
        labelsize=18,          # ← 缩小
        direction='in',
        length=3,
        width=0.8
    )

    cbar.outline.set_visible(False)   # ← 去掉外框，更现代

    # ============================================================
    # 强制上下图对齐
    # ============================================================

    pos2d = ax_2d.get_position()
    pos1d = ax_1d.get_position()
    ax_1d.set_position((
        pos2d.x0,
        pos1d.y0,
        pos2d.width,
        pos1d.height
    ))

    # ============================================================
    # 1D 剖面（保持不变）
    # ============================================================

    rows, cols = I_norm.shape
    theta_axis = np.linspace(-angle_limit, angle_limit, cols)
    _, cy_px = results['raw_pixels']['center']
    row_idx = int(np.clip(round(cy_px), 0, rows - 1))

    profile = I_norm[row_idx, :]

    # 主瓣、FWHM、旁瓣计算（保持你原来的逻辑）
    main_idx = np.argmax(profile)
    main_theta = theta_axis[main_idx]
    main_max = profile[main_idx]

    half_max = main_max / 2
    left_idx = np.where(profile[:main_idx] <= half_max)[0]
    right_idx = np.where(profile[main_idx:] <= half_max)[0]

    left_fwhm = theta_axis[left_idx[-1]] if len(left_idx) > 0 else theta_axis[0]
    right_fwhm = theta_axis[main_idx + right_idx[0]] if len(right_idx) > 0 else theta_axis[-1]

    # 旁瓣检测
    peaks, properties = find_peaks(profile, height=0.05)
    sidelobe_peaks = [p for p in peaks if p != main_idx]

    max_sidelobe_val = max_sidelobe_theta = rel_sidelobe = None
    if len(sidelobe_peaks) > 0:
        sidelobe_vals = profile[sidelobe_peaks]
        max_sidelobe_idx = np.argmax(sidelobe_vals)
        max_sidelobe_val = sidelobe_vals[max_sidelobe_idx]
        max_sidelobe_theta = theta_axis[sidelobe_peaks[max_sidelobe_idx]]
        rel_sidelobe = max_sidelobe_val / main_max

    # 绘图部分（保持原样）
    ax_1d.plot(theta_axis, profile, color='#1f78b4', linewidth=2.5)

    # FWHM 标注
    arrow_y = main_max * 0.5
    extend = angle_limit / 10
    ax_1d.annotate('', xy=(left_fwhm, arrow_y), xytext=(left_fwhm - extend, arrow_y),
                   arrowprops=dict(arrowstyle='->', color='black', lw=2))
    ax_1d.annotate('', xy=(right_fwhm, arrow_y), xytext=(right_fwhm + extend, arrow_y),
                   arrowprops=dict(arrowstyle='->', color='black', lw=2))
    ax_1d.text(right_fwhm + extend, arrow_y + 0.05, 'FWHM',
               fontsize=20, ha='left', va='center')

    # 旁瓣标注
    if max_sidelobe_val is not None:
        ax_1d.plot(max_sidelobe_theta, max_sidelobe_val, 'ko')
        text = (f"Sidelobe\n{rel_sidelobe:.2f}@{max_sidelobe_theta:.2f}°" 
                if show_sidelobe_info else "Sidelobe")
        ha = 'left' if max_sidelobe_theta < main_theta else 'right'
        offset = extend / 2 if ha == 'left' else -extend / 2
        ax_1d.text(max_sidelobe_theta + offset, max_sidelobe_val, text,
                   fontsize=18, ha=ha, va='top')

    # 主瓣标注
    ax_1d.plot(main_theta, main_max, 'ko')
    text = (f"Main Lobe\n@{main_theta:.2f}°" if show_main_lobe_angle else "Main Lobe")
    ax_1d.text(main_theta + extend/2, main_max, text,
               fontsize=18, ha='left', va='top')

    # 1D 坐标轴
    ax_1d.set_xlabel(r'$\theta_x$ (deg)', fontsize=28, labelpad=10)
    ax_1d.set_ylabel('Normalized Intensity', fontsize=28)
    ax_1d.set_xlim(-lim, lim)
    ax_1d.set_ylim(-0.05, 1.05)
    ax_1d.set_xticks(ticks)
    ax_1d.set_xticklabels([f"{t:.1f}" for t in ticks], fontsize=24)

    ax_1d.tick_params(axis='both', labelsize=24)
    ax_1d.tick_params(which='major', direction='in', length=8)
    ax_1d.tick_params(which='minor', direction='in', length=4)

    ax_1d.xaxis.set_minor_locator(AutoMinorLocator())
    ax_1d.yaxis.set_minor_locator(AutoMinorLocator())
    ax_1d.grid(True, which='both', linestyle=':', alpha=0.4)

    # ============================================================
    # 保存
    # ============================================================

    os.makedirs(save_path, exist_ok=True)
    base_name = f"Beam_Combined_Marked_{title_suffix}"

    plt.savefig(os.path.join(save_path, base_name + ".png"), dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(save_path, base_name + ".pdf"), format='pdf', bbox_inches='tight')
    plt.close(fig)