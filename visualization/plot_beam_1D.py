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

color_short_wavelength = '#1f78b4'  # 顶刊常用蓝色
color_long_wavelength = '#e31a1c'   # 顶刊常用红色


def plot_beam_1d_pro(I_norm, angle_limit, results, title_suffix, save_path):

    color = color_short_wavelength if cfg.wavelength < 1.2e-6 else color_long_wavelength

    rows, cols = I_norm.shape
    theta_axis = np.linspace(-angle_limit, angle_limit, cols)
    
    _, cy_px = results['raw_pixels']['center']
    row_idx = int(np.clip(round(cy_px), 0, rows - 1))
    profile = I_norm[row_idx, :]
    
    fig, ax = plt.subplots(figsize=figure_size)
    ax.plot(theta_axis, profile, color=color, linewidth=2.5)
    
    ax.grid(True, which='both', linestyle=':', alpha=0.4)
    ax.set_xlabel(r'$\theta_x$ (deg)', fontsize=28)
    ax.set_ylabel('Normalized Intensity', fontsize=28)
    ax.set_xlim(-angle_limit, angle_limit)
    ax.set_ylim(-0.05, 1.05)

    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)
    
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='minor', direction='in', length=4)
    ax.tick_params(which='major', direction='in', length=8)
    
    # # 旋转横坐标刻度45°
    # for tick in ax.get_xticklabels():
    #     tick.set_rotation(45)

    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, f"Profile_1D_{title_suffix}.png"), dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(save_path, f"Profile_1D_{title_suffix}.pdf"), format='pdf', bbox_inches='tight')
    plt.close(fig)


def plot_beam_1d_pro_mark(I_norm, angle_limit, results, title_suffix, save_path, show_main_lobe_angle=True, show_gratinglobe_info=True):

    color = color_short_wavelength if cfg.wavelength < 1.2e-6 else color_long_wavelength

    rows, cols = I_norm.shape
    theta_axis = np.linspace(-angle_limit, angle_limit, cols)
    _, cy_px = results['raw_pixels']['center']
    row_idx = int(np.clip(round(cy_px), 0, rows - 1))
    profile = I_norm[row_idx, :]
    
    main_idx = np.argmax(profile)
    main_theta = theta_axis[main_idx]
    main_max = profile[main_idx]
    
    half_max = main_max / 2
    left_idx = np.where(profile[:main_idx] <= half_max)[0]
    right_idx = np.where(profile[main_idx:] <= half_max)[0]
    left_fwhm = theta_axis[left_idx[-1]] if len(left_idx) > 0 else theta_axis[0]
    right_fwhm = theta_axis[main_idx + right_idx[0]] if len(right_idx) > 0 else theta_axis[-1]
    
    peaks, properties = find_peaks(profile, height=0.05)
    gratinglobe_peaks = [p for p in peaks if p != main_idx]
    gratinglobe_thetas = theta_axis[gratinglobe_peaks]
    gratinglobe_vals = profile[gratinglobe_peaks]
    if len(gratinglobe_vals) > 0:
        max_gratinglobe_idx = np.argmax(gratinglobe_vals)
        max_gratinglobe_val = gratinglobe_vals[max_gratinglobe_idx]
        max_gratinglobe_theta = gratinglobe_thetas[max_gratinglobe_idx]
        rel_gratinglobe = max_gratinglobe_val / main_max
    else:
        max_gratinglobe_val = None
        max_gratinglobe_theta = None
        rel_gratinglobe = None

    fig, ax = plt.subplots(figsize=figure_size)
    ax.plot(theta_axis, profile, color=color, linewidth=2.5, label='Beam Profile')
    
    arrow_y = main_max * 0.5  
    extend = angle_limit / 10
    ax.annotate('', xy=(left_fwhm, arrow_y), xytext=(left_fwhm-extend, arrow_y), arrowprops=dict(arrowstyle='->', color='black', lw=2))
    ax.annotate('', xy=(right_fwhm, arrow_y), xytext=(right_fwhm+extend, arrow_y), arrowprops=dict(arrowstyle='->', color='black', lw=2))
    ax.text(right_fwhm + extend, arrow_y+0.05, 'FWHM', color='black', fontsize=20, ha='left', va='center')


    if max_gratinglobe_val is not None and max_gratinglobe_theta is not None:
        ax.plot(max_gratinglobe_theta, max_gratinglobe_val, 'ko', label=f'Grating Lobe {rel_gratinglobe:.2f}')
        if show_gratinglobe_info:
            if max_gratinglobe_theta < main_theta:
                ax.text(max_gratinglobe_theta + extend/2, max_gratinglobe_val, f"Grating Lobe\n{rel_gratinglobe:.2f}@{max_gratinglobe_theta:.2f}°", ha='left', va='top', fontsize=18)
            else:
                ax.text(max_gratinglobe_theta - extend/2, max_gratinglobe_val, f"Grating Lobe\n{rel_gratinglobe:.2f}@{max_gratinglobe_theta:.2f}°", ha='right', va='top', fontsize=18)
        else:
            if max_gratinglobe_theta < main_theta:
                ax.text(max_gratinglobe_theta + extend/2, max_gratinglobe_val, f"Grating Lobe", ha='left', va='top', fontsize=18)
            else:
                ax.text(max_gratinglobe_theta - extend/2, max_gratinglobe_val, f"Grating Lobe", ha='right', va='top', fontsize=18)


    ax.plot(main_theta, main_max, 'ko', label='Main Lobe')
    if not show_main_lobe_angle:
        ax.text(main_theta + extend/2, main_max, f'Main Lobe', color='black', fontsize=18, ha='left', va='top')
    else:
        ax.text(main_theta + extend/2, main_max, f'Main Lobe\n@{main_theta:.2f}°', color='black', fontsize=18, ha='left', va='top')


    ax.grid(True, which='both', linestyle=':', alpha=0.4)
    ax.set_xlabel(r'$\theta_x$ (deg)', fontsize=28)
    ax.set_ylabel('Normalized Intensity', fontsize=28)
    ax.set_xlim(-angle_limit, angle_limit)
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='minor', direction='in', length=4)
    ax.tick_params(which='major', direction='in', length=8)

    # # 横坐标刻度旋转45°
    # for tick in ax.get_xticklabels():
    #     tick.set_rotation(45)

    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, f"Profile_1D_with_Markers_{title_suffix}.png"), dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(save_path, f"Profile_1D_with_Markers_{title_suffix}.pdf"), format='pdf', bbox_inches='tight')
    plt.close(fig)



def plot_beam_1d_comparison(profiles_dict, angle_limit, 
                           results, title_suffix, save_path):
    """
    符合顶刊风格的 1D 波束剖面对比图
    """
    first_array = next(iter(profiles_dict.values()))
    rows, cols = first_array.shape
    theta_axis = np.linspace(-angle_limit, angle_limit, cols)
    
    _, cy_px = results['raw_pixels']['center']
    row_idx = int(np.clip(round(cy_px), 0, rows - 1))

    fig, ax = plt.subplots(figsize=figure_size)
    
    # 顶刊常用高对比颜色
    colors = ['#1f78b4', '#e31a1c', '#33a02c', '#6a3d9a']   # 蓝、红、绿、紫
    
    for i, (label, I_norm) in enumerate(profiles_dict.items()):
        profile = I_norm[row_idx, :]
        
        color = colors[i % len(colors)]
        
        # 两条曲线时全部实线，三条以上再区分
        if len(profiles_dict) <= 2:
            linestyle = '-'
            linewidth = 2.8
        else:
            linestyle = ['-', '--', '-.'][i % 3]
            linewidth = 2.5
            
        ax.plot(theta_axis, profile, 
                color=color, 
                linewidth=linewidth, 
                linestyle=linestyle,
                label=label)

    ax.grid(True, which='both', linestyle=':', alpha=0.35)
    ax.set_xlabel(r'$\theta_x$ (deg)', fontsize=28)
    ax.set_ylabel('Normalized Intensity', fontsize=28)
    ax.set_xlim(-angle_limit, angle_limit)
    ax.set_ylim(-0.05, 1.05)

    ax.tick_params(axis='both', labelsize=24, direction='in', length=6)
    ax.tick_params(which='minor', direction='in', length=3)
    
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    
    ax.legend(fontsize=20, loc='upper right', frameon=True, fancybox=True, shadow=False)
    
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, f"Profile_1D_Comparison_{title_suffix}.png"),
                dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(save_path, f"Profile_1D_Comparison_{title_suffix}.pdf"),
                format='pdf', bbox_inches='tight')
    plt.close(fig)


def plot_beam_1d_multiple(I_norm_dict, angle_limit, save_path, title_suffix, label_list=None):
    """Plot multiple 1D beam profiles on the same axes.

    Args:
        I_norm_dict: dict mapping key -> 2D normalized intensity array
        angle_limit: observation angle range (deg)
        save_path: output directory
        title_suffix: filename suffix
        label_list: optional list of legend label strings (must match dict order)
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    theta_axis = np.linspace(-angle_limit, angle_limit, next(iter(I_norm_dict.values())).shape[1])

    colors = plt.get_cmap("viridis")(np.linspace(0, 1, len(I_norm_dict)))
    labels = label_list if label_list is not None else [f'N={k}' for k in I_norm_dict.keys()]
    for i, (key, I_norm) in enumerate(I_norm_dict.items()):
        row_idx = I_norm.shape[0] // 2
        profile = I_norm[row_idx, :]
        ax.plot(theta_axis, profile, color=colors[i], linewidth=2.5, label=labels[i])

    ax.grid(True, which='both', linestyle=':', alpha=0.4)
    ax.set_xlabel(r'$\theta_x$ (deg)', fontsize=28)
    ax.set_ylabel('Normalized Intensity', fontsize=28)
    ax.set_xlim(-angle_limit, angle_limit)
    ax.set_ylim(-0.05, 1.05)

    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='minor', direction='in', length=4)
    ax.tick_params(which='major', direction='in', length=8)

    ax.legend(fontsize=18)

    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, f"Profile_1D_multiple_{title_suffix}.png"), dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(save_path, f"Profile_1D_multiple_{title_suffix}.pdf"), format='pdf', bbox_inches='tight')
    plt.close(fig)