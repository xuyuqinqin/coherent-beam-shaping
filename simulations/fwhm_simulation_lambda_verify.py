import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.ticker import AutoMinorLocator
from config import default_cfg as cfg


from visualization.style import setup_publication_style

setup_publication_style()

def plot_fwhm_wavelength_verify():
    """
    根据公式 θ_FWHM ≈ 0.88λ/(Nd cosθ_x^s) 绘制波束宽度随阵元数目的变化曲线
    """

    save_path = cfg.create_output_dir(
        f"fwhm_wavelength_verify"
    )

    wavelengths = [355, 450, 532, 780, 1064, 1550]  # 常用激光波长 nm
    N_range = np.linspace(15, 65, 200)  # 阵元数
    d = 0.14e-3  # 阵元间距 m
    theta_s = 0.0  # 主瓣入射角 rad

    os.makedirs(save_path, exist_ok=True)
    cos_theta_s = np.cos(theta_s)

    # 创建画布
    fig, ax = plt.subplots(figsize=(10, 6), dpi=100)

    # 使用 viridis colormap
    colors = plt.get_cmap("viridis")(np.linspace(0, 1, len(wavelengths)))

    for wavelength_nm, color in zip(wavelengths, colors):
        wavelength_m = wavelength_nm * 1e-9
        fwhm_rad = 0.88 * wavelength_m / (N_range * d * cos_theta_s)
        fwhm_deg = fwhm_rad * 180 / np.pi
        ax.plot(N_range, fwhm_deg, color=color, linewidth=2.5, label=f'{wavelength_nm} nm')

    # --------------------------
    # 图表样式（沿用光强曲线风格）
    # --------------------------
    ax.set_xlabel('Number of Elements', fontsize=28)
    ax.set_ylabel('FWHM (deg)', fontsize=28)
    ax.set_xlim(15, 65)
    ax.set_ylim(0.003, 0.038)

    ax.tick_params(axis='both', labelsize=24)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='minor', direction='in', length=4)
    ax.tick_params(which='major', direction='in', length=8)

    ax.grid(True, which='both', linestyle=':', color='gray', alpha=0.3)
    ax.legend(fontsize=18, loc='upper right', frameon=True, facecolor='white', edgecolor='lightgray')

    # 保存
    plt.savefig(os.path.join(save_path, "fwhm_vs_n.png"), dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(save_path, "fwhm_vs_n.pdf"), format='pdf', bbox_inches='tight')
    plt.close(fig)

    print("Plot complete! Images saved in", save_path)