import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
from matplotlib.ticker import AutoMinorLocator

from config import default_cfg as cfg

from visualization.style import setup_publication_style

setup_publication_style()

def plot_array_phase_grid(array_df, save_path, title_suffix="Array_Phase"):
    """
    绘制阵元相位分布，每个阵元一个方格，热度图完整覆盖阵列区域
    - 坐标轴显示 x, y
    - 不显示刻度
    - 颜色条用 π 为单位，使用viridis色板
    - 用灰色格子分隔阵元
    """

    # 提取阵元坐标和相位（完全保留原数据处理逻辑）
    if hasattr(array_df, 'columns'):  # DataFrame
        x = array_df.get('x', array_df.get('x0')).values
        y = array_df.get('y', array_df.get('y0')).values
        phase = array_df['phase'].values
    elif isinstance(array_df, (list, np.ndarray)):
        x = np.array([item.get('x', item.get('x0')) for item in array_df])
        y = np.array([item.get('y', item.get('y0')) for item in array_df])
        phase = np.array([item['phase'] for item in array_df])
    elif isinstance(array_df, dict):
        x = np.array(array_df.get('x', array_df.get('x0')))
        y = np.array(array_df.get('y', array_df.get('y0')))
        phase = np.array(array_df['phase'])
    else:
        raise ValueError("Unsupported array_df type.")

    # 找阵列维度
    unique_x = np.sort(np.unique(x))
    unique_y = np.sort(np.unique(y))
    nx = len(unique_x)
    ny = len(unique_y)

    # 创建网格索引
    xi = np.searchsorted(unique_x, x)
    yi = np.searchsorted(unique_y, y)

    # 构建热度矩阵（支持缺失值，初始化为NaN）
    Z = np.full((ny, nx), np.nan)
    for i in range(len(x)):
        Z[yi[i], xi[i]] = phase[i]

    # 反转矩阵实现origin='lower'效果
    Z = np.flipud(Z)

    # 绘图
    fig, ax = plt.subplots(figsize=(cfg.figure_size[0], cfg.figure_size[0]))
    
    # 显式创建颜色条轴，完全掌控位置和大小
    cbar_ax = fig.add_axes([0.92, 0.15, 0.03, 0.7])
    
    sns.heatmap(
        Z,
        ax=ax,
        cmap='viridis',  # 改为viridis配色
        square=True,
        linewidths=0.8,
        linecolor='gray',
        xticklabels=[],  # 去掉x轴刻度标签
        yticklabels=[],  # 去掉y轴刻度标签
        vmin=0,
        vmax=2*np.pi,
        cbar=True,
        cbar_ax=cbar_ax,
        cbar_kws={
            'ticks': [0, np.pi, 2*np.pi],
        }
    )

    # 坐标轴设置
    ax.set_xlabel("x", fontsize=22)
    ax.set_ylabel("y", fontsize=22)
    ax.tick_params(axis='both', which='both', length=0)  # 去掉刻度线
    ax.set_xticks([])  # 去掉x轴刻度位置
    ax.set_yticks([])  # 去掉y轴刻度位置

    # 颜色条精细设置
    cbar_ax.set_yticklabels([r"$0$", r"$\pi$", r"$2\pi$"], fontsize=16)
    cbar_ax.set_ylabel('Phase', fontsize=20, labelpad=10)
    
    # 隐藏颜色条边框
    for spine in cbar_ax.spines.values():
        spine.set_visible(False)

    # 调整布局，避免颜色条被截断
    plt.subplots_adjust(right=0.88)
    
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, f"{title_suffix}.png"), dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(save_path, f"{title_suffix}.pdf"), format='pdf', bbox_inches='tight')
    plt.close(fig)