"""
从 SPGD 优化历史 pkl 中，按指定迭代次数或 metric 条件批量画 2D 光束图。
设计为在脚本内直接操作，手动调用函数。

用法: 直接在脚本底部修改 exp_dir，然后逐步运行/调用函数。
"""

import json
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.factory import get_array_config
from core.models import coherent_synthesis_gpu
from physics.analyzer import BeamAnalyzer
from visualization.plot_beam_2D import plot_beam_2d_pro
from config import default_cfg as cfg_default

# ============================================================
# 全局变量：加载后挂载到这里，方便交互操作
# ============================================================
cfg = None          # dict, 实验配置
history = None      # dict, keys: metrics, best_metrics, iter_times, phases, gaussian_noise_history
analyzer = None     # BeamAnalyzer 实例
base_df = None      # 基础阵列 DataFrame (phase=0)
X_screen = None     # 观察屏 X 坐标 (物理)
Y_screen = None     # 观察屏 Y 坐标 (物理)
exp_dir = None      # 当前加载的实验目录


def load(exp_path: str):
    """
    加载指定实验目录的 config 和历史数据。
    必须先调用此函数，后续函数才能工作。
    """
    global cfg, history, analyzer, base_df, X_screen, Y_screen, exp_dir

    exp_dir = exp_path

    # 读 config.json
    config_path = os.path.join(exp_dir, "config.json")
    with open(config_path, "r") as f:
        cfg = json.load(f)
        cfg_default.wavelength = cfg['wavelength']

    # 读 pkl
    pkl_files = [f for f in os.listdir(exp_dir) if f.endswith(".pkl")]
    if not pkl_files:
        raise FileNotFoundError(f"在 {exp_dir} 中未找到 .pkl 文件")
    pkl_path = os.path.join(exp_dir, pkl_files[0])
    with open(pkl_path, "rb") as f:
        history = pickle.load(f)

    # 初始化分析器
    analyzer = BeamAnalyzer(angle_limit=cfg["angle_limit"], n_pts=cfg["N_pts"])

    # 生成基础阵列 (phase=0，后续 plot 时会替换)
    base_df = get_array_config(
        mode=cfg["mode"], n=cfg["n"],
        spacing=cfg["spacing"], wavelength=cfg["wavelength"], omega_0=cfg["omega_0"],
    )

    # 生成观察屏坐标
    theta_axis = np.linspace(-cfg["angle_limit"], cfg["angle_limit"], cfg["N_pts"])
    THETA_X, THETA_Y = np.meshgrid(theta_axis, theta_axis)
    X_screen = cfg["z_distance"] * np.tan(np.deg2rad(THETA_X))
    Y_screen = cfg["z_distance"] * np.tan(np.deg2rad(THETA_Y))

    print(f"已加载: {exp_dir}")
    print(f"  mode={cfg['mode']}, N={cfg['n']}, d={cfg['spacing']*1e6:.1f}um, "
          f"λ={cfg['wavelength']*1e6:.2f}um, scan=({cfg['scan_x']:.2f}, {cfg['scan_y']:.2f})°")
    print(f"  迭代总数: {len(history['metrics'])}")
    print(f"  metric 范围: [{min(history['metrics']):.4f}, {max(history['metrics']):.4f}]")


def info():
    """打印当前加载的实验概览信息"""
    if history is None:
        print("尚未加载数据，请先调用 load(exp_dir)")
        return
    m = history["metrics"]
    best_idx = int(np.argmax(m))
    worst_idx = int(np.argmin(m))
    print(f"迭代总数: {len(m)}")
    print(f"最佳: iter={best_idx}, metric={m[best_idx]:.4f}")
    print(f"最差: iter={worst_idx}, metric={m[worst_idx]:.4f}")


def find_best() -> int:
    """返回 metric 最高的迭代索引"""
    return int(np.argmax(history["metrics"]))


def find_worst() -> int:
    """返回 metric 最低的迭代索引"""
    return int(np.argmin(history["metrics"]))


def find_above(threshold: float) -> int:
    """返回第一个 metric >= threshold 的迭代索引"""
    for i, m in enumerate(history["metrics"]):
        if m >= threshold:
            return i
    raise ValueError(f"未找到 metric >= {threshold} 的迭代")


def find_below(threshold: float) -> int:
    """返回第一个 metric <= threshold 的迭代索引"""
    for i, m in enumerate(history["metrics"]):
        if m <= threshold:
            return i
    raise ValueError(f"未找到 metric <= {threshold} 的迭代")


def get_phase(iter_idx: int) -> np.ndarray:
    """返回指定迭代的相位数组"""
    return history["phases"][iter_idx]


def get_metric(iter_idx: int) -> float:
    """返回指定迭代的 metric 值"""
    return history["metrics"][iter_idx]


def compute_field(iter_idx: int):
    """
    计算指定迭代的远场复振幅。
    返回 (E_field, I_field, I_norm)
    """
    phases = get_phase(iter_idx)
    df = base_df.copy()
    df["phase"] = phases
    E = coherent_synthesis_gpu(X_screen, Y_screen, cfg["z_distance"], df)
    I = np.abs(E) ** 2
    I_max = np.max(I)
    I_norm = I / I_max if I_max > 0 else I
    return E, I, I_norm


def plot_beam_at_iter(iter_idx: int, output_dir: str = None, show_bucket: bool = True):
    """
    画指定迭代的 2D 光束图。

    参数:
        iter_idx: 迭代索引
        output_dir: 输出目录，默认在实验目录下创建 history_plots/
        show_bucket: 是否显示 bucket 圆圈
    """
    if cfg is None:
        raise RuntimeError("请先调用 load(exp_dir)")

    _, I, I_norm = compute_field(iter_idx)
    metric = get_metric(iter_idx)

    # 分析光束 (以自身为参考)
    results = analyzer.analyze(I, I)

    # 输出目录
    if output_dir is None:
        output_dir = os.path.join(exp_dir, "history_plots")

    os.makedirs(output_dir, exist_ok=True)

    title = f"iter{iter_idx:04d}_metric{metric:.4f}"
    plot_beam_2d_pro(I_norm, results, cfg["angle_limit"], title, output_dir,
                     show_bucket=show_bucket)
    print(f"已保存: {output_dir}/Beam_2D_{title}.png")


def plot_many(iter_indices: list, output_dir: str = None, show_bucket: bool = False):
    """
    批量画多个迭代的 2D 光束图。

    参数:
        iter_indices: 迭代索引列表
        output_dir: 输出目录
        show_bucket: 是否显示 bucket 圆圈
    """
    for idx in iter_indices:
        metric = get_metric(idx)
        print(f"画 iter={idx} (metric={metric:.4f}) ...")
        plot_beam_at_iter(idx, output_dir=output_dir, show_bucket=show_bucket)
    print(f"完成，共 {len(iter_indices)} 张图")


# ============================================================
# 交互操作区：在下方修改参数，逐步运行
# ============================================================
if __name__ == "__main__":
    # 1. 加载实验 (示例：exp_dir = os.path.join(PROJECT_ROOT, "simulation_results", "spgd", "<experiment_folder>"))
    exp_dir = None  # 请替换为实际实验路径
    load(exp_dir)

    # # 2. 查看概览
    # info()

    plot_many([0,100,  200 , 300, 400, 500])

    # 3. 示例：画 metric 最高的那轮 + 第0轮 + 第500轮
    # best_idx = find_best()
    # plot_many([0, 500, best_idx])

    # print("\n准备就绪。可在下方继续调用: plot(idx) / plot_many([...]) / find_best() 等")
