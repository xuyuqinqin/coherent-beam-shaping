import os
import pickle
import numpy as np
from visualization.plot_convergence_trend import plot_convergence_trend

# ── 统一输出目录 ──
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "simulation_results", "single_run_reports")


def analyze_single_run(history_file_path, target_val=1.0, output_dir=None):
    """
    读取单个 SPGD 历史 pkl 文件，输出详细分析报告 + 收敛趋势图。

    所有输出集中保存到 output_dir，文件名取自实验文件夹名。
    """
    if output_dir is None:
        output_dir = OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(history_file_path):
        raise FileNotFoundError(f"History file not found: {history_file_path}")

    # 用实验文件夹名作为输出前缀
    exp_name = os.path.basename(os.path.dirname(history_file_path))

    with open(history_file_path, 'rb') as f:
        data = pickle.load(f)

    # ── 收集报告行 ──
    L = []
    sep = "=" * 60
    sub = "-" * 60

    L.append(sep)
    L.append(f"  SPGD Convergence Analysis — Single Run")
    L.append(f"  Experiment: {exp_name}")
    L.append(sep)

    metrics = np.array(data['metrics'], dtype=np.float64)
    best_metrics = np.array(data['best_metrics'], dtype=np.float64)

    initial_metric = metrics[0]
    iteration_metrics = metrics[1:]
    total_iterations = len(iteration_metrics)

    L.append(f"\n  Data file : {os.path.basename(history_file_path)}")
    L.append(f"  Metrics array length : {len(metrics)}")
    L.append(f"  Initial value  (iter 0): {initial_metric:.6f}")
    L.append(f"  Iterations performed  : {total_iterations}")

    # ── 1. Target reached ──
    L.append(f"\n{sub}")
    L.append("  1. Target achievement")
    L.append(sub)

    if initial_metric >= target_val:
        L.append(f"  Initial state (iter 0) already >= target {target_val}")
        L.append(f"  Initial value: {initial_metric:.6f}")
    else:
        reached_mask = iteration_metrics >= target_val
        if np.any(reached_mask):
            reached_iter = np.argmax(reached_mask) + 1
            L.append(f"  First reached target {target_val} at iteration {reached_iter}")
            L.append(f"  Value at that iteration: {iteration_metrics[reached_iter - 1]:.6f}")
        else:
            max_metric = np.max(metrics)
            max_idx = np.argmax(metrics)
            L.append(f"  Target {target_val} NOT reached in {total_iterations} iterations")
            L.append(f"  Global maximum: {max_metric:.6f} at iteration {max_idx}")

    # ── 2. Best-so-far statistics ──
    L.append(f"\n{sub}")
    L.append("  2. Best-so-far statistics")
    L.append(sub)

    max_best = np.max(best_metrics)
    max_best_idx = np.argmax(best_metrics)
    final_best = best_metrics[-1]

    L.append(f"  Maximum best value : {max_best:.6f}  (iteration {max_best_idx})")
    L.append(f"  Final best value   : {final_best:.6f}")

    # ── 3. Improvement factors ──
    L.append(f"\n{sub}")
    L.append("  3. Improvement factors (relative to iteration 0)")
    L.append(sub)

    max_improve = max_best / initial_metric
    final_improve = iteration_metrics[-1] / initial_metric

    L.append(f"  Initial (iter 0)   : {initial_metric:.6f}")
    L.append(f"  Max improvement     : {max_improve:.2f}x")
    L.append(f"  Final improvement   : {final_improve:.2f}x")

    # ── 4. Steady-state ──
    L.append(f"\n{sub}")
    L.append("  4. Steady-state (last 20% iterations)")
    L.append(sub)

    ss_start = int(total_iterations * 0.8)
    steady = iteration_metrics[ss_start:]
    ss_mean = np.mean(steady)
    ss_std = np.std(steady)

    L.append(f"  Range         : iter {ss_start + 1} ~ {total_iterations}")
    L.append(f"  Mean ± Std    : {ss_mean:.6f} ± {ss_std:.6f}")
    L.append(f"  Min / Max     : {np.min(steady):.6f} / {np.max(steady):.6f}")
    L.append(f"  Gap to best   : {max_best - ss_mean:.6f}")
    L.append(f"  Steady factor : {ss_mean / initial_metric:.2f}x")

    # ── 5. Convergence speed ──
    L.append(f"\n{sub}")
    L.append("  5. Convergence speed (% of max best)")
    L.append(sub)

    for th in [0.9, 0.95]:
        conv_mask = best_metrics >= th * max_best
        if np.any(conv_mask):
            conv_idx = np.argmax(conv_mask)
            L.append(f"  Reached {int(th * 100)}% of max best at iteration {conv_idx}")
        else:
            L.append(f"  Did NOT reach {int(th * 100)}% of max best")

    L.append(f"\n{sep}")

    # ── 输出到控制台 + 保存报告 ──
    report = "\n".join(L)
    print(report)

    report_path = os.path.join(output_dir, f"{exp_name}_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    # ── 保存收敛图 ──
    plot_convergence_trend(data, target_val=target_val,
                           save_path=output_dir, basename=exp_name)

    print(f"  Report  → {report_path}")
    print(f"  Figure  → {os.path.join(output_dir, exp_name)}.png/pdf\n")


# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":

    file_list = [
        r"C:\Users\29708\Desktop\仿真第2版\simulation_results\spgd\20260516_124054_spgd_grid_N8_scan_0.20_0.30_d125.0um_1.06um_randomseed_42\optimization_history.pkl",
        r"C:\Users\29708\Desktop\仿真第2版\simulation_results\spgd\20260516_121551_spgd_grid_N8_scan_0.00_0.00_d125.0um_1.06um_randomseed_42\optimization_history.pkl",
        r"C:\Users\29708\Desktop\仿真第2版\simulation_results\spgd\20260516_122811_spgd_grid_N8_scan_0.00_0.00_d125.0um_1.55um_randomseed_42\optimization_history.pkl",
        r"C:\Users\29708\Desktop\仿真第2版\simulation_results\spgd\20260516_125340_spgd_grid_N8_scan_0.20_0.30_d125.0um_1.55um_randomseed_42\optimization_history.pkl",
    ]

    for h in file_list:
        analyze_single_run(h, target_val=0.95)

    print(f"\nAll reports and figures saved to: {OUTPUT_DIR}")
