import numpy as np
import os
from scipy import stats

from history_analysis.analysis import analyze_histories  # type: ignore
from history_analysis.pkl_helper import (
    collect_pkls_grouped_by_wavelength_and_scan,
    deduplicate_histories,
)
from visualization.plot_convergence_trend import (
    plot_convergence_comparison,
    plot_convergence_single,
)


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
root_dir_spgd = os.path.join(PROJECT_ROOT, "simulation_results", "spgd")
root_dir_spgd_noised = os.path.join(PROJECT_ROOT, "simulation_results", "spgd_with_noise")

THRESHOLDS = [0.8, 0.9, 0.95, 0.98]


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

def run_full_analysis(root_dir_static, root_dir_dynamic, save_path=None):
    pkl_static = "optimization_history.pkl"
    pkl_dynamic = "dynamic_noise_optimization_history.pkl"

    data_static = collect_pkls_grouped_by_wavelength_and_scan(root_dir_static, pkl_static)
    data_dynamic = collect_pkls_grouped_by_wavelength_and_scan(root_dir_dynamic, pkl_dynamic)

    if save_path is None:
        save_path = os.path.join(os.path.dirname(root_dir_static), "paper_figures")

    # 收集所有 (wl, scan_x, scan_y) 组合
    all_keys = sorted(set(data_static.keys()) | set(data_dynamic.keys()))
    all_results = {}

    for key in all_keys:
        wl, sx, sy = key
        grp_s = data_static.get(key)
        grp_d = data_dynamic.get(key)

        res_s = _load_and_analyze(grp_s)
        res_d = _load_and_analyze(grp_d)
        grp = grp_s if grp_s is not None else grp_d
        scan_label = grp.scan_label  # type: ignore[union-attr]

        all_results[key] = {
            'static': res_s,
            'dynamic': res_d,
            'scan_label': scan_label,
        }

        if res_s is not None or res_d is not None:
            plot_convergence_comparison(res_s, res_d, wl, scan_label, save_path)
            if res_s is not None:
                plot_convergence_single(res_s, wl, 'static', scan_label, save_path)
            if res_d is not None:
                plot_convergence_single(res_d, wl, 'dynamic', scan_label, save_path)

    # ── 输出论文结果分析 ──
    report = generate_results_report(all_results)
    print(report)

    report_path = os.path.join(save_path, "Results_Analysis_Report.txt")
    os.makedirs(save_path, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"\nReport saved to: {report_path}")
    print(f"Figures saved to: {save_path}")


def _load_and_analyze(group):
    if group is None:
        return None
    histories = deduplicate_histories(group.pkl_files)
    return analyze_histories(histories)


# ═══════════════════════════════════════════════════════════════
# 论文结果分析报告
# ═══════════════════════════════════════════════════════════════

def generate_results_report(all_results):
    lines = []
    sep = "═" * 100
    sub = "─" * 100

    lines.append(sep)
    lines.append("  SPGD Optimization Results — Static vs. Dynamic Noise")
    lines.append(sep)

    keys = sorted(all_results.keys())

    # ── TABLE 1: Per-condition summary ──
    lines.append("")
    lines.append("Table 1.  Per-condition optimization summary")
    lines.append(sub)
    header = (
        f"{'λ (μm)':>8s}  {'Scan':>14s}  {'Condition':>10s}  "
        f"{'N':>4s}  "
        f"{'Init PIB':>14s}  "
        f"{'Final PIB':>18s}  "
        f"{'Δ (Final−Init)':>16s}  "
        f"{'CV':>7s}  "
        f"{'Best PIB':>18s}  "
        f"{'Best−Final':>11s}  "
        f"{'95% Best iter':>16s}  "
        f"{'95% SR':>7s}"
    )
    lines.append(header)
    lines.append(sub)

    for key in keys:
        wl, sx, sy = key
        entry = all_results[key]
        scan_label = entry['scan_label']
        for cond, label in [('static', 'Static'), ('dynamic', 'Dynamic')]:
            r = entry.get(cond)
            if r is None:
                continue
            n = r['num_runs']
            # 初始 PIB（迭代 0）
            init_vals = r['metrics_array'][:, 0]
            init_mean = np.nanmean(init_vals)
            init_std  = np.nanstd(init_vals)
            fm, fs = r['final_mean'], r['final_std']
            delta_pib = fm - init_mean
            cv = r['final_CV']
            bm, bs = r['best_mean'], r['best_std']
            gap = r['best_final_gap_mean']
            r95 = r['reach_95pct_best']
            mi = r95['mean_iters']
            sr = r95['success_rate (%)']

            lines.append(
                f"{wl:8.2f}  {scan_label:>14s}  {label:>10s}  "
                f"{n:4d}  "
                f"{init_mean:.4f} ± {init_std:.4f}  "
                f"{fm:.4f} ± {fs:.4f}  "
                f"{delta_pib:+.4f}        "
                f"{cv:5.1f}%  "
                f"{bm:.4f} ± {bs:.4f}  "
                f"{gap:.4f}    "
                f"{mi:6.1f} (med {r95['median_iters']:5.0f})  "
                f"{sr:5.1f}%"
            )
        lines.append("")

    # ── TABLE 2: Threshold convergence ──
    lines.append(sub)
    lines.append("Table 2.  Threshold convergence success rate (%) and mean iterations")
    lines.append(sub)
    th_header = f"{'λ (μm)':>8s}  {'Scan':>14s}  {'Condition':>10s}  "
    for th in THRESHOLDS:
        th_header += f"{'≥' + str(th):>16s}  "
    lines.append(th_header)
    lines.append(sub)

    for key in keys:
        wl, sx, sy = key
        entry = all_results[key]
        scan_label = entry['scan_label']
        for cond, label in [('static', 'Static'), ('dynamic', 'Dynamic')]:
            r = entry.get(cond)
            if r is None:
                continue
            row = f"{wl:8.2f}  {scan_label:>14s}  {label:>10s}  "
            for th in THRESHOLDS:
                stat = r['threshold_stats'].get(th, {})
                sr = stat.get('success_rate (%)', 0)
                mi = stat.get('mean_iters', '—')
                if mi == 'N/A':
                    row += f"{'—':>16s}  "
                else:
                    row += f"{sr:4.1f}% ({mi:5.0f} it)    "
            lines.append(row)
        lines.append("")

    # ── TABLE 3: Static vs Dynamic comparison ──
    lines.append(sub)
    lines.append("Table 3.  Static vs. Dynamic noise — pairwise comparison")
    lines.append(sub)
    cmp_header = (
        f"{'λ (μm)':>8s}  {'Scan':>14s}  "
        f"{'Δ Final PIB':>14s}  "
        f"{'Degradation':>13s}  "
        f"{'M-W U p-value':>15s}  "
        f"{'Significant':>14s}"
    )
    lines.append(cmp_header)
    lines.append(sub)

    for key in keys:
        entry = all_results[key]
        wl, sx, sy = key
        scan_label = entry['scan_label']
        r_s = entry.get('static')
        r_d = entry.get('dynamic')
        if r_s is None or r_d is None:
            continue

        delta = r_s['final_mean'] - r_d['final_mean']
        degradation = delta / r_s['final_mean'] * 100

        final_s = np.nanmean(r_s['metrics_array'][:, -200:], axis=1)
        final_d = np.nanmean(r_d['metrics_array'][:, -200:], axis=1)
        final_s = final_s[~np.isnan(final_s)]
        final_d = final_d[~np.isnan(final_d)]

        if len(final_s) > 1 and len(final_d) > 1:
            _, p_val = stats.mannwhitneyu(final_s, final_d, alternative='two-sided')
            sig = "Yes (p < 0.05)" if p_val < 0.05 else "No (p >= 0.05)"
            p_str = f"{p_val:.2e}"
        else:
            p_str = "—"
            sig = "—"

        lines.append(
            f"{wl:8.2f}  {scan_label:>14s}  "
            f"{delta:+.4f}      "
            f"{degradation:5.2f}%        "
            f"{p_str:>15s}  "
            f"{sig:>14s}"
        )

    # ── Summary ──
    lines.append("")
    lines.append(sep)
    lines.append("  Summary")
    lines.append(sep)

    for key in keys:
        entry = all_results[key]
        wl, sx, sy = key
        scan_label = entry['scan_label']
        r_s = entry.get('static')
        r_d = entry.get('dynamic')
        if r_s is None or r_d is None:
            continue
        delta = r_s['final_mean'] - r_d['final_mean']
        degradation = delta / r_s['final_mean'] * 100
        final_s = np.nanmean(r_s['metrics_array'][:, -200:], axis=1)
        final_d = np.nanmean(r_d['metrics_array'][:, -200:], axis=1)
        final_s = final_s[~np.isnan(final_s)]
        final_d = final_d[~np.isnan(final_d)]
        p_val = float('nan')
        if len(final_s) > 1 and len(final_d) > 1:
            _, p_val = stats.mannwhitneyu(final_s, final_d, alternative='two-sided')

        steer_desc = f"scan ({sx:.2f}°, {sy:.2f}°)" if (sx != 0 or sy != 0) else "no steering"
        lines.append(
            f"  λ = {wl:.2f} μm, {steer_desc}: "
            f"Static final PIB = {r_s['final_mean']:.4f} ± {r_s['final_std']:.4f}, "
            f"Dynamic final PIB = {r_d['final_mean']:.4f} ± {r_d['final_std']:.4f}. "
            f"Dynamic noise degrades PIB by {degradation:.2f}% "
            f"(Mann-Whitney U p = {p_val:.2e})."
        )

    for key in keys:
        entry = all_results[key]
        wl, sx, sy = key
        scan_label = entry['scan_label']
        steer_desc = f"scan ({sx:.2f}°, {sy:.2f}°)" if (sx != 0 or sy != 0) else "no steering"
        for cond, label in [('static', 'Static'), ('dynamic', 'Dynamic')]:
            r = entry.get(cond)
            if r is None:
                continue
            r95 = r['reach_95pct_best']
            lines.append(
                f"  λ = {wl:.2f} μm, {steer_desc}, {label}: "
                f"{r95['success_rate (%)']:.1f}% of runs reached 95% of best PIB "
                f"in {r95['mean_iters']:.1f} iterations (median {r95['median_iters']:.0f})."
            )

    lines.append("")
    lines.append(sep)
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_full_analysis(root_dir_spgd, root_dir_spgd_noised)
