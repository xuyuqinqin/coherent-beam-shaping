import numpy as np
from typing import Dict, List


def analyze_histories(histories: List[dict], max_iter: int = 2000):
    if not histories:
        return None

    all_metrics = [np.asarray(d['metrics']) for d in histories]
    all_best = [np.asarray(d.get('best_metrics', d['metrics'])) for d in histories]

    # Padding
    padded_metrics = [np.pad(m, (0, max(0, max_iter - len(m))), constant_values=np.nan)[:max_iter] 
                     for m in all_metrics]
    padded_best = [np.pad(b, (0, max(0, max_iter - len(b))), constant_values=np.nan)[:max_iter] 
                  for b in all_best]

    metrics_array = np.array(padded_metrics)
    best_array = np.array(padded_best)

    final_segment = metrics_array[:, -200:]

    results = {
        "num_runs": len(histories),
        "final_mean": np.nanmean(final_segment),
        "final_std": np.nanstd(final_segment),
        "final_median": np.nanmedian(final_segment),
        "final_CV": (np.nanstd(final_segment) / np.nanmean(final_segment) * 100),
        "best_mean": np.nanmean(best_array[:, -200:]),
        "best_std": np.nanstd(best_array[:, -200:]),
        "best_final_gap_mean": np.nanmean(best_array[:, -200:] - final_segment),
        "metrics_array": metrics_array,
        "best_array": best_array
    }

    # 达到自身95% Best 的迭代次数
    hitting_95pct = []
    for m, b in zip(metrics_array, best_array):
        best_val = np.nanmax(b)
        if np.isnan(best_val) or best_val == 0:
            hitting_95pct.append(np.nan)
            continue
        idx = np.where(m >= 0.95 * best_val)[0]
        hitting_95pct.append(int(idx[0]) if len(idx) > 0 else np.nan)
    
    hitting_arr = np.array(hitting_95pct, dtype=float)
    results["reach_95pct_best"] = {
        "mean_iters": np.nanmean(hitting_arr),
        "median_iters": np.nanmedian(hitting_arr),
        "success_rate (%)": round((1 - np.mean(np.isnan(hitting_arr))) * 100, 1)
    }

    # 阈值分析
    thresholds = [0.8, 0.9, 0.95, 0.98]
    threshold_stats = {}
    for th in thresholds:
        hitting = []
        for m in metrics_array:
            idx = np.where(m >= th)[0]
            hitting.append(idx[0] if len(idx) > 0 else np.nan)
        hitting_arr = np.array(hitting, dtype=float)
        success = np.sum(~np.isnan(hitting_arr))
        
        threshold_stats[th] = {
            "success_rate (%)": round(success / len(histories) * 100, 1),
            "mean_iters": round(np.nanmean(hitting_arr), 1) if success > 0 else "N/A",
            "median_iters": int(np.nanmedian(hitting_arr)) if success > 0 else "N/A"
        }
    results["threshold_stats"] = threshold_stats
    return results