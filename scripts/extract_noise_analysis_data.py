"""提取 spgd_with_noise scan=0 实验到 analysis/spgd_with_noise/"""
import os, json, shutil
from collections import defaultdict

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "simulation_results", "spgd_with_noise")
ANALYSIS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "analysis", "spgd_with_noise")

# 分组 (wl, seed) → list of dirs, 取最新
groups = defaultdict(list)
for d in os.listdir(RESULTS_DIR):
    full = os.path.join(RESULTS_DIR, d)
    if not os.path.isdir(full) or 'scan_0.00_0.00' not in d:
        continue
    parts = d.split('_')
    seed = parts[-1]
    wl = [p for p in parts if p.endswith('um') and p != 'd125.0um'][0]
    groups[(wl, seed)].append((d, full))

print(f"找到 {len(groups)} 个唯一实验")

for (wl, seed), entries in sorted(groups.items()):
    # 取最新（按目录名时间戳排序）
    entries.sort(key=lambda x: x[0])
    chosen_dir, chosen_path = entries[-1]
    if len(entries) > 1:
        print(f"  {wl}/seed_{seed}: {len(entries)} 个版本, 选用 {chosen_dir[:15]}...")

    out_dir = os.path.join(ANALYSIS_DIR, wl, f"seed_{seed}")
    os.makedirs(out_dir, exist_ok=True)

    for fname in ["config.json", "dynamic_noise_optimization_history.pkl"]:
        src = os.path.join(chosen_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, fname))

print(f"提取完成 → {ANALYSIS_DIR}")
