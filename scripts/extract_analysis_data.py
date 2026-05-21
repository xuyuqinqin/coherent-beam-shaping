"""
从 simulation_results 中提取 scan=0 的实验数据，
按 spgd/spgd_with_noise → 波长 → seed 组织到 analysis/ 目录。
"""
import os
import shutil
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(PROJECT_ROOT, "simulation_results")
ANALYSIS_DIR = os.path.join(PROJECT_ROOT, "analysis")

# 两个实验类型
for sim_type in ["spgd", "spgd_with_noise"]:
    src_dir = os.path.join(RESULT_DIR, sim_type)
    if not os.path.isdir(src_dir):
        continue

    # 收集 scan_0.00_0.00 的实验
    # 目录名格式: 20260516_205915_spgd_grid_N8_scan_0.00_0.00_d125.0um_1.06um_randomseed_42
    experiments = {}  # key: (wavelength_str, seed) → list of dir_paths

    for dirname in os.listdir(src_dir):
        dirpath = os.path.join(src_dir, dirname)
        if not os.path.isdir(dirpath):
            continue
        if "scan_0.00_0.00" not in dirname:
            continue
        # 提取波长和seed: ..._1.06um_randomseed_42
        parts = dirname.split("_")
        # 波长在倒数第3位，seed在最后一位
        wl = parts[-3] if len(parts) >= 3 and parts[-3] in ["1.06um", "1.55um"] else None
        seed = parts[-1] if len(parts) >= 1 and parts[-1].isdigit() else None
        if wl and seed:
            key = (wl, seed)
            if key not in experiments:
                experiments[key] = []
            experiments[key].append(dirpath)

    if not experiments:
        print(f"{sim_type}: 未找到 scan=0 的实验")
        continue

    # 对每个 (波长, seed)，如果有多个实验，取最新（目录名按时间戳排序）
    for (wl, seed), dir_list in experiments.items():
        dir_list.sort(reverse=True)  # 最新的在前
        src_exp_dir = dir_list[0]

        if len(dir_list) > 1:
            print(f"  {sim_type}/{wl}/seed_{seed}: {len(dir_list)}个重复, 取最新: {os.path.basename(src_exp_dir)}")

        # 目标目录
        dst_dir = os.path.join(ANALYSIS_DIR, sim_type, wl, f"seed_{seed}")
        os.makedirs(dst_dir, exist_ok=True)

        # 复制 config.json
        for fname in ["config.json", "config.txt"]:
            src_file = os.path.join(src_exp_dir, fname)
            if os.path.isfile(src_file):
                shutil.copy2(src_file, os.path.join(dst_dir, fname))

        # 复制 pkl 文件
        for fname in os.listdir(src_exp_dir):
            if fname.endswith(".pkl"):
                src_file = os.path.join(src_exp_dir, fname)
                shutil.copy2(src_file, os.path.join(dst_dir, fname))

        print(f"  {sim_type}/{wl}/seed_{seed} ✓")

print("\n完成!")
