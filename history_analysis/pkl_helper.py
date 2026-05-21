import pickle
import hashlib
import numpy as np
import os
import glob
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

warnings.filterwarnings("ignore", category=RuntimeWarning)  # 屏蔽 NaN 警告


@dataclass
class WavelengthGroup:
    wavelength: float
    pkl_files: List[str]


@dataclass
class ExperimentGroup:
    wavelength: float
    scan_x: float
    scan_y: float
    pkl_files: List[str]

    @property
    def scan_label(self):
        if self.scan_x == 0.0 and self.scan_y == 0.0:
            return "no_steer"
        return f"scan_{self.scan_x:.2f}_{self.scan_y:.2f}".replace('.', '_')


# ====================== 数据收集 ======================

# 正则：提取 scan、波长
_SCAN_PATTERN = re.compile(r"_scan_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)_", re.IGNORECASE)
_WL_PATTERN   = re.compile(r"_(\d+(?:\.\d+)?)(?:um|µm|nm)_?", re.IGNORECASE)


def collect_pkls_grouped_by_wavelength(root_dir: str, pkl_name: str):
    all_dirs = [d for d in glob.glob(os.path.join(root_dir, "*")) if os.path.isdir(d)]
    groups = defaultdict(list)

    for d in all_dirs:
        folder_name = os.path.basename(d)
        match = _WL_PATTERN.search(folder_name)
        if not match:
            continue
        val = float(match.group(1))
        wavelength = val / 1000.0 if 'nm' in folder_name.lower() else val

        pkl_path = os.path.join(d, pkl_name)
        if os.path.exists(pkl_path):
            groups[wavelength].append(pkl_path)

    return {
        wl: WavelengthGroup(wavelength=wl, pkl_files=sorted(paths))
        for wl, paths in sorted(groups.items())
    }


def collect_pkls_grouped_by_wavelength_and_scan(root_dir: str, pkl_name: str):
    """按 (波长, scan_x, scan_y) 三级分组，用于区分光束偏移角度。"""
    all_dirs = [d for d in glob.glob(os.path.join(root_dir, "*")) if os.path.isdir(d)]
    groups = defaultdict(list)

    for d in all_dirs:
        folder_name = os.path.basename(d)

        wl_match = _WL_PATTERN.search(folder_name)
        if not wl_match:
            continue
        val = float(wl_match.group(1))
        wavelength = val / 1000.0 if 'nm' in folder_name.lower() else val

        scan_match = _SCAN_PATTERN.search(folder_name)
        if not scan_match:
            continue
        scan_x = float(scan_match.group(1))
        scan_y = float(scan_match.group(2))

        pkl_path = os.path.join(d, pkl_name)
        if os.path.exists(pkl_path):
            groups[(wavelength, scan_x, scan_y)].append(pkl_path)

    return {
        key: ExperimentGroup(wavelength=key[0], scan_x=key[1], scan_y=key[2],
                             pkl_files=sorted(paths))
        for key, paths in sorted(groups.items())
    }


def make_experiment_hash(metrics):
    arr = np.round(np.array(metrics), decimals=6)
    return hashlib.md5(arr.tobytes()).hexdigest()


def deduplicate_histories(files: List[str]):
    unique_data = {}
    histories = []
    for f in files:
        try:
            with open(f, 'rb') as file:
                data = pickle.load(file)
                if 'metrics' not in data:
                    continue
                metrics = np.asarray(data['metrics'])
                h = make_experiment_hash(metrics)
                if h not in unique_data:
                    unique_data[h] = data
                    histories.append(data)
        except Exception as e:
            print(f"读取失败 {os.path.basename(f)}: {e}")
    return histories

