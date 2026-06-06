# -*- coding: utf-8 -*-
"""仿真配置类（工程化版本）"""

import os, json, logging
import numpy as np
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, Any


@dataclass
class Config:
    """仿真配置类（工程化版本）"""

    # ========== 1. 物理参数 ==========
    wavelength: float = field(default=1.55e-6)
    omega_0: float = field(default=5e-6)
    z_distance: float = field(default=2.0)

    # ========== 2. 阵列几何参数 ==========
    mode: str = field(default='grid')
    n: int = field(default=8)
    spacing: float = field(default=125e-6)

    # ========== 3. 扫描参数 ==========
    scan_x: float = field(default=0.0)
    scan_y: float = field(default=0.0)

    # ========== 4. 观察屏参数 ==========
    angle_limit: float = field(default=1.0)
    N_pts: int = field(default=1000)

    # ========== 5. SPGD 算法参数 ==========
    max_iter: int = field(default=2000)
    target_metric: float = field(default=0.95)
    gain: float = field(default=0.5)
    perturbation_std: float = field(default=1.5)
    momentum: float = field(default=0.9)

    # ========== 5b. 动态噪声 ==========
    dynamic_noise_std: float = field(default=0.03)
    dynamic_noise_interval: int = field(default=1)

    # ========== 6. 噪声与复现 ==========
    seed: int = field(default=42)
    initial_phase_std: float = field(default=2 * np.pi)

    # ========== 7. 数值精度 ==========
    # "float32": GPU 用 float32/complex64, 丢弃 kz 共模相位（快, 扫参用）
    # "float64": GPU 用 float64/complex128, 保留 kz（慢, 精度验证用）
    float_precision: str = field(default="float32")

    # ========== 8. 输出设置 ==========
    save_dir: str = field(default="results/simulations")
    figure_dpi: int = field(default=600)
    figure_size: tuple = field(default=(9, 8))

    run_id: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))

    _defaults: Dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if not self._defaults:
            self._defaults = {
                f.name: getattr(self, f.name)
                for f in self.__dataclass_fields__.values()
                if f.name not in ('_defaults', 'run_id')
            }
        self._validate()

    def _validate(self):
        if self.momentum >= 1.0:
            raise ValueError("momentum 必须小于 1.0")
        if self.N_pts < 100:
            raise ValueError("N_pts 采样点数过小")
        if self.angle_limit <= 0:
            raise ValueError("angle_limit 必须为正数")
        if self.float_precision not in ("float32", "float64"):
            raise ValueError("float_precision 必须是 'float32' 或 'float64'")

    def reset(self) -> None:
        for key, default_value in self._defaults.items():
            setattr(self, key, default_value)
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        logging.getLogger("simulation").debug("Config reset to defaults")

    def reset_partial(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if key in self._defaults:
                setattr(self, key, value)
            else:
                logging.getLogger("simulation").warning("Unknown config key: %s", key)
        logging.getLogger("simulation").debug("Config partial reset: %s", list(kwargs.keys()))

    def create_output_dir(self, sim_name: str, interval: int = None) -> str:
        folder_name = (
            f"{self.run_id}_"
            f"{sim_name}_"
            f"{self.mode}_N{self.n}_"
            f"scan_{self.scan_x:.2f}_{self.scan_y:.2f}_"
            f"d{self.spacing*1e6:.1f}um_"
            f"{self.wavelength*1e6:.2f}um"
        )
        if interval is not None:
            folder_name += f"_noise_interval_{interval}"
        elif "noise" in sim_name and "bandwidth" not in sim_name:
            folder_name += f"_noise_interval_{self.dynamic_noise_interval}"
        folder_name += f"_randomseed_{self.seed}"

        path = os.path.join(self.save_dir, sim_name, folder_name)
        os.makedirs(path, exist_ok=True)
        return path

    def save(self, save_path: str):
        os.makedirs(save_path, exist_ok=True)
        with open(os.path.join(save_path, "config.txt"), "w", encoding="utf-8") as f:
            for key, value in asdict(self).items():
                if key != '_defaults':
                    f.write(f"{key}: {value}\n")
        with open(os.path.join(save_path, "config.json"), "w", encoding="utf-8") as f:
            data = {k: v for k, v in asdict(self).items() if k != '_defaults'}
            json.dump(data, f, indent=4, ensure_ascii=False)


default_cfg = Config()
