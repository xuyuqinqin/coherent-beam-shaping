from dataclasses import dataclass, field, asdict
import numpy as np
import os
from datetime import datetime
import json
from typing import Dict, Any


@dataclass
class Config:
    """仿真配置类（工程化版本）"""

    # ========== 1. 物理参数 ==========
    wavelength: float = field(default=1.55e-6)           # 波长 (m)
    omega_0: float = field(default=5e-6)            # 束腰半径 (m)
    z_distance: float = field(default=2.0)          # 传播距离 (m)

    # ========== 2. 阵列几何参数 ==========
    mode: str = field(default='grid')               # 'grid', '1d', 'circular'
    n: int = field(default=8)                       # 阵列边长
    spacing: float = field(default=125e-6)          # 阵元间距 (m)

    # ========== 3. 扫描参数 ==========
    scan_x: float = field(default=0.0)              # X扫描角度 (deg)
    scan_y: float = field(default=0.0)              # Y扫描角度 (deg)

    # ========== 4. 观察屏参数 ==========
    angle_limit: float = field(default=1.0)
    N_pts: int = field(default=1000)

    # ========== 5. SPGD 算法参数 ==========
    max_iter: int = field(default=2000)
    target_metric: float = field(default=0.95)
    gain: float = field(default=0.5)
    perturbation_std: float = field(default=1.5)
    momentum: float = field(default=0.9)

    # ========== 6. 噪声与复现 ==========
    seed: int = field(default=42)
    initial_phase_std: float = field(default=2 * np.pi)

    # ========== 7. 输出设置 ==========
    save_dir: str = field(default="simulation_results")
    figure_dpi: int = field(default=600)
    figure_size: tuple = field(default=(9, 8))

    # 运行标识
    run_id: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))

    # ==================== 工程化改进部分 ====================
    _defaults: Dict[str, Any] = field(
        default_factory=dict, 
        init=False, 
        repr=False
    )

    def __post_init__(self):
        """初始化后保存默认值 + 参数校验"""
        # 保存一份默认值的快照（避免重复定义）
        if not self._defaults:
            self._defaults = {
                f.name: getattr(self, f.name)
                for f in self.__dataclass_fields__.values()
                if f.name != '_defaults' and f.name != 'run_id'
            }
        
        self._validate()

    def _validate(self):
        """参数合法性校验"""
        if self.momentum >= 1.0:
            raise ValueError("momentum 必须小于 1.0")
        if self.N_pts < 100:
            raise ValueError("N_pts 采样点数过小")
        if self.angle_limit <= 0:
            raise ValueError("angle_limit 必须为正数")

    # ====================== 核心方法 ======================
    def reset(self) -> None:
        """一键重置所有参数为默认值（工程推荐写法）"""
        for key, default_value in self._defaults.items():
            setattr(self, key, default_value)
        
        # 每次 reset 都更新 run_id
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print("✅ Config 已全部重置为默认值")

    def reset_partial(self, **kwargs) -> None:
        """部分重置：只重置指定的参数"""
        for key, value in kwargs.items():
            if key in self._defaults:
                setattr(self, key, value)
            else:
                print(f"⚠️ 警告：参数 {key} 不存在")
        print(f"✅ 已部分重置 {len(kwargs)} 个参数")

    def create_output_dir(self, sim_name: str) -> str:
        """创建实验输出目录"""
        folder_name = (
            f"{self.run_id}_"
            f"{sim_name}_"
            f"{self.mode}_N{self.n}_"
            f"scan_{self.scan_x:.2f}_{self.scan_y:.2f}_"
            f"d{self.spacing*1e6:.1f}um_"
            f"{self.wavelength*1e6:.2f}um_"
            f"randomseed_{self.seed}"
        )
        
        path = os.path.join(self.save_dir, sim_name, folder_name)
        os.makedirs(path, exist_ok=True)
        return path

    def save(self, save_path: str):
        """保存配置"""
        os.makedirs(save_path, exist_ok=True)
        
        with open(os.path.join(save_path, "config.txt"), "w", encoding="utf-8") as f:
            for key, value in asdict(self).items():
                if key != '_defaults':
                    f.write(f"{key}: {value}\n")

        with open(os.path.join(save_path, "config.json"), "w", encoding="utf-8") as f:
            data = {k: v for k, v in asdict(self).items() if k != '_defaults'}
            json.dump(data, f, indent=4, ensure_ascii=False)

        print(f"✅ 配置已保存至: {save_path}")


# 全局默认配置实例
default_cfg = Config()