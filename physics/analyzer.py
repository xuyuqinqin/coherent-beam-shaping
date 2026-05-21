import numpy as np
from typing import Dict, Any, Tuple
from .metrics import (
    calculate_strehl_ratio, 
    calculate_bucket, 
    calculate_power_in_bucket,
    calculate_fwhm
)

class BeamAnalyzer:
    """波束质量分析器：负责将像素指标转换为物理指标"""

    def __init__(self, angle_limit: float, n_pts: int):
        """
        参数:
            angle_limit: 观察屏的角度范围 (deg)
            n_pts: 观察屏的采样点数 (分辨率)
        """
        self.angle_limit = angle_limit
        self.n_pts = n_pts
        
        # 计算像素与角度的转换比例 (deg/pixel)
        # 范围是 [-angle_limit, angle_limit]，总跨度为 2 * angle_limit
        self.deg_per_px = (2.0 * angle_limit) / (n_pts - 1)

    def analyze(self, I: np.ndarray, I_ideal: np.ndarray) -> Dict[str, Any]:
        """
        全面分析当前光束质量
        
        返回字典包含:
            - sr: Strehl比
            - bucket_radius_deg: bucket包围角度 (deg)
            - pib_ratio: 桶中能量比例 (以理想光斑bucket为桶)
            - fwhm_deg: 半高全宽角度 (deg)
            - center_deg: 质心位置 (theta_x, theta_y)
        """
        # 1. 计算理想光斑的参考特性 (作为桶)
        ref_bucket_px, ref_center_px = calculate_bucket(I_ideal)
        pib_ideal = calculate_power_in_bucket(I_ideal, ref_bucket_px, ref_center_px)
        
        # 2. 计算当前光斑的原始指标 (像素单位)
        sr = calculate_strehl_ratio(I, I_ideal)
        bucket_px, center_px = calculate_bucket(I)
        pib_actual = calculate_power_in_bucket(I, ref_bucket_px, ref_center_px)
        fwhm_px = calculate_fwhm(I)
        
        # 3. 单位转换：像素 -> 角度
        bucket_deg = bucket_px * self.deg_per_px
        fwhm_deg = fwhm_px * self.deg_per_px
        
        # 质心坐标转换：像素索引 -> 角度值
        # 像素 (0, 0) 对应角度 -angle_limit
        cx_deg = -self.angle_limit + center_px[0] * self.deg_per_px
        cy_deg = -self.angle_limit + center_px[1] * self.deg_per_px
        
        # 4. 汇总结果
        results = {
            'sr': float(sr),
            'bucket_radius_deg': float(bucket_deg),
            'pib_ratio': float(pib_actual / pib_ideal) if pib_ideal > 0 else 0.0,
            'fwhm_deg': float(fwhm_deg),
            'center_deg': (float(cx_deg), float(cy_deg)),
            # 也可以保留像素单位供绘图使用
            'raw_pixels': {
                'bucket_radius': bucket_px,
                'center': center_px,
                'ref_bucket_radius': ref_bucket_px,
                'ref_center': ref_center_px
            }
        }
        
        return results

    def get_pib_metric(self, I: np.ndarray, I_ideal: np.ndarray) -> float:
        """
        专门为 SPGD 优化提供的轻量级评估接口
        只返回 PIB 比例，以提高迭代速度
        """
        # 注意：在实际 SPGD 中，理想光斑的指标可以预先算好传进来，这里为了演示做了简化
        ref_bucket_px, ref_center_px = calculate_bucket(I_ideal)
        pib_ideal = calculate_power_in_bucket(I_ideal, ref_bucket_px, ref_center_px)
        pib_actual = calculate_power_in_bucket(I, ref_bucket_px, ref_center_px)
        
        return float(pib_actual / pib_ideal) if pib_ideal > 0 else 0.0