import numpy as np
from typing import Tuple, Optional

def calculate_strehl_ratio(I_actual: np.ndarray, I_ideal: np.ndarray) -> float:
    """
    计算 Strehl 比 (Strehl Ratio)
    定义: 实际峰值强度 / 理想峰值强度 (前提是总功率归一化一致)
    """
    peak_actual = np.max(I_actual)
    peak_ideal = np.max(I_ideal)
    return float(peak_actual / peak_ideal) if peak_ideal > 0 else 0.0

def calculate_power_in_bucket(I: np.ndarray, radius_px: float, center_px: tuple) -> float:
    """
    计算桶中能量 (Power in Bucket)
    参数:
        I: 强度分布矩阵
        radius_px: 桶的半径 (像素单位)
        center_px: 桶的中心坐标 (cx, cy) 像素单位
    """
    rows, cols = I.shape
    y, x = np.ogrid[:rows, :cols]
    cx, cy = center_px
    
    # 建立距离矩阵
    dist_sq = (x - cx)**2 + (y - cy)**2
    mask = dist_sq <= radius_px**2
    
    return float(np.sum(I[mask]))

def calculate_bucket(I: np.ndarray, target_fraction: float = 0.5, search_radius_px: Optional[float] = None) -> Tuple[float, Tuple[float, float]]:
    rows, cols = I.shape
    
    # 1. 定位粗质心
    max_idx = np.unravel_index(np.argmax(I), I.shape)
    peak_y, peak_x = int(max_idx[0]), int(max_idx[1])
    
    win = 10
    y1, y2 = max(0, peak_y-win), min(rows, peak_y+win)
    x1, x2 = max(0, peak_x-win), min(cols, peak_x+win)
    sub_I = I[y1:y2, x1:x2]
    
    total_mass = np.sum(sub_I)
    if total_mass > 0:
        # 手动计算质心: sum(坐标 * 权重) / sum(权重)
        sy, sx = sub_I.shape
        # 生成局部坐标网格
        local_y, local_x = np.ogrid[:sy, :sx]
        # 计算加权平均
        local_cy = np.sum(local_y * sub_I) / total_mass
        local_cx = np.sum(local_x * sub_I) / total_mass
        
        cx = float(x1) + float(local_cx)
        cy = float(y1) + float(local_cy)
    else:
        cx, cy = float(peak_x), float(peak_y)
    
    # 3. 计算所有点到质心的距离矩阵
    # 使用 np.ogrid 生成全局网格
    gy, gx = np.ogrid[:rows, :cols]
    dist = np.sqrt((gx - cx)**2 + (gy - cy)**2)
    
    # 4. 主瓣隔离
    if search_radius_px is None:
        search_radius_px = float(min(rows, cols) // 8)
    
    main_lobe_mask = dist <= search_radius_px
    # 将主瓣外的强度置零
    main_I = np.where(main_lobe_mask, I, 0.0)
    total_energy = np.sum(main_I)
    
    if total_energy <= 0:
        return 0.0, (cx, cy)
    
    # 5. 排序与累积能量计算
    # 只提取掩码内的有效数据进行计算，提高效率
    flat_dist = dist[main_lobe_mask].ravel()
    flat_I = main_I[main_lobe_mask].ravel()
    
    sort_idx = np.argsort(flat_dist)
    sorted_dist = flat_dist[sort_idx]
    sorted_I = flat_I[sort_idx]
    
    cumulative_energy = np.cumsum(sorted_I) / total_energy
    
    # 6. 插值得到 bucket 半径
    ee_radius = np.interp(target_fraction, cumulative_energy, sorted_dist)
    
    return float(ee_radius), (cx, cy)

def calculate_fwhm(I: np.ndarray) -> float:
    """
    计算半高全宽 (FWHM) 的等效像素半径
    """
    peak = np.max(I)
    mask = I >= (peak / 2.0)
    # 通过面积等效计算半径: Area = pi * r^2 -> r = sqrt(Area/pi)
    area = np.sum(mask)
    fwhm_radius = np.sqrt(area / np.pi)
    return float(fwhm_radius)