import numpy as np
import pandas as pd

class BeamSteerer:
    """光束指向控制类"""
    
    @staticmethod
    def calculate_steering_phases(source_df: pd.DataFrame, theta_x_deg: float, theta_y_deg: float) -> np.ndarray:
        """
        计算指向 (theta_x, theta_y) 所需的线性相位梯度
        
        参数:
            source_df: 阵元配置表 (包含 x0, y0, wavelength)
            theta_x_deg: X方向偏转角度 (度)
            theta_y_deg: Y方向偏转角度 (度)
            
        返回:
            steering_phases: 每个阵元需要补偿的相位 (弧度)
        """
        # 1. 角度转弧度
        tx = np.deg2rad(-theta_x_deg)
        ty = np.deg2rad(-theta_y_deg)
        
        # 2. 获取物理参数
        x0 = source_df['x0'].values
        y0 = source_df['y0'].values
        wavelength = source_df['wavelength'].iloc[0] # 假设波长一致
        k = 2 * np.pi / wavelength
        
        # 3. 计算相位梯度公式: phi = -k * (x*sin(tx) + y*sin(ty))
        # 负号是因为我们需要补偿路径差以实现波前平齐
        steering_phases = -k * (x0 * np.sin(tx) + y0 * np.sin(ty))
        
        # 4. 归一化到 [0, 2pi)
        return np.mod(steering_phases, 2 * np.pi)

    @staticmethod
    def apply_steering(source_df: pd.DataFrame, theta_x_deg: float, theta_y_deg: float) -> pd.DataFrame:
        """一键应用扫描相位到 DataFrame"""
        df = source_df.copy()
        phases = BeamSteerer.calculate_steering_phases(df, theta_x_deg, theta_y_deg)
        df['phase'] = df['phase'] + phases
        return df

# Backward compatibility alias
calc_steering_phases = BeamSteerer.calculate_steering_phases