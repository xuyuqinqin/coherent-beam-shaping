import numpy as np
import cupy as cp
from typing import Callable, Dict, Tuple, Optional
import time

class SPGD:
    """
    随机并行梯度下降 (SPGD) 优化器
    专注于相位控制与波束合成优化
    """
    def __init__(self, n_elements: int, config):
        """
        参数:
            n_elements: 阵元数量
            config: Config 实例，包含 gain, perturbation_std, momentum 等
        """
        if config.seed is not None:
            np.random.seed(config.seed)
            cp.random.seed(config.seed) 


        self.n_elements = n_elements
        self.cfg = config

        # 状态变量
        self.velocity = cp.zeros(self.n_elements)  # 动量项 (GPU)
        self.best_metric = -np.inf
        self.best_phases = None
        
        # 历史记录
        self.history = {
            'metrics': [],
            'best_metrics': [],
            'iter_times': [],
            'phases': []
        }

    def optimize(self, initial_phases: np.ndarray, 
                 eval_func: Callable[[cp.ndarray], float]) -> Tuple[np.ndarray, Dict]:
        """
        执行优化循环
        
        参数:
            initial_phases: 初始相位数组 (CPU)
            eval_func: 评价函数。输入为 GPU 相位数组，输出为标量指标 (float)
        """

    
        # 1. 搬运相位到 GPU 并初始化
        curr_phases = cp.asarray(initial_phases, dtype=cp.float64)
        self.best_phases = curr_phases.copy()
        
        # 计算初始指标
        curr_metric = eval_func(curr_phases)
        self.best_metric = curr_metric
        
        print("-" * 50)
        print(f"SPGD 启动 | 阵元: {self.n_elements} | 初始指标: {curr_metric:.6f}")
        
        for i in range(self.cfg.max_iter):
            t_start = time.time()
            
            # 2. 生成随机扰动 (Bernoulli 分布)
            delta_phi = cp.random.choice(cp.array([-1.0, 1.0]), size=self.n_elements) * self.cfg.perturbation_std
            
            # 3. 双向扰动评估
            m_plus = eval_func(curr_phases + delta_phi)
            m_minus = eval_func(curr_phases - delta_phi)
            
            # 检查是否有更好的结果
            if m_plus > self.best_metric:
                self.best_metric = m_plus
                self.best_phases = (curr_phases + delta_phi).copy()
            if m_minus > self.best_metric:
                self.best_metric = m_minus
                self.best_phases = (curr_phases - delta_phi).copy()

            # 4. 计算指标变化
            dm = m_plus - m_minus
            
            # 5. 计算梯度更新
            # 基本公式: Δφ = gain * dm * delta_phi
            update = self.cfg.gain * dm * delta_phi
            
            # 梯度裁剪: 限制单次最大更新步长为 0.5 弧度，防止爆炸
            update = cp.clip(update, -0.5, 0.5)
            
            # 6. 应用动量
            if self.cfg.momentum > 0:
                self.velocity = self.cfg.momentum * self.velocity + update
                curr_phases += self.velocity
            else:
                curr_phases += update
            
            # 7. 评估当前位置指标并保存
            curr_metric = eval_func(curr_phases)
            if curr_metric > self.best_metric:
                self.best_metric = curr_metric
                self.best_phases = curr_phases.copy()

            # 8. 子类钩子：动态噪声注入等
            self._post_iteration_hook(curr_phases)

            # 记录历史
            iter_time = time.time() - t_start
            self._update_history(curr_metric, iter_time, curr_phases)

            # 8. 打印与收敛检查
            # print(f"迭代 {i:3d}: 指标={curr_metric:.5f}, 最佳={self.best_metric:.5f}, 耗时={iter_time:.3f}s")

            if self.best_metric >= self.cfg.target_metric:
                print(f"√ 已达到目标指标: {self.cfg.target_metric}")
                break
                
        # 返回结果前转回 CPU
        return cp.asnumpy(self.best_phases), self.history

    def _post_iteration_hook(self, curr_phases: cp.ndarray):
        """Hook called after each SPGD iteration. Override in subclasses."""

    def _update_history(self, metric: float, iter_time: float, curr_phases: cp.ndarray):
        self.history['metrics'].append(float(metric))
        self.history['best_metrics'].append(float(self.best_metric))
        self.history['iter_times'].append(iter_time)
        self.history['phases'].append(cp.asnumpy(curr_phases.copy()))