# -*- coding: utf-8 -*-
"""SPGD (随机并行梯度下降) 优化器。

核心算法:
    每轮迭代:
        1. 生成 Bernoulli ±perturbation_std 随机扰动
        2. 双向评估: m_plus = f(φ+δ), m_minus = f(φ-δ)
        3. 梯度估计: Δφ = gain * (m_plus - m_minus) * δ
        4. 动量加速: v = momentum * v + Δφ;  φ += v
        5. 子类钩子 _post_iteration_hook (用于动态噪声注入等扩展)

参考文献:
    Vorontsov, M. A., & Sivokon, V. P. (1998).
    Stochastic parallel gradient descent technique for
    high-resolution wavefront control. JOSA A.
"""

import logging
import numpy as np
import cupy as cp
from typing import Callable, Dict, Tuple, Optional
import time


LOG = logging.getLogger("simulation")


class SPGD:
    """随机并行梯度下降 (SPGD) 优化器。

    专为相干合成相位控制设计。
    子类可覆盖 _post_iteration_hook 实现动态噪声注入等扩展。
    """

    def __init__(self, n_elements: int, config):
        """初始化 SPGD 优化器。

        参数:
            n_elements: 阵元数量.
            config:     Config 实例，包含 gain / perturbation_std / momentum / seed 等.
        """
        if config.seed is not None:
            np.random.seed(config.seed)
            cp.random.seed(config.seed)

        self.n_elements = n_elements
        self.cfg = config

        self._choices = cp.array([-1.0, 1.0])

        self.velocity = cp.zeros(self.n_elements)
        self.best_metric = -np.inf
        self.best_phases = None

        self.history = {
            'metrics': [],
            'best_metrics': [],
            'iter_times': [],
            'phases': [],
        }

    def optimize(self, initial_phases: np.ndarray,
                 eval_func: Callable[[cp.ndarray], float]) -> Tuple[np.ndarray, Dict]:
        """执行 SPGD 优化循环。

        参数:
            initial_phases: (N,) 初始相位 (CPU, float64).
            eval_func:       评估函数，输入 GPU 相位数组，返回标量指标（越大越好）.

        返回:
            (optimized_phases, history)
        """
        curr_phases = cp.asarray(initial_phases, dtype=cp.float64)
        self.best_phases = curr_phases.copy()

        curr_metric = eval_func(curr_phases)
        self.best_metric = curr_metric

        LOG.info("SPGD | N=%d, init=%.4f, max_iter=%d",
                 self.n_elements, curr_metric, self.cfg.max_iter,
                 )

        for i in range(self.cfg.max_iter):
            t_start = time.time()

            delta_phi = cp.random.choice(
                self._choices, size=self.n_elements) * self.cfg.perturbation_std

            m_plus = eval_func(curr_phases + delta_phi)
            m_minus = eval_func(curr_phases - delta_phi)

            self._maybe_update_best(m_plus, curr_phases + delta_phi)
            self._maybe_update_best(m_minus, curr_phases - delta_phi)

            dm = m_plus - m_minus
            update = self.cfg.gain * dm * delta_phi
            update = cp.clip(update, -0.5, 0.5)

            if self.cfg.momentum > 0:
                self.velocity = self.cfg.momentum * self.velocity + update
                curr_phases += self.velocity
            else:
                curr_phases += update

            curr_metric = eval_func(curr_phases)
            self._maybe_update_best(curr_metric, curr_phases)

            iter_time = time.time() - t_start
            self._update_history(curr_metric, iter_time, curr_phases)

            self._post_iteration_hook(curr_phases, i)

            if i % 200 == 0:
                LOG.debug("  iter %4d | cur=%.4f best=%.4f | %.2fs",
                          i, curr_metric, self.best_metric, iter_time)

            if self.best_metric >= self.cfg.target_metric:
                LOG.info("SPGD converged at iter %d (%.4f >= %.4f)",
                         i, self.best_metric, self.cfg.target_metric)
                break

        LOG.info("SPGD done | final=%.4f, best=%.4f, %d iters",
                 curr_metric, self.best_metric, len(self.history['metrics']))
        return cp.asnumpy(self.best_phases), self.history

    def _post_iteration_hook(self, curr_phases: cp.ndarray, iteration: int = 0):
        """每轮迭代后调用的钩子。子类覆盖以实现扩展行为（如动态噪声注入）。"""

    def _maybe_update_best(self, metric: float, phases: cp.ndarray):
        if metric > self.best_metric:
            self.best_metric = metric
            self.best_phases = phases.copy()

    def _update_history(self, metric: float, iter_time: float, curr_phases: cp.ndarray):
        self.history['metrics'].append(float(metric))
        self.history['best_metrics'].append(float(self.best_metric))
        self.history['iter_times'].append(iter_time)
        self.history['phases'].append(cp.asnumpy(curr_phases.copy()))
