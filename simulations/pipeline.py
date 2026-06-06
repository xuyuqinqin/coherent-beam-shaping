# -*- coding: utf-8 -*-
"""SPGD 仿真流水线 —— 封装 Stage 0~4 完整实验流程。

流程:
    Stage 0: 计算理想中心光束（参考基准）
    Stage 1: 注入初始相位噪声
    Stage 2: SPGD 优化（优化器由调用方注入）
    Stage 3: 优化前/后对比分析
    Stage 4: 施加偏转相位（可选，当 scan_x / scan_y != 0 时触发）

用法:
    pipeline = SPGDPipeline(cfg)
    pipeline.stage0_ideal_beam()
    pipeline.stage1_add_noise()
    optimizer = SPGD(n_elements, cfg)
    pipeline.stage2_optimize(optimizer)
    res = pipeline.stage3_compare_optimized()
    pipeline.stage4_steer(res)
    pipeline.finish()

多 run 实验（bandwidth）用法:
    pipeline = SPGDPipeline(cfg, output_subdir="bandwidth")
    state = pipeline.prepare_shared_state()   # 运行 Stage 0+1，返回状态 dict
    # 之后用 state 中的 screen / analyzer / I_center 等跑多组优化
"""

import os, time, pickle, logging
import numpy as np
import cupy as cp

from utils.logger import init_logger, get_logger

from core.factory import get_array_config
from core.noise import apply_system_noise
from core.propagator import propagate
from physics.screen import Screen
from physics.analyzer import BeamAnalyzer
from control.steering import BeamSteerer
from visualization.plot_beam_2D import plot_beam_2d_pro
from visualization.plot_beam_1D import plot_beam_1d_pro, plot_beam_1d_pro_mark, plot_beam_1d_comparison
from visualization.plot_array_phase import plot_array_phase_grid
from simulations.spgd_helpers import plot_full_beam_set, analyze_phase_noise, make_pib_eval


class SPGDPipeline:
    """SPGD 仿真流水线：管理从建模仿真到结果输出的全流程。"""

    def __init__(self, cfg, output_subdir="spgd"):
        """初始化流水线。

        参数:
            cfg:           Config 实例（包含所有物理 / 算法 / 输出参数）.
            output_subdir: 输出子目录名（如 "spgd", "bandwidth"）.
        """
        self.cfg = cfg
        self.output_subdir = output_subdir
        self.t_start = time.time()

        # ---- 日志 ----
        self.save_path = cfg.create_output_dir(output_subdir)
        self.log = init_logger(self.save_path, "simulation")
        cfg.save(self.save_path)
        self.log.info("Simulation | run=%s, seed=%s, N=%d, lambda=%.2fum, prec=%s",
                      cfg.run_id, cfg.seed, cfg.n, cfg.wavelength * 1e6, cfg.float_precision)

        # ---- 硬件随机种子 ----
        np.random.seed(cfg.seed)
        cp.random.seed(cfg.seed)

        # ---- 观察屏 & 分析器 ----
        self.screen = Screen.symmetric(cfg.angle_limit, cfg.N_pts, cfg.z_distance)
        self.analyzer = BeamAnalyzer(angle_limit=cfg.angle_limit, n_pts=cfg.N_pts)

        # ---- 阵列配置 ----
        self.base_df = get_array_config(
            mode=cfg.mode, n=cfg.n, spacing=cfg.spacing,
            wavelength=cfg.wavelength, omega_0=cfg.omega_0)

        # ---- 状态变量（各 Stage 填充） ----
        self.I_center = None
        self.I_center_max = None
        self.I_center_norm = None
        self.res_center = None
        self.noisy_df = None
        self.initial_phases = None

    # ==================================================================
    # Stage 0: 理想中心光束
    # ==================================================================
    def stage0_ideal_beam(self, verbose=True):
        """计算无噪声、无偏转的理想中心光束作为参考基准。"""
        fn = self.log.info if verbose else self.log.debug
        self._t_stage = time.time()
        fn("Computing ideal reference beam ...")
        self.log.debug("  angle_limit=%.1fdeg, N_pts=%d, z=%.1fm",
                       self.cfg.angle_limit, self.cfg.N_pts, self.cfg.z_distance)

        E = propagate(self.screen.X, self.screen.Y, self.cfg.z_distance, self.base_df)
        self.I_center = np.abs(E) ** 2
        self.I_center_max = np.max(self.I_center)
        self.I_center_norm = self._normalize(self.I_center, self.I_center_max)
        self.res_center = self.analyzer.analyze(self.I_center, self.I_center)

        plot_full_beam_set(self.I_center_norm, self.res_center, "00_Before_Deflection",
                           self.save_path, self.cfg.angle_limit, self.res_center)

        self.log.info("  Ideal P_bucket = %.6e W, peak = %.6e W/m² (%.1fs)",
                      self.res_center["pib_ratio"], self.I_center_max, time.time() - self._t_stage)

    # ==================================================================
    # Stage 1: 注入初始相位噪声
    # ==================================================================
    def stage1_add_noise(self, verbose=True):
        """向基础阵列注入初始相位噪声（截断高斯分布）。"""
        fn = self.log.info if verbose else self.log.debug
        self._t_stage = time.time()
        fn("Adding phase noise (sigma=%.2f rad = %.0f deg) ...",
                      self.cfg.initial_phase_std, np.rad2deg(self.cfg.initial_phase_std))

        self.noisy_df = apply_system_noise(
            self.base_df, phase_std=self.cfg.initial_phase_std, seed=self.cfg.seed)
        analyze_phase_noise(self.base_df, self.noisy_df, self.cfg.initial_phase_std, self.save_path)
        plot_array_phase_grid(self.noisy_df, self.save_path, "Noised_Array_Phase")

        E = propagate(self.screen.X, self.screen.Y, self.cfg.z_distance, self.noisy_df)
        I_noised = np.abs(E) ** 2
        I_noised_norm = self._normalize(I_noised, self.I_center_max)
        res_noised = self.analyzer.analyze(I_noised, self.I_center)
        self.initial_phases = self.noisy_df["phase"].values.copy()

        plot_full_beam_set(I_noised_norm, res_noised, "01_After_Noise",
                           self.save_path, self.cfg.angle_limit, self.res_center)

        self.log.info("  Noised PIB = %.4f, SR = %.4f (%.1fs)",
                      res_noised["pib_ratio"], res_noised["sr"], time.time() - self._t_stage)

    # ==================================================================
    # 共享状态导出（供 bandwidth 等多 run 实验使用）
    # ==================================================================
    def prepare_shared_state(self):
        """运行 Stage 0+1 并导出共享状态，供多组优化复用。

        返回:
            dict: screen, analyzer, I_center, noisy_df, initial_phases 等.
        """
        self.stage0_ideal_beam(verbose=False)
        self.stage1_add_noise(verbose=False)
        return {
            "save_path":      self.save_path,
            "screen":         self.screen,
            "analyzer":       self.analyzer,
            "I_center":       self.I_center,
            "base_df":        self.base_df,
            "noisy_df":       self.noisy_df,
            "initial_phases": self.initial_phases,
            "z_distance":     self.cfg.z_distance,
        }

    # ==================================================================
    # Stage 2: SPGD 优化（优化器注入）
    # ==================================================================
    def stage2_optimize(self, optimizer, stage_title="SPGD Phase Optimization",
                        history_filename="optimization_history.pkl"):
        """执行 SPGD 优化循环。

        参数:
            optimizer:        SPGD / DynamicNoiseOptimizer 实例（由调用方构造并注入）.
            stage_title:      阶段标题（用于日志输出）.
            history_filename: 优化历史 pkl 文件名.

        返回:
            (optimized_phases, history).
        """
        self._t_stage = time.time()
        self.log.info("%s ...", stage_title)

        phase_buffer = self.initial_phases.copy()
        noisy_df = self.noisy_df

        eval_func = make_pib_eval(self.screen, self.cfg.z_distance, self.analyzer,
                                   self.I_center, noisy_df, phase_buffer)
        optimized_phases, history = optimizer.optimize(self.initial_phases.copy(), eval_func)

        with open(os.path.join(self.save_path, history_filename), "wb") as f:
            pickle.dump(history, f)

        self.noisy_df["phase"] = optimized_phases

        self.log.info("  Final PIB = %.6f, best = %.6f, %d iters (%.1fs)",
                      history["metrics"][-1], history["best_metrics"][-1],
                      len(history["metrics"]), time.time() - self._t_stage)
        return optimized_phases, history

    # ==================================================================
    # Stage 3: 优化前后对比
    # ==================================================================
    def stage3_compare_optimized(self):
        """对比优化前（仅噪声）和优化后的光束质量。"""
        self._t_stage = time.time()
        self.log.info("Comparing optimized vs noised ...")

        E_opt = propagate(self.screen.X, self.screen.Y, self.cfg.z_distance, self.noisy_df)
        I_opt = np.abs(E_opt) ** 2
        I_opt_norm = self._normalize(I_opt, self.I_center_max)
        res_opt = self.analyzer.analyze(I_opt, self.I_center)

        plot_full_beam_set(I_opt_norm, res_opt, "02_Optimized_Unsteered",
                           self.save_path, self.cfg.angle_limit, res_opt)

        noisy_df_restored = apply_system_noise(
            self.base_df, phase_std=self.cfg.initial_phase_std, seed=self.cfg.seed)
        E_noised = propagate(self.screen.X, self.screen.Y, self.cfg.z_distance, noisy_df_restored)
        I_noised = np.abs(E_noised) ** 2
        I_noised_norm = self._normalize(I_noised, self.I_center_max)
        res_noised = self.analyzer.analyze(I_noised, self.I_center)

        comparison_dict = {"Ideal Center": self.I_center_norm, "Noised": I_noised_norm,
                           "Optimized": I_opt_norm}
        plot_beam_1d_comparison(profiles_dict=comparison_dict, angle_limit=self.cfg.angle_limit,
                                results=self.res_center, title_suffix="Center_Ideal_Noised_Opt",
                                save_path=self.save_path)

        self.log.info("  Noised->Opt: PIB %.4f->%.4f (%+.1f%%), SR %.4f->%.4f (%+.1f%%) | %.1fs",
                      res_noised["pib_ratio"], res_opt["pib_ratio"],
                      (res_opt["pib_ratio"] / res_noised["pib_ratio"] - 1) * 100,
                      res_noised["sr"], res_opt["sr"],
                      (res_opt["sr"] / res_noised["sr"] - 1) * 100,
                      time.time() - self._t_stage)

    # ==================================================================
    # Stage 4: 偏转相位（可选）
    # ==================================================================
    def stage4_steer(self, res_opt_unsteered):
        """在优化后相位上叠加偏转相位并分析效果。

        参数:
            res_opt_unsteered: Stage 3 返回的优化后（未偏转）分析结果.
        """
        self._t_stage = time.time()
        self.log.info("Applying steering (%.2f°, %.2f°) ...",
                      self.cfg.scan_x, self.cfg.scan_y)

        steered_opt_df = BeamSteerer.apply_steering(self.noisy_df, self.cfg.scan_x, self.cfg.scan_y)
        steered_ideal_df = BeamSteerer.apply_steering(self.base_df, self.cfg.scan_x, self.cfg.scan_y)

        E_steered_ideal = propagate(self.screen.X, self.screen.Y, self.cfg.z_distance, steered_ideal_df)
        I_steered_ideal = np.abs(E_steered_ideal) ** 2
        I_steered_max = np.max(I_steered_ideal)
        I_steered_norm = self._normalize(I_steered_ideal, I_steered_max)
        res_steered = self.analyzer.analyze(I_steered_ideal, I_steered_ideal)

        plot_full_beam_set(I_steered_norm, res_steered, "03_Ideal_Steered_Ref",
                           self.save_path, self.cfg.angle_limit, res_steered)

        E_opt_steered = propagate(self.screen.X, self.screen.Y, self.cfg.z_distance, steered_opt_df)
        I_opt_steered = np.abs(E_opt_steered) ** 2
        I_opt_steered_norm = self._normalize(I_opt_steered, I_steered_max)
        res_opt_steered = self.analyzer.analyze(I_opt_steered, I_steered_ideal)

        plot_full_beam_set(I_opt_steered_norm, res_opt_steered, "04_Optimized_Steered",
                           self.save_path, self.cfg.angle_limit, res_steered)
        plot_full_beam_set(I_opt_steered_norm, res_steered, "04_Optimized_Steered_with_Ref",
                           self.save_path, self.cfg.angle_limit, res_steered)

        comparison_dict_steered = {"Ideal Steered": I_steered_norm,
                                   "Optimized+Steered": I_opt_steered_norm}
        plot_beam_1d_comparison(profiles_dict=comparison_dict_steered, angle_limit=self.cfg.angle_limit,
                                results=res_steered, title_suffix="Steered_Opt_vs_Ideal",
                                save_path=self.save_path)

        self.log.info("  Optimized → Optimized+Steered: PIB %.4f→%.4f (%.1fs)",
                      res_opt_unsteered["pib_ratio"], res_opt_steered["pib_ratio"], time.time() - self._t_stage)

    # ==================================================================
    # 收尾
    # ==================================================================
    @staticmethod
    def _normalize(I, max_val):
        return I / max_val if max_val > 0 else I

    def finish(self):
        """打印总耗时并返回输出路径。"""
        t_used = time.time() - self.t_start
        self.log.info("Simulation complete.  Time: %.1f s  |  Saved: %s",
                      t_used, self.save_path)
        return self.save_path
