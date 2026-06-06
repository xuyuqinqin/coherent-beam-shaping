# -*- coding: utf-8 -*-
"""Verify GPU propagation matches CPU reference."""

import sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from core.factory import get_array_config
from core.models import (
    coherent_synthesis_gpu,
    coherent_synthesis_vectorized_cpu,
)


class TestPropagation:
    """GPU vs CPU consistency tests."""

    def test_gpu_matches_cpu_float32(self):
        """float32 GPU should closely match float64 CPU."""
        from physics.screen import Screen
        cfg = Config()
        cfg.wavelength = 1.064e-6
        cfg.N_pts = 200
        cfg.n = 4
        cfg.seed = 42

        screen = Screen.symmetric(cfg.angle_limit, cfg.N_pts, cfg.z_distance)
        df = get_array_config("grid", n=cfg.n, spacing=cfg.spacing,
                              wavelength=cfg.wavelength, omega_0=cfg.omega_0)

        # CPU reference (float64)
        E_cpu = coherent_synthesis_vectorized_cpu(
            screen.X, screen.Y, cfg.z_distance, df)
        I_cpu = np.abs(E_cpu) ** 2

        # GPU (float32)
        E_gpu = coherent_synthesis_gpu(
            screen.X, screen.Y, cfg.z_distance, df, use_float64=False)
        I_gpu = np.abs(E_gpu) ** 2

        max_diff = np.max(np.abs(I_gpu - I_cpu))
        rel_diff = max_diff / np.max(I_cpu)
        print(f"float32 vs CPU: max_diff={max_diff:.2e}, rel={rel_diff:.2e}")
        assert rel_diff < 0.01, f"Relative difference too large: {rel_diff}"

    def test_gpu_matches_cpu_float64(self):
        """float64 GPU should match CPU near-perfectly."""
        from physics.screen import Screen
        cfg = Config()
        cfg.wavelength = 1.064e-6
        cfg.N_pts = 200
        cfg.n = 4
        cfg.seed = 42

        screen = Screen.symmetric(cfg.angle_limit, cfg.N_pts, cfg.z_distance)
        df = get_array_config("grid", n=cfg.n, spacing=cfg.spacing,
                              wavelength=cfg.wavelength, omega_0=cfg.omega_0)

        E_cpu = coherent_synthesis_vectorized_cpu(
            screen.X, screen.Y, cfg.z_distance, df)
        I_cpu = np.abs(E_cpu) ** 2

        E_gpu = coherent_synthesis_gpu(
            screen.X, screen.Y, cfg.z_distance, df, use_float64=True)
        I_gpu = np.abs(E_gpu) ** 2

        max_diff = np.max(np.abs(I_gpu - I_cpu))
        rel_diff = max_diff / np.max(I_cpu)
        print(f"float64 vs CPU: max_diff={max_diff:.2e}, rel={rel_diff:.2e}")
        assert rel_diff < 1e-6, f"Relative difference too large: {rel_diff}"


class TestSPGD:
    """SPGD optimizer smoke tests."""

    def test_spgd_runs(self, cfg):
        """SPGD should complete without error."""
        from simulations.pipeline import SPGDPipeline
        from optimizers.spgd import SPGD

        p = SPGDPipeline(cfg, output_subdir="_test")
        p.stage0_ideal_beam()
        p.stage1_add_noise()
        opt = SPGD(len(p.base_df), cfg)
        phases, hist = p.stage2_optimize(opt)
        assert len(hist["metrics"]) == cfg.max_iter
        assert hist["best_metrics"][-1] > 0

    def test_dynamic_noise_runs(self, cfg):
        """DynamicNoiseOptimizer should complete without error."""
        from simulations.pipeline import SPGDPipeline
        from optimizers.spgd_with_noise import DynamicNoiseOptimizer

        cfg.dynamic_noise_std = 0.1
        p = SPGDPipeline(cfg, output_subdir="_test")
        p.stage0_ideal_beam()
        p.stage1_add_noise()
        opt = DynamicNoiseOptimizer(len(p.base_df), cfg, noise_interval=5)
        phases, hist = p.stage2_optimize(opt)
        assert len(hist["metrics"]) == cfg.max_iter
        assert "gaussian_noise_history" in hist

    def test_reproducibility(self, cfg):
        """Same seed should produce identical results."""
        from simulations.pipeline import SPGDPipeline
        from optimizers.spgd import SPGD

        results = []
        for _ in range(2):
            p = SPGDPipeline(cfg, output_subdir="_test")
            p.stage0_ideal_beam()
            p.stage1_add_noise()
            opt = SPGD(len(p.base_df), cfg)
            _, hist = p.stage2_optimize(opt)
            results.append(hist["best_metrics"][-1])
        assert abs(results[0] - results[1]) < 1e-10
