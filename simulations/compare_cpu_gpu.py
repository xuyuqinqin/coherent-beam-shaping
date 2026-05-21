import numpy as np
import cupy as cp
import time
import pandas as pd

from core.models import coherent_synthesis_cpu, coherent_synthesis_vectorized_cpu, coherent_synthesis_gpu
from config import default_cfg as cfg
from core.factory import get_array_config
from physics.screen import generate_screen_coordinates

ITERATIONS = 10


def run_benchmark():
    # 生成观察屏物理坐标
    X_screen, Y_screen, theta_axis, THETA_X, THETA_Y = generate_screen_coordinates(
        cfg.angle_limit, cfg.N_pts, cfg.z_distance
    )

    cfg.N_pts = 512


    # 2. 生成基础阵列 (中心位置)
    print(f"Generating base {cfg.mode} array...")
    base_df = get_array_config(
        mode=cfg.mode,
        n=cfg.n, spacing=cfg.spacing,
        wavelength=cfg.wavelength, omega_0=cfg.omega_0
    )
    # -------------------------
    # 测试 CPU 循环版
    # -------------------------
    start_time = time.time()
    for _ in range(ITERATIONS):
        field_cpu = coherent_synthesis_cpu(X_screen, Y_screen, cfg.z_distance, base_df)
    cpu_time = (time.time() - start_time) / ITERATIONS
    print(f"CPU 循环版平均耗时: {cpu_time:.4f} s")

    # -------------------------
    # 测试 CPU 向量化版
    # -------------------------
    start_time = time.time()
    for _ in range(ITERATIONS):
        field_vec_cpu = coherent_synthesis_vectorized_cpu(X_screen, Y_screen, cfg.z_distance, base_df)
    vec_cpu_time = (time.time() - start_time) / ITERATIONS
    print(f"CPU 向量化版平均耗时: {vec_cpu_time:.4f} s")

    # -------------------------
    # 测试 GPU 向量化版
    # -------------------------
    # 先预热 GPU
    _ = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, base_df)

    start_time = time.time()
    for _ in range(ITERATIONS):
        field_gpu = coherent_synthesis_gpu(X_screen, Y_screen, cfg.z_distance, base_df)
    gpu_time = (time.time() - start_time) / ITERATIONS
    print(f"GPU 向量化版平均耗时: {gpu_time:.4f} s")


if __name__ == "__main__":
    run_benchmark()