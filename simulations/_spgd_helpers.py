"""Shared helper functions for SPGD simulation files."""

import os
import numpy as np
import pandas as pd

from visualization.plot_beam_2D import plot_beam_2d_pro
from visualization.plot_beam_1D import plot_beam_1d_pro, plot_beam_1d_pro_mark


def plot_full_beam_set(I_norm, res, prefix, save_path, angle_limit, ref_res=None):
    """Plot a complete figure set for one stage: 3 x 2D + 2 x 1D."""
    plot_beam_2d_pro(I_norm, res, angle_limit, f"{prefix}_NoMark",
                     save_path, show_bucket=False, show_main_lobe=False)
    plot_beam_2d_pro(I_norm, res, angle_limit, f"{prefix}_MainLobe",
                     save_path, show_bucket=False, show_main_lobe=True)
    plot_beam_2d_pro(I_norm, res, angle_limit, f"{prefix}_bucket",
                     save_path, show_bucket=True, show_main_lobe=False)

    plot_beam_1d_pro(I_norm, angle_limit, ref_res or res, prefix, save_path)
    plot_beam_1d_pro_mark(I_norm, angle_limit, ref_res or res, prefix, save_path)


def analyze_phase_noise(base_df, distorted_df, phase_std_rad, save_path):
    """Compute phase noise statistics between base and distorted DataFrames."""
    phase_error = distorted_df['phase'].values - base_df['phase'].values

    stats = {
        'phase_std_set_rad': phase_std_rad,
        'phase_std_set_deg': np.rad2deg(phase_std_rad),
        'error_mean_rad': float(phase_error.mean()),
        'error_std_rad': float(phase_error.std(ddof=1)),
        'error_rms_rad': float(np.sqrt(np.mean(phase_error**2))),
        'error_max_rad': float(phase_error.max()),
        'error_min_rad': float(phase_error.min()),
    }

    pd.DataFrame([stats]).to_csv(os.path.join(save_path, "phase_noise_statistics.csv"), index=False)

    print(f"相位噪声统计 - sigma: {np.rad2deg(phase_std_rad):.2f} deg, "
          f"实际 std: {stats['error_std_rad']:.4f} rad")
