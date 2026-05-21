from simulations.basic_farfield_sim import run_basic_farfield_simulation
from simulations.spgd_sim import run_spgd_simulation
from simulations.noised_farfield_sim import run_noised_farfield_simulation
from simulations.steered_farfiled_sim import run_steered_farfield_simulation
from config import default_cfg as cfg

from simulations.FWHM_sim import run_fwhm_simulation 
from simulations.FOV_sim import run_fwhm_vary_d_simulation
from simulations.spgd_noise_sim import run_spgd_noise_simulation
from simulations.FWHM_sim_lambda_verify import plot_fwhm_wavelength_verify

if __name__ == "__main__":


# #1 基础光场模拟
# #------------------------------------------------
#     for wavelength in [1.064e-6, 1.55e-6]:
#         for mode in ["1d", "grid"]:
#             cfg.reset()
#             cfg.n = 16
#             cfg.mode = mode
#             cfg.wavelength = wavelength

#             run_basic_farfield_simulation()
#             cfg.spacing = 0.75e-6
#             cfg.omega_0 = 0.2e-6
#             cfg.angle_limit = 90
#             run_basic_farfield_simulation()
# #------------------------------------------------
# #2 半高宽度随 n 的变化 1d
# #------------------------------------------------
    # cfg.reset()
    # cfg.mode = "1d"
    # run_fwhm_simulation([4, 8, 16, 64, 128, 256, 1024])
    # cfg.reset()
    # cfg.mode = "1d"
    # cfg.wavelength = 1.064e-6
    # run_fwhm_simulation([4, 8, 16, 64, 128, 256, 1024])
# #------------------------------------------------
# #3 半高宽度随 n 的变化 2d
# #------------------------------------------------
#     for wavelength in [1.064e-6, 1.55e-6]:
#         cfg.reset()
#         cfg.wavelength = wavelength
#         cfg.mode = "grid"
#         cfg.N_pts = 512
#         for n in [2, 4, 8, 12, 16, 32]:
#             cfg.n = n
#             run_basic_farfield_simulation()
#             cfg.scan_x = 0.2
#             cfg.scan_y = 0.3
#             run_steered_farfield_simulation()
# #------------------------------------------------
# #4 半高宽度随波长的变化验证
# #------------------------------------------------
#     cfg.reset()
#     plot_fwhm_wavelength_verify()
# #------------------------------------------------
# #5 OFPA扫描光束模拟0.2 0.3
# #------------------------------------------------
#     for wavelength in [1.064e-6, 1.55e-6]:
#         cfg.reset()
#         cfg.n = 16

#         cfg.wavelength = wavelength

#         cfg.mode = "grid"
#         cfg.scan_x = 0.2
#         run_steered_farfield_simulation()
#         cfg.scan_y = 0.3
#         run_steered_farfield_simulation()
# #------------------------------------------------
# #6 OFPA扫描光束模拟0.2 0.4 0.6 0.8
# #------------------------------------------------
#     cfg.reset()
#     cfg.n = 16

#     cfg.wavelength = 1.55e-6

#     cfg.mode = "grid"
#     cfg.scan_y = 0
#     for scan_x in [0.2, 0.4, 0.6, 0.8]:
#         cfg.scan_x = scan_x
#         run_steered_farfield_simulation()
    
#     cfg.reset()
#     cfg.n = 16

#     cfg.wavelength = 1.064e-6

#     cfg.mode = "grid"
#     cfg.scan_y = 0
#     for scan_x in [0.2, 0.4, 0.6, 0.8]:
#         cfg.scan_x = scan_x/2
#         run_steered_farfield_simulation()
# # ------------------------------------------------
# #7 OPA扫描光束模拟
# #------------------------------------------------
#     for wavelength in [1.064e-6, 1.55e-6]:
#         cfg.reset()
#         cfg.n = 16

#         cfg.wavelength = wavelength

#         cfg.mode = "grid"

#         cfg.spacing = 0.75e-6
#         cfg.omega_0 = 0.2e-6
#         cfg.angle_limit = 90
#         cfg.scan_y = 30
#         cfg.scan_x = 20

#         run_steered_farfield_simulation()
# #------------------------------------------------
# #8 FWHM随d变化
# #------------------------------------------------
#     for wavelength in [1.064e-6, 1.55e-6]:
#         cfg.reset()
#         cfg.n = 16

#         cfg.wavelength = wavelength

#         cfg.mode = "grid"

#         run_fwhm_vary_d_simulation([0.75e-6, 1.55e-6, 2.0e-6, 3.0e-6, 4.0e-6, 5.0e-6])
# #------------------------------------------------
# #9 噪声模拟
# #------------------------------------------------
#     for wavelength in [1.064e-6, 1.55e-6]:
#         cfg.reset()
#         cfg.n = 16

#         cfg.wavelength = wavelength

#         cfg.mode = "grid"

#         run_noised_farfield_simulation()
#         cfg.scan_x = 0.2
#         cfg.scan_y = 0.3

#         run_noised_farfield_simulation()

#         cfg.spacing = 0.75e-6
#         cfg.omega_0 = 0.2e-6
#         cfg.angle_limit = 90

#         cfg.scan_x = 0
#         cfg.scan_y = 0

#         run_noised_farfield_simulation()
# # -------------------------------------------------
# #10 SPGD模拟
# #-------------------------------------------------
#     for wavelength in [1.064e-6, 1.55e-6]:
#         cfg.reset()
#         cfg.target_metric = 1
#         cfg.N_pts = 512
#         cfg.wavelength = wavelength

#         run_spgd_simulation()
# #-------------------------------------------------
# #11 SPGD扫描0.2,0.3
# #-------------------------------------------------
#     for wavelength in [1.064e-6, 1.55e-6]:
#         cfg.reset()
#         cfg.target_metric = 1
#         cfg.N_pts = 512
#         cfg.wavelength = wavelength

#         cfg.scan_x = 0.2
#         cfg.scan_y = 0.3

#         run_spgd_simulation()
# #-------------------------------------------------
# #12 SPGD动态噪声扫描模拟 0.2 0.3
# #-------------------------------------------------
#     for wavelength in [1.064e-6, 1.55e-6]:
#         cfg.reset()
#         cfg.N_pts = 512
#         cfg.wavelength = wavelength

#         cfg.scan_x = 0.2
#         cfg.scan_y = 0.3

#         run_spgd_noise_simulation()
# #-------------------------------------------------
# #13 不同seed下SPGD
# #-------------------------------------------------
#     for wavelength in [1.064e-6, 1.55e-6]:
#         cfg.reset()
#         cfg.N_pts = 512
#         cfg.target_metric = 1  
#         cfg.wavelength = wavelength

#         seed_list = [2003, 12, 6, 2005, 5, 21, 42, 2026, 2022, 650]  # 10个不同的随机种子，确保结果的统计意义

#         for seed in seed_list:
#             cfg.seed = seed
#             cfg.scan_x = 0.2
#             cfg.scan_y = 0.3
#             run_spgd_simulation()
#             run_spgd_noise_simulation()


    for wavelength in [1.064e-6, 1.55e-6]:
        cfg.reset()

        cfg.wavelength = wavelength

        cfg.mode = "grid"

        # cfg.scan_x = 0.1
        # cfg.scan_y = 0
        # run_steered_farfield_simulation()

        # cfg.scan_x = 0.2
        # cfg.scan_y = 0
        # run_steered_farfield_simulation()

        # cfg.scan_x = 0.3
        # cfg.scan_y = 0
        # run_steered_farfield_simulation()

        # cfg.scan_x = 0.1       
        # cfg.scan_y = 0.1
        # run_steered_farfield_simulation()
        
        # cfg.scan_x = 0.2       
        # cfg.scan_y = 0.2
        # run_steered_farfield_simulation()

        # cfg.scan_x = 0.3       
        # cfg.scan_y = 0.3
        # run_steered_farfield_simulation()

        cfg.scan_x = 0
        cfg.scan_y = 0.1
        run_steered_farfield_simulation()

        cfg.scan_x = 0
        cfg.scan_y = 0.2
        run_steered_farfield_simulation()

        cfg.scan_x = 0
        cfg.scan_y = 0.3
        run_steered_farfield_simulation()