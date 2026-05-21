"""Observation screen coordinate generation for far-field simulation."""

import numpy as np


def generate_screen_coordinates(angle_limit: float, n_pts: int, z_distance: float):
    """
    Generate physical screen coordinates for far-field observation.

    Returns:
        X_screen, Y_screen: 2D arrays of physical coordinates (m)
        theta_axis: 1D array of angle values (deg), size n_pts
        THETA_X, THETA_Y: 2D arrays of angle values (deg), shape (n_pts, n_pts)
    """
    theta_axis = np.linspace(-angle_limit, angle_limit, n_pts)
    THETA_X, THETA_Y = np.meshgrid(theta_axis, theta_axis)
    X_screen = z_distance * np.tan(np.deg2rad(THETA_X))
    Y_screen = z_distance * np.tan(np.deg2rad(THETA_Y))
    return X_screen, Y_screen, theta_axis, THETA_X, THETA_Y
