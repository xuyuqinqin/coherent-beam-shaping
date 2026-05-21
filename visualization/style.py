"""Shared matplotlib style configuration for publication-quality figures."""

import matplotlib.pyplot as plt


def setup_publication_style():
    """Apply Times New Roman + STIX math font, suitable for Optica/Nature Photonics."""
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['mathtext.fontset'] = 'stix'
