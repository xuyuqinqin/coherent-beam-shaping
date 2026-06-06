# -*- coding: utf-8 -*-
"""Shared test fixtures."""

import sys, os
import pytest
import numpy as np

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config


@pytest.fixture
def cfg():
    """Return a clean Config with small N_pts for fast tests."""
    c = Config()
    c.wavelength = 1.064e-6
    c.seed = 42
    c.N_pts = 256
    c.max_iter = 10
    c.n = 4
    return c
