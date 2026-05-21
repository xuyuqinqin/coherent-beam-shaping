import numpy as np
import cupy as cp

from optimizers.spgd import SPGD


class DynamicNoiseOptimizer(SPGD):
    """
    SPGD optimizer with dynamic Gaussian noise injection.

    Extends SPGD by adding small Gaussian perturbations at each iteration
    to simulate real-time phase jitter in the array elements.
    """

    def __init__(self, n_elements: int, config):
        super().__init__(n_elements, config)
        self.history['gaussian_noise_history'] = []

    def _post_iteration_hook(self, curr_phases: cp.ndarray):
        """Inject Gaussian noise to simulate dynamic phase jitter."""
        noise = cp.asarray(np.random.normal(0, 0.03, size=self.n_elements))
        curr_phases += noise
        self.history['gaussian_noise_history'].append(cp.asnumpy(noise.copy()))

    # Backward compatibility alias
    def run_optimization_with_noise(self, initial_phases, eval_func):
        return self.optimize(initial_phases, eval_func)
