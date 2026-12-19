import numpy as np

from ..core.numerical_solver import AbsSolver


class EulerSolver(AbsSolver):
    """Basic forward Euler solver"""

    def solve(
        self,
        start_values: np.ndarray,
        start_time: float,
        time_step: float,
        input_vec: np.ndarray,
    ) -> np.ndarray:
        """Advance the state by `time_step`, holding `input_vec` constant."""
        return start_values + time_step * self.derivative(
            start_time, start_values, input_vec
        )
