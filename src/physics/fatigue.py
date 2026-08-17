"""
Fatigue analysis models.

Implements:
- S-N curve (Wöhler curve): N_f = (S_a / S_ref)^(-1/b) * N_ref
- Palmgren-Miner linear damage rule: D = sum(n_i / N_fi)
- Simplified rainflow cycle counting from stress history
"""

import torch
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SNProperties:
    """S-N curve parameters."""
    S_ult: float       # Ultimate tensile strength (Pa)
    S_endurance: float # Endurance limit (Pa) -- fatigue limit at N_ref
    b: float = -0.085  # Basquin slope (negative)
    N_ref: float = 1e6 # Reference cycle count at S_endurance


class SNFatigue:
    """
    S-N fatigue model with Palmgren-Miner damage accumulation.

    S-N relationship: S_a = S_f' * (2*N_f)^b  (Basquin's equation)
    Simplified: N_f = N_ref * (S_a / S_endurance)^(1/b) for S_a > S_endurance
    """

    def __init__(self, props: SNProperties):
        self.S_ult = props.S_ult
        self.S_end = props.S_endurance
        self.b = props.b
        self.N_ref = props.N_ref

    def cycles_to_failure(self, stress_amplitude: np.ndarray) -> np.ndarray:
        """
        Compute N_f for each stress amplitude from S-N curve.

        N_f = N_ref * (S_a / S_end)^(1/b)
        Below endurance limit: N_f = inf
        """
        N_f = np.full_like(stress_amplitude, np.inf, dtype=float)
        mask = stress_amplitude > self.S_end
        if mask.any():
            ratio = stress_amplitude[mask] / self.S_end
            N_f[mask] = self.N_ref * ratio**(1.0 / self.b)
        return N_f

    def miner_damage(
        self,
        stress_amplitudes: np.ndarray,  # (M,) stress amplitude for each cycle group
        cycle_counts: np.ndarray,       # (M,) actual cycles at each amplitude
    ) -> float:
        """
        Palmgren-Miner cumulative damage:
        D = sum(n_i / N_fi)
        Failure when D >= 1.0
        """
        N_f = self.cycles_to_failure(stress_amplitudes)
        damage = np.sum(cycle_counts / N_f)
        return float(damage)

    def life_prediction(
        self,
        stress_amplitudes: np.ndarray,
        cycle_counts: np.ndarray
    ) -> Tuple[float, float]:
        """
        Returns (damage, remaining_life_fraction).
        remaining_life = (1 - D) as fraction of used damage.
        """
        D = self.miner_damage(stress_amplitudes, cycle_counts)
        remaining = max(0.0, 1.0 - D)
        return D, remaining


def rainflow_count(stress_history: np.ndarray) -> List[Tuple[float, float, int]]:
    """
    Simplified rainflow cycle counting (ASTM E1049).

    Args:
        stress_history: 1D array of stress values over time

    Returns:
        List of (range, mean, count) tuples
    """
    # Find turning points (peaks and valleys)
    diff = np.diff(stress_history)
    sign_change = np.diff(np.sign(diff))
    tp_idx = np.where(sign_change != 0)[0] + 1
    tp_idx = np.concatenate([[0], tp_idx, [len(stress_history) - 1]])
    turning_points = stress_history[tp_idx]

    # Rainflow counting algorithm
    cycles = []
    stack = []

    for pt in turning_points:
        stack.append(pt)

        while len(stack) >= 4:
            # Check last 4 points
            s1, s2, s3, s4 = stack[-4], stack[-3], stack[-2], stack[-1]
            r1 = abs(s2 - s1)
            r2 = abs(s3 - s2)
            r3 = abs(s4 - s3)

            if r2 <= r1 and r2 <= r3:
                # Count as full cycle
                amplitude = r2 / 2
                mean = (s2 + s3) / 2
                cycles.append((r2, mean, 1))
                stack.pop(-2)
                stack.pop(-2)
            else:
                break

    # Remaining half-cycles
    for i in range(len(stack) - 1):
        r = abs(stack[i + 1] - stack[i])
        mean = (stack[i] + stack[i + 1]) / 2
        cycles.append((r, mean, 1))  # Count each as 0.5, simplified to 1

    return cycles


class FatiguePINN:
    """
    PINN-based fatigue life prediction.

    Strategy:
    1. Use StaticSolver2D to get stress field under unit load
    2. Scale by actual load history to get stress time series at each point
    3. Apply rainflow counting + Palmgren-Miner to predict damage field
    """

    def __init__(self, sn_props: SNProperties):
        self.sn = SNFatigue(sn_props)

    def compute_damage_field(
        self,
        sigma_vm_unit: np.ndarray,  # (N,) Von Mises stress per unit load
        load_history: np.ndarray,    # (T,) load amplitude vs time
    ) -> np.ndarray:
        """
        Compute fatigue damage at each spatial point.

        Args:
            sigma_vm_unit: Von Mises stress field for unit load (from static PINN)
            load_history: Time series of load amplitude

        Returns:
            damage: (N,) damage index at each spatial point
        """
        damage = np.zeros(len(sigma_vm_unit))

        for i, sigma_unit in enumerate(sigma_vm_unit):
            # Scale stress history
            stress_history = sigma_unit * load_history

            # Rainflow count
            cycles = rainflow_count(stress_history)
            if not cycles:
                continue

            ranges = np.array([c[0] for c in cycles])
            amplitudes = ranges / 2.0
            counts = np.array([c[2] for c in cycles], dtype=float)

            # Palmgren-Miner
            damage[i] = self.sn.miner_damage(amplitudes, counts)

        return damage
