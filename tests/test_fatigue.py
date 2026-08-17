"""
Tests for fatigue analysis modules: S-N curves, Palmgren-Miner, rainflow counting.
"""

import pytest
import numpy as np

from src.physics.fatigue import SNFatigue, SNProperties, FatiguePINN, rainflow_count


class TestSNFatigue:
    """Tests for S-N curve fatigue model."""

    @pytest.fixture
    def steel_sn(self):
        props = SNProperties(
            S_ult=600e6,
            S_endurance=200e6,   # endurance limit
            b=-0.085,
            N_ref=1e6,
        )
        return SNFatigue(props)

    def test_below_endurance_infinite_life(self, steel_sn):
        """Stress below endurance limit -> infinite life."""
        S_a = np.array([50e6, 100e6, 199e6])  # all below 200 MPa
        N_f = steel_sn.cycles_to_failure(S_a)

        assert np.all(np.isinf(N_f))

    def test_at_endurance_limit(self, steel_sn):
        """Exactly at endurance limit -> inf (strict > means boundary belongs to safe zone)."""
        S_a = np.array([steel_sn.S_end])
        N_f = steel_sn.cycles_to_failure(S_a)

        # mask uses strict >, so S_a == S_end returns inf
        assert np.isinf(N_f[0])

    def test_just_above_endurance_near_nref(self, steel_sn):
        """Stress just above endurance limit -> N_f finite and near N_ref."""
        S_a = np.array([steel_sn.S_end * (1 + 1e-6)])
        N_f = steel_sn.cycles_to_failure(S_a)

        assert np.isfinite(N_f[0])
        assert np.isclose(N_f[0], steel_sn.N_ref, rtol=1e-3)

    def test_above_endurance_finite_life(self, steel_sn):
        """Stress above endurance limit -> finite N_f."""
        S_a = np.array([250e6, 400e6])
        N_f = steel_sn.cycles_to_failure(S_a)

        assert np.all(np.isfinite(N_f))
        assert np.all(N_f > 0)

    def test_higher_stress_fewer_cycles(self, steel_sn):
        """Higher stress amplitude -> fewer cycles to failure."""
        S_low = np.array([250e6])
        S_high = np.array([400e6])

        N_low = steel_sn.cycles_to_failure(S_low)
        N_high = steel_sn.cycles_to_failure(S_high)

        assert N_high[0] < N_low[0]

    def test_miner_damage_zero_below_endurance(self, steel_sn):
        """Cycles below endurance: N_f = inf -> D = 0."""
        S_a = np.array([100e6, 150e6])
        n = np.array([1e4, 1e5])

        D = steel_sn.miner_damage(S_a, n)

        assert D == 0.0

    def test_miner_damage_accumulates(self, steel_sn):
        """Damage accumulates correctly from multiple stress levels."""
        S_a = np.array([300e6, 400e6])
        n = np.array([1000.0, 500.0])

        N_f = steel_sn.cycles_to_failure(S_a)
        expected_D = np.sum(n / N_f)
        D = steel_sn.miner_damage(S_a, n)

        assert np.isclose(D, expected_D, rtol=1e-6)

    def test_life_prediction_remaining(self, steel_sn):
        """Remaining life fraction = 1 - D when D < 1."""
        S_a = np.array([250e6])
        # Use exactly N_f/4 cycles -> D = 0.25 -> remaining = 0.75
        N_f = steel_sn.cycles_to_failure(S_a)
        n = np.array([N_f[0] / 4])

        D, remaining = steel_sn.life_prediction(S_a, n)

        assert np.isclose(D, 0.25, rtol=1e-4)
        assert np.isclose(remaining, 0.75, rtol=1e-4)

    def test_life_prediction_no_remaining_at_failure(self, steel_sn):
        """At D >= 1, remaining life = 0."""
        S_a = np.array([300e6])
        N_f = steel_sn.cycles_to_failure(S_a)
        n = np.array([N_f[0] * 1.5])  # 50% overload in cycles

        D, remaining = steel_sn.life_prediction(S_a, n)

        assert D > 1.0
        assert remaining == 0.0


class TestRainflowCount:
    """Tests for rainflow cycle counting."""

    def test_single_full_cycle(self):
        """Simple sinusoidal history with one full cycle."""
        t = np.linspace(0, 2 * np.pi, 100)
        stress = 100e6 * np.sin(t)
        cycles = rainflow_count(stress)

        # Should detect at least one cycle
        assert len(cycles) > 0

    def test_zero_history(self):
        """Constant stress produces no cycles."""
        stress = np.full(50, 100e6)
        cycles = rainflow_count(stress)

        # No variation -> no meaningful cycles
        ranges = [c[0] for c in cycles]
        assert all(r < 1e-3 for r in ranges)

    def test_cycle_ranges_positive(self):
        """All cycle ranges are non-negative."""
        t = np.linspace(0, 4 * np.pi, 200)
        stress = 200e6 * np.sin(t) + 50e6 * np.sin(3 * t)
        cycles = rainflow_count(stress)

        for r, mean, count in cycles:
            assert r >= 0
            assert count > 0

    def test_large_amplitude_detected(self):
        """Larger amplitude cycles are detected."""
        # Simple triangle wave with large amplitude
        stress = np.array([0, 100, 0, 150, 0, -50, 0, 200, 0], dtype=float) * 1e6
        cycles = rainflow_count(stress)

        ranges = [c[0] for c in cycles]
        # At least one cycle should have range > 100 MPa
        assert any(r > 100e6 for r in ranges)

    def test_count_field_positive(self):
        """Count field in every cycle is positive."""
        t = np.linspace(0, 6 * np.pi, 300)
        stress = 100e6 * np.sin(t)
        cycles = rainflow_count(stress)

        for _, _, count in cycles:
            assert count > 0


class TestFatiguePINN:
    """Tests for PINN-based fatigue damage computation."""

    @pytest.fixture
    def fatigue_pinn(self):
        props = SNProperties(S_ult=600e6, S_endurance=200e6, b=-0.085, N_ref=1e6)
        return FatiguePINN(props)

    def test_damage_field_shape(self, fatigue_pinn):
        """Damage field has same shape as stress field."""
        N_points = 100
        sigma_vm_unit = np.ones(N_points) * 1.0   # unit load vm stress
        t = np.linspace(0, 2 * np.pi, 50)
        load_history = 300e6 * np.sin(t)   # cyclic load scaling

        damage = fatigue_pinn.compute_damage_field(sigma_vm_unit, load_history)

        assert damage.shape == (N_points,)

    def test_damage_non_negative(self, fatigue_pinn):
        """Damage is always non-negative."""
        N = 30
        sigma_vm_unit = np.abs(np.random.randn(N)) * 1.5
        t = np.linspace(0, 4 * np.pi, 80)
        load_history = 200e6 * np.sin(t)

        damage = fatigue_pinn.compute_damage_field(sigma_vm_unit, load_history)

        assert np.all(damage >= 0)

    def test_zero_stress_zero_damage(self, fatigue_pinn):
        """Zero load -> no cycles above endurance -> zero damage."""
        N = 20
        sigma_vm_unit = np.ones(N)
        load_history = np.zeros(100)  # no load

        damage = fatigue_pinn.compute_damage_field(sigma_vm_unit, load_history)

        assert np.all(damage == 0.0)

    def test_higher_stress_more_damage(self, fatigue_pinn):
        """Higher unit stress produces more damage at same load history."""
        t = np.linspace(0, 2 * np.pi, 60)
        load_history = 300e6 * np.sin(t)

        sigma_low = np.array([0.5])   # low stress concentration factor
        sigma_high = np.array([2.0])  # high stress concentration factor

        D_low = fatigue_pinn.compute_damage_field(sigma_low, load_history)
        D_high = fatigue_pinn.compute_damage_field(sigma_high, load_history)

        # Higher stress factor -> more damage (or both zero if below endurance)
        assert D_high[0] >= D_low[0]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
