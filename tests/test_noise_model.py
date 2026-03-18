"""Tests for the noise model module."""

import pytest
from qiskit_aer.noise import NoiseModel

from src.noise_model import (
    build_willow_noise_model,
    get_coherence_budget,
    gate_time_fraction,
    T1, T2, SINGLE_GATE_TIME, CX_GATE_TIME,
)


class TestNoiseModel:
    def test_build_returns_noise_model(self):
        """build_willow_noise_model should return a valid NoiseModel."""
        model = build_willow_noise_model()
        assert isinstance(model, NoiseModel)

    def test_custom_parameters(self):
        """Should accept custom T1/T2 parameters."""
        model = build_willow_noise_model(t1=100e-6, t2=150e-6)
        assert isinstance(model, NoiseModel)

    def test_constants_reasonable(self):
        """Physical constants should be in reasonable ranges."""
        assert 1e-6 < T1 < 1e-3   # microseconds to milliseconds
        assert 1e-6 < T2 < 1e-3
        assert T2 <= 2 * T1        # T2 ≤ 2*T1 (physical constraint)
        assert SINGLE_GATE_TIME < CX_GATE_TIME  # CX slower than single


class TestCoherenceBudget:
    def test_returns_t2(self):
        assert get_coherence_budget() == T2

    def test_custom_t2(self):
        assert get_coherence_budget(100e-6) == 100e-6


class TestGateTimeFraction:
    def test_zero_gates(self):
        assert gate_time_fraction(0, 0) == 0.0

    def test_positive_fraction(self):
        frac = gate_time_fraction(10, 5)
        assert 0 < frac < 1  # Should be small fraction of T2

    def test_more_gates_more_fraction(self):
        f1 = gate_time_fraction(10, 0)
        f2 = gate_time_fraction(100, 0)
        assert f2 > f1
