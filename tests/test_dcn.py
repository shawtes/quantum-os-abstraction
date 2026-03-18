"""Tests for DCN computation edge cases and properties."""

import pytest
from qiskit import QuantumCircuit

from src.scheduler import compute_dcn


class TestDCNProperties:
    def test_dcn_non_negative(self):
        """DCN should always be non-negative."""
        for n in range(1, 5):
            qc = QuantumCircuit(n, n)
            for i in range(n):
                qc.h(i)
            qc.measure(range(n), range(n))
            assert compute_dcn(qc) >= 0

    def test_dcn_increases_with_mid_measurements(self):
        """More mid-circuit measurements should increase DCN."""
        qc1 = QuantumCircuit(3, 3)
        qc1.h(0)
        qc1.measure(0, 0)
        qc1.h(1)
        qc1.measure([1, 2], [1, 2])

        qc2 = QuantumCircuit(3, 3)
        qc2.h(0)
        qc2.measure(0, 0)
        qc2.h(1)
        qc2.measure(1, 1)
        qc2.h(2)
        qc2.measure(2, 2)

        assert compute_dcn(qc2) >= compute_dcn(qc1)

    def test_dcn_terminal_measurements_only(self):
        """A circuit with only terminal measurements should have DCN=0."""
        qc = QuantumCircuit(4, 4)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.cx(2, 3)
        qc.measure([0, 1, 2, 3], [0, 1, 2, 3])
        assert compute_dcn(qc) == 0

    def test_dcn_multiple_resets(self):
        """Multiple resets should each count toward DCN."""
        qc = QuantumCircuit(1, 1)
        qc.h(0)
        qc.reset(0)
        qc.h(0)
        qc.reset(0)
        qc.h(0)
        qc.measure(0, 0)
        assert compute_dcn(qc) == 2
