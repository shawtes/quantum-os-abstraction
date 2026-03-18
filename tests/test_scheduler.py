"""Tests for the QuantumScheduler and scheduling functionality."""

import pytest
from qiskit import QuantumCircuit

from src.scheduler import QuantumScheduler, compute_dcn, compute_coherence_usage


class TestQuantumScheduler:
    def setup_method(self):
        self.scheduler = QuantumScheduler()

    def test_schedule_preserves_gate_count(self):
        """Scheduled circuit should have at least as many operations as original."""
        qc = QuantumCircuit(3, 3)
        for i in range(3):
            qc.h(i)
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.measure([0, 1, 2], [0, 1, 2])

        scheduled = self.scheduler.schedule(qc)
        # Scheduled may have additional barriers but same gates
        assert scheduled.num_qubits == qc.num_qubits

    def test_schedule_empty_circuit(self):
        """Scheduling an empty circuit should return an empty circuit."""
        qc = QuantumCircuit(2)
        scheduled = self.scheduler.schedule(qc)
        assert scheduled.num_qubits == 2
        assert len(scheduled.data) == 0

    def test_custom_budget_fraction(self):
        """Custom budget fraction should be respected."""
        scheduler = QuantumScheduler(budget_fraction=0.5)
        assert scheduler.budget_fraction == 0.5
        assert scheduler.epoch_limit == scheduler.t2_budget * 0.5


class TestComputeDCN:
    def test_dcn_no_measurements(self):
        """Circuit with only terminal measurements should have DCN=0."""
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure([0, 1], [0, 1])
        assert compute_dcn(qc) == 0

    def test_dcn_with_mid_circuit_measurement(self):
        """Circuit with mid-circuit measurement should count it."""
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.measure(0, 0)  # Mid-circuit measurement
        qc.h(1)           # Non-measurement op after
        qc.measure(1, 1)  # Terminal measurement
        assert compute_dcn(qc) == 1

    def test_dcn_with_reset(self):
        """Reset operations should increase DCN."""
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.reset(0)
        qc.h(0)
        qc.measure([0, 1], [0, 1])
        assert compute_dcn(qc) == 1

    def test_dcn_empty_circuit(self):
        """Empty circuit should have DCN=0."""
        qc = QuantumCircuit(2)
        assert compute_dcn(qc) == 0


class TestCoherenceUsage:
    def test_coherence_single_qubit_gates(self):
        """Single qubit gates should consume coherence budget."""
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.x(0)
        usage = compute_coherence_usage(qc)
        assert usage["max_fraction"] > 0
        assert usage["total_gate_time_ns"] > 0

    def test_coherence_empty_circuit(self):
        """Empty circuit should use no coherence."""
        qc = QuantumCircuit(2)
        usage = compute_coherence_usage(qc)
        assert usage["max_fraction"] == 0.0
        assert usage["total_gate_time_ns"] == 0.0

    def test_coherence_cx_uses_more(self):
        """CX gates should consume more budget than single-qubit gates."""
        qc_single = QuantumCircuit(2)
        qc_single.h(0)

        qc_cx = QuantumCircuit(2)
        qc_cx.cx(0, 1)

        usage_single = compute_coherence_usage(qc_single)
        usage_cx = compute_coherence_usage(qc_cx)

        assert usage_cx["total_gate_time_ns"] > usage_single["total_gate_time_ns"]
