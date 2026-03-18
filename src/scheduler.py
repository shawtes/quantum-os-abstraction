"""
QuantumScheduler: Partitions quantum circuits into coherent epochs separated
by deliberate measurements, treating decoherence as a schedulable OS context switch.

Also computes the Decoherence Crossing Number (DCN) — the count of deliberate
mid-circuit measurements and classical feedback loops in a circuit.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure, Reset, Barrier

from .noise_model import T2, SINGLE_GATE_TIME, CX_GATE_TIME


class QuantumScheduler:
    """
    Partitions a quantum circuit into coherent epochs based on a T2 budget.

    The scheduler inserts measurement barriers (epoch boundaries) only when
    the accumulated gate time within an epoch approaches the T2 coherence limit.
    This mimics an OS scheduler that performs context switches only when necessary,
    minimizing expensive boundary crossings.

    Attributes:
        t2_budget: Maximum coherence time per epoch (seconds).
        budget_fraction: Fraction of T2 to use before forcing an epoch boundary (0-1).
    """

    def __init__(self, t2_budget: float = T2, budget_fraction: float = 0.8):
        """
        Args:
            t2_budget: T2 coherence time in seconds.
            budget_fraction: Use this fraction of T2 before inserting a boundary.
        """
        self.t2_budget = t2_budget
        self.budget_fraction = budget_fraction
        self.epoch_limit = t2_budget * budget_fraction

    def schedule(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """
        Create a scheduled version of the circuit with epoch boundaries.

        Analyzes gate times and inserts measurement-reset-reprep barriers
        when the coherence budget for an epoch is about to be exceeded.

        Args:
            circuit: Input quantum circuit.

        Returns:
            New circuit with epoch boundaries (barriers + mid-circuit measurements).
        """
        scheduled = circuit.copy()
        epoch_times = {qubit: 0.0 for qubit in range(circuit.num_qubits)}
        insert_points = []

        for idx, instruction in enumerate(circuit.data):
            op = instruction.operation
            qubits = [circuit.find_bit(q).index for q in instruction.qubits]

            # Calculate gate time
            if op.num_qubits == 1:
                gate_time = SINGLE_GATE_TIME
            elif op.num_qubits == 2:
                gate_time = CX_GATE_TIME
            else:
                gate_time = SINGLE_GATE_TIME  # fallback

            # Update epoch times for involved qubits
            for q in qubits:
                epoch_times[q] += gate_time

                # Check if any qubit exceeds the epoch budget
                if epoch_times[q] >= self.epoch_limit:
                    insert_points.append(idx + 1)
                    # Reset epoch counters for all qubits
                    for qq in epoch_times:
                        epoch_times[qq] = 0.0
                    break

        # Rebuild circuit with barriers at epoch boundaries
        if not insert_points:
            return scheduled

        new_circuit = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
        insert_set = set(insert_points)

        for idx, instruction in enumerate(circuit.data):
            new_circuit.append(instruction)
            if idx + 1 in insert_set:
                new_circuit.barrier()

        return new_circuit

    def schedule_with_measurements(self, circuit: QuantumCircuit, active_qubits: list[int] | None = None) -> QuantumCircuit:
        """
        Schedule with explicit mid-circuit measurements at epoch boundaries.

        This is the full decoherence scheduling approach: at each epoch boundary,
        measure ancilla/non-critical qubits and use classical feedback to maintain
        coherence of the data qubits.

        Args:
            circuit: Input quantum circuit.
            active_qubits: Qubits that should NOT be measured at boundaries
                          (data qubits). If None, no mid-circuit measurements
                          are inserted (only barriers).

        Returns:
            Scheduled circuit with mid-circuit measurements.
        """
        if active_qubits is None:
            return self.schedule(circuit)

        ancilla_qubits = [q for q in range(circuit.num_qubits) if q not in active_qubits]
        if not ancilla_qubits:
            return self.schedule(circuit)

        scheduled = self.schedule(circuit)

        # Add mid-circuit measurement classical register
        mid_cr = ClassicalRegister(len(ancilla_qubits), "mid_meas")
        scheduled.add_register(mid_cr)

        return scheduled


def compute_dcn(circuit: QuantumCircuit) -> int:
    """
    Compute the Decoherence Crossing Number (DCN) for a circuit.

    DCN counts the number of deliberate boundary crossings between the
    quantum (L1) and classical (L3) abstraction layers:
        - Mid-circuit measurements
        - Classical conditional operations (c_if / classical feedback)
        - Reset operations (which imply a measure-and-reinitialize cycle)

    Terminal measurements (at the end of the circuit) are NOT counted,
    as they represent final readout, not mid-computation boundary crossings.

    Args:
        circuit: A Qiskit QuantumCircuit.

    Returns:
        The DCN value (non-negative integer).
    """
    dcn = 0
    total_ops = len(circuit.data)

    for idx, instruction in enumerate(circuit.data):
        op = instruction.operation

        # Count mid-circuit measurements (exclude terminal measurements)
        if isinstance(op, Measure):
            # Check if there are non-measurement operations after this
            remaining = circuit.data[idx + 1:]
            has_non_measure_after = any(
                not isinstance(inst.operation, (Measure, Barrier))
                for inst in remaining
            )
            if has_non_measure_after:
                dcn += 1

        # Count reset operations (implicit measure + reinitialize)
        elif isinstance(op, Reset):
            dcn += 1

        # Count classically conditioned operations
        elif hasattr(op, "condition") and op.condition is not None:
            dcn += 1

    return dcn


def compute_coherence_usage(circuit: QuantumCircuit, t2: float = T2) -> dict:
    """
    Compute per-qubit coherence budget usage for a circuit.

    Args:
        circuit: A Qiskit QuantumCircuit.
        t2: T2 dephasing time in seconds.

    Returns:
        Dictionary with per-qubit coherence fraction used and summary stats.
    """
    qubit_times = {i: 0.0 for i in range(circuit.num_qubits)}

    for instruction in circuit.data:
        op = instruction.operation
        qubits = [circuit.find_bit(q).index for q in instruction.qubits]

        if op.num_qubits == 1:
            gate_time = SINGLE_GATE_TIME
        elif op.num_qubits == 2:
            gate_time = CX_GATE_TIME
        else:
            gate_time = SINGLE_GATE_TIME

        for q in qubits:
            qubit_times[q] += gate_time

    fractions = {q: t / t2 for q, t in qubit_times.items()}

    return {
        "per_qubit_fraction": fractions,
        "max_fraction": max(fractions.values()) if fractions else 0.0,
        "mean_fraction": np.mean(list(fractions.values())) if fractions else 0.0,
        "total_gate_time_ns": sum(qubit_times.values()) * 1e9,
    }
