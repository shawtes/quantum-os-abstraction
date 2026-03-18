"""
Decoherence-Free Subspace (DFS) encoding for the invariant encoding pilot.

Implements a simple 2-qubit DFS that encodes one logical qubit into the
{|01⟩, |10⟩} subspace, which is immune to collective dephasing noise.

This demonstrates the "kernel-bypass" concept from the OS analogy:
by encoding information in a decoherence-free subspace, we avoid
boundary crossings entirely for certain noise channels.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from .noise_model import build_willow_noise_model, DEFAULT_SHOTS


def encode_dfs_logical_zero(circuit: QuantumCircuit, q0: int, q1: int) -> None:
    """
    Encode logical |0_L⟩ = |01⟩ in the DFS {|01⟩, |10⟩}.

    Args:
        circuit: Target circuit.
        q0: First physical qubit.
        q1: Second physical qubit.
    """
    # |00⟩ → |01⟩
    circuit.x(q1)


def encode_dfs_logical_one(circuit: QuantumCircuit, q0: int, q1: int) -> None:
    """
    Encode logical |1_L⟩ = |10⟩ in the DFS {|01⟩, |10⟩}.

    Args:
        circuit: Target circuit.
        q0: First physical qubit.
        q1: Second physical qubit.
    """
    # |00⟩ → |10⟩
    circuit.x(q0)


def encode_dfs_superposition(circuit: QuantumCircuit, q0: int, q1: int) -> None:
    """
    Encode logical |+_L⟩ = (|01⟩ + |10⟩)/√2 in the DFS.

    Args:
        circuit: Target circuit.
        q0: First physical qubit.
        q1: Second physical qubit.
    """
    # Create (|01⟩ + |10⟩)/√2
    circuit.x(q1)           # |00⟩ → |01⟩
    circuit.h(q0)           # |01⟩ → (|0⟩+|1⟩)|1⟩/√2
    circuit.cx(q0, q1)      # → (|01⟩ + |10⟩)/√2


def build_dfs_vs_raw_experiment(
    logical_state: str = "zero",
    idle_cycles: int = 100,
) -> tuple[QuantumCircuit, QuantumCircuit]:
    """
    Build paired circuits comparing DFS encoding vs raw encoding under noise.

    Both circuits prepare the same logical state, apply idle (identity) gates
    to simulate decoherence, then measure.

    Args:
        logical_state: "zero", "one", or "superposition".
        idle_cycles: Number of identity gate cycles to simulate idle time.

    Returns:
        Tuple of (dfs_circuit, raw_circuit).
    """
    # DFS-encoded circuit (2 physical qubits for 1 logical qubit)
    dfs_qr = QuantumRegister(2, "dfs")
    dfs_cr = ClassicalRegister(2, "c")
    dfs_circuit = QuantumCircuit(dfs_qr, dfs_cr)

    if logical_state == "zero":
        encode_dfs_logical_zero(dfs_circuit, 0, 1)
    elif logical_state == "one":
        encode_dfs_logical_one(dfs_circuit, 0, 1)
    else:
        encode_dfs_superposition(dfs_circuit, 0, 1)

    # Idle period (identity gates to accumulate noise)
    for _ in range(idle_cycles):
        dfs_circuit.id(0)
        dfs_circuit.id(1)

    dfs_circuit.measure([0, 1], [0, 1])

    # Raw (unencoded) circuit (1 qubit)
    raw_qr = QuantumRegister(1, "raw")
    raw_cr = ClassicalRegister(1, "c")
    raw_circuit = QuantumCircuit(raw_qr, raw_cr)

    if logical_state == "zero":
        pass  # |0⟩ is default
    elif logical_state == "one":
        raw_circuit.x(0)
    else:
        raw_circuit.h(0)

    for _ in range(idle_cycles):
        raw_circuit.id(0)

    raw_circuit.measure(0, 0)

    return dfs_circuit, raw_circuit


def run_dfs_comparison(
    logical_state: str = "zero",
    idle_cycles: int = 100,
    shots: int = DEFAULT_SHOTS,
    noise_model: NoiseModel | None = None,
) -> dict:
    """
    Run DFS vs raw encoding comparison under noise.

    Args:
        logical_state: "zero", "one", or "superposition".
        idle_cycles: Number of identity gate idle cycles.
        shots: Number of measurement shots.
        noise_model: Noise model to use. Defaults to Willow model.

    Returns:
        Dictionary with success probabilities for both encodings.
    """
    if noise_model is None:
        noise_model = build_willow_noise_model()

    dfs_circuit, raw_circuit = build_dfs_vs_raw_experiment(logical_state, idle_cycles)

    simulator = AerSimulator(noise_model=noise_model)

    # Run DFS circuit
    dfs_result = simulator.run(dfs_circuit, shots=shots).result()
    dfs_counts = dfs_result.get_counts()

    # Run raw circuit
    raw_result = simulator.run(raw_circuit, shots=shots).result()
    raw_counts = raw_result.get_counts()

    # Compute success probabilities
    if logical_state == "zero":
        dfs_success = dfs_counts.get("01", 0) / shots  # |01⟩ = logical |0⟩
        raw_success = raw_counts.get("0", 0) / shots
    elif logical_state == "one":
        dfs_success = dfs_counts.get("10", 0) / shots  # |10⟩ = logical |1⟩
        raw_success = raw_counts.get("1", 0) / shots
    else:
        # For superposition, success = being in the DFS subspace {01, 10}
        dfs_success = (dfs_counts.get("01", 0) + dfs_counts.get("10", 0)) / shots
        raw_success = 1.0  # Any outcome is valid for |+⟩

    return {
        "logical_state": logical_state,
        "idle_cycles": idle_cycles,
        "dfs_success_probability": dfs_success,
        "raw_success_probability": raw_success,
        "dfs_counts": dfs_counts,
        "raw_counts": raw_counts,
        "improvement": dfs_success - raw_success,
    }
