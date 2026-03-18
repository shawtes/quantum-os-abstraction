"""
CLI entry point to run all benchmarks and generate results.

Usage:
    python -m src.run_experiments [--grover] [--qaoa] [--dfs] [--all]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from .scheduler import QuantumScheduler, compute_dcn, compute_coherence_usage
from .noise_model import build_willow_noise_model, DEFAULT_SHOTS


RESULTS_DIR = Path(__file__).parent.parent / "results"


def run_grover_benchmark(num_qubits: int = 4, num_trials: int = 50, shots: int = DEFAULT_SHOTS) -> dict:
    """
    Run Grover search benchmark comparing naive vs scheduled circuits.

    Tests 4 variants:
        (a) Naive continuous — no epoch boundaries
        (b) Scheduled epochs — T2-aware boundaries
        (c) High DCN — extra mid-circuit measurements
        (d) Low DCN baseline — minimal measurements

    Args:
        num_qubits: Number of qubits (4-6 recommended).
        num_trials: Monte Carlo repetitions.
        shots: Shots per trial.

    Returns:
        Results dictionary with fidelity data per variant.
    """
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    noise_model = build_willow_noise_model()
    simulator = AerSimulator(noise_model=noise_model)
    scheduler = QuantumScheduler()

    # Build a simple Grover oracle for searching |11...1⟩
    def build_grover_circuit(n: int, add_measurements: bool = False, extra_dcn: int = 0) -> QuantumCircuit:
        qc = QuantumCircuit(n, n)

        # Initialize superposition
        for i in range(n):
            qc.h(i)

        # Grover iterations (optimal = ~π/4 * √(2^n))
        num_iterations = max(1, int(np.pi / 4 * np.sqrt(2**n)))

        for iteration in range(num_iterations):
            # Oracle: flip phase of |11...1⟩
            for i in range(n - 1):
                qc.cx(i, n - 1)
            qc.z(n - 1)
            for i in range(n - 1):
                qc.cx(i, n - 1)

            # Diffusion operator
            for i in range(n):
                qc.h(i)
                qc.x(i)
            qc.h(n - 1)
            for i in range(n - 1):
                qc.cx(i, n - 1)
            qc.h(n - 1)
            for i in range(n):
                qc.x(i)
                qc.h(i)

            # Extra measurements to increase DCN (for high-DCN variant)
            if add_measurements and iteration < num_iterations - 1:
                for _ in range(extra_dcn):
                    qc.barrier()

        qc.measure(range(n), range(n))
        return qc

    target_state = "1" * num_qubits
    results = {}

    variants = {
        "naive": {"add_measurements": False, "extra_dcn": 0, "use_scheduler": False},
        "scheduled": {"add_measurements": False, "extra_dcn": 0, "use_scheduler": True},
        "high_dcn": {"add_measurements": True, "extra_dcn": 3, "use_scheduler": False},
        "low_dcn": {"add_measurements": False, "extra_dcn": 0, "use_scheduler": False},
    }

    for variant_name, config in variants.items():
        fidelities = []

        for trial in range(num_trials):
            circuit = build_grover_circuit(
                num_qubits,
                add_measurements=config["add_measurements"],
                extra_dcn=config["extra_dcn"],
            )

            if config["use_scheduler"]:
                circuit = scheduler.schedule(circuit)

            result = simulator.run(circuit, shots=shots).result()
            counts = result.get_counts()
            fidelity = counts.get(target_state, 0) / shots
            fidelities.append(fidelity)

        fidelities = np.array(fidelities)
        dcn = compute_dcn(circuit)
        coherence = compute_coherence_usage(circuit)

        results[variant_name] = {
            "mean_fidelity": float(np.mean(fidelities)),
            "std_fidelity": float(np.std(fidelities)),
            "ci_95": float(1.96 * np.std(fidelities) / np.sqrt(num_trials)),
            "dcn": dcn,
            "coherence_max_fraction": coherence["max_fraction"],
            "num_trials": num_trials,
        }

    # Statistical test: scheduled vs naive
    if "scheduled" in results and "naive" in results:
        # Re-run to get paired samples for t-test
        naive_samples = []
        scheduled_samples = []
        for _ in range(num_trials):
            naive_circ = build_grover_circuit(num_qubits)
            sched_circ = scheduler.schedule(build_grover_circuit(num_qubits))

            naive_res = simulator.run(naive_circ, shots=shots).result()
            sched_res = simulator.run(sched_circ, shots=shots).result()

            naive_samples.append(naive_res.get_counts().get(target_state, 0) / shots)
            scheduled_samples.append(sched_res.get_counts().get(target_state, 0) / shots)

        t_stat, p_value = stats.ttest_ind(scheduled_samples, naive_samples)
        results["statistical_test"] = {
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "significant_at_001": p_value < 0.01,
        }

    return results


def run_qaoa_benchmark(num_qubits: int = 6, num_trials: int = 50, shots: int = DEFAULT_SHOTS) -> dict:
    """
    Run QAOA MaxCut benchmark varying DCN from 1 to 8.

    Args:
        num_qubits: Number of qubits (6-8 recommended).
        num_trials: Monte Carlo repetitions.
        shots: Shots per trial.

    Returns:
        Results dictionary with approximation ratios per DCN level.
    """
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    import networkx as nx

    noise_model = build_willow_noise_model()
    simulator = AerSimulator(noise_model=noise_model)

    # Generate random 3-regular graph for MaxCut
    np.random.seed(42)
    graph = nx.random_regular_graph(3, num_qubits, seed=42)
    edges = list(graph.edges())

    def build_qaoa_circuit(n: int, edges: list, gamma: float, beta: float, p: int = 1) -> QuantumCircuit:
        """Build a p-layer QAOA circuit for MaxCut."""
        qc = QuantumCircuit(n, n)

        # Initial superposition
        for i in range(n):
            qc.h(i)

        for layer in range(p):
            # Problem unitary
            for i, j in edges:
                qc.cx(i, j)
                qc.rz(2 * gamma, j)
                qc.cx(i, j)

            # Mixer unitary
            for i in range(n):
                qc.rx(2 * beta, i)

        qc.measure(range(n), range(n))
        return qc

    def maxcut_value(bitstring: str, edges: list) -> int:
        """Compute MaxCut value for a bitstring."""
        cut = 0
        for i, j in edges:
            if bitstring[i] != bitstring[j]:
                cut += 1
        return cut

    # Optimal MaxCut value (brute force for small graphs)
    max_cut = 0
    for x in range(2**num_qubits):
        bs = format(x, f"0{num_qubits}b")
        max_cut = max(max_cut, maxcut_value(bs, edges))

    results = {}

    # Vary number of QAOA layers (proxy for DCN levels)
    for p in range(1, 9):
        approx_ratios = []

        for trial in range(num_trials):
            gamma = np.random.uniform(0, np.pi)
            beta = np.random.uniform(0, np.pi)

            circuit = build_qaoa_circuit(num_qubits, edges, gamma, beta, p=p)
            result = simulator.run(circuit, shots=shots).result()
            counts = result.get_counts()

            # Compute expected cut value
            total_cut = 0
            for bitstring, count in counts.items():
                total_cut += maxcut_value(bitstring, edges) * count
            expected_cut = total_cut / shots
            approx_ratios.append(expected_cut / max_cut)

        approx_ratios = np.array(approx_ratios)
        dcn = compute_dcn(circuit)

        results[f"p={p}"] = {
            "mean_approx_ratio": float(np.mean(approx_ratios)),
            "std_approx_ratio": float(np.std(approx_ratios)),
            "ci_95": float(1.96 * np.std(approx_ratios) / np.sqrt(num_trials)),
            "dcn": dcn,
            "qaoa_layers": p,
            "num_trials": num_trials,
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Run quantum OS abstraction benchmarks")
    parser.add_argument("--grover", action="store_true", help="Run Grover benchmark")
    parser.add_argument("--qaoa", action="store_true", help="Run QAOA benchmark")
    parser.add_argument("--dfs", action="store_true", help="Run DFS comparison")
    parser.add_argument("--all", action="store_true", help="Run all benchmarks")
    parser.add_argument("--trials", type=int, default=50, help="Monte Carlo repetitions")
    parser.add_argument("--shots", type=int, default=DEFAULT_SHOTS, help="Shots per trial")
    args = parser.parse_args()

    if not any([args.grover, args.qaoa, args.dfs, args.all]):
        args.all = True

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.grover or args.all:
        print("Running Grover benchmark...")
        start = time.time()
        grover_results = run_grover_benchmark(num_trials=args.trials, shots=args.shots)
        elapsed = time.time() - start
        print(f"  Completed in {elapsed:.1f}s")

        with open(RESULTS_DIR / "grover_results.json", "w") as f:
            json.dump(grover_results, f, indent=2)
        print(f"  Results saved to {RESULTS_DIR / 'grover_results.json'}")

    if args.qaoa or args.all:
        print("Running QAOA MaxCut benchmark...")
        start = time.time()
        qaoa_results = run_qaoa_benchmark(num_trials=args.trials, shots=args.shots)
        elapsed = time.time() - start
        print(f"  Completed in {elapsed:.1f}s")

        with open(RESULTS_DIR / "qaoa_results.json", "w") as f:
            json.dump(qaoa_results, f, indent=2)
        print(f"  Results saved to {RESULTS_DIR / 'qaoa_results.json'}")

    if args.dfs or args.all:
        from .invariants import run_dfs_comparison
        print("Running DFS comparison...")
        start = time.time()

        dfs_results = {}
        for state in ["zero", "one", "superposition"]:
            for cycles in [10, 50, 100, 500]:
                key = f"{state}_idle{cycles}"
                result = run_dfs_comparison(state, cycles, shots=args.shots)
                dfs_results[key] = {
                    "dfs_success": result["dfs_success_probability"],
                    "raw_success": result["raw_success_probability"],
                    "improvement": result["improvement"],
                }

        elapsed = time.time() - start
        print(f"  Completed in {elapsed:.1f}s")

        with open(RESULTS_DIR / "dfs_results.json", "w") as f:
            json.dump(dfs_results, f, indent=2)
        print(f"  Results saved to {RESULTS_DIR / 'dfs_results.json'}")

    print("\nAll benchmarks complete!")


if __name__ == "__main__":
    main()
