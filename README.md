# Quantum Decoherence as an OS Abstraction Boundary

**A Simulation-Based Study of Decoherence Scheduling and the Decoherence Crossing Number (DCN)**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Qiskit](https://img.shields.io/badge/Qiskit-1.2+-blueviolet.svg)](https://qiskit.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

This project explores treating **quantum decoherence** as a **schedulable OS context switch** rather than mere noise to suppress. By drawing an analogy between the quantum-to-classical boundary and the kernel/userspace boundary in operating systems, we develop:

1. **Quantum Scheduler** — partitions circuits into coherent epochs separated by deliberate measurements (Decoherence Scheduling)
2. **Decoherence Crossing Number (DCN)** — a new complexity metric that counts mandatory boundary crossings between quantum and classical domains
3. **Controlled experiments** on Grover search and QAOA benchmarks under realistic noise models calibrated to Google Willow 2024 hardware parameters

### Core Hypothesis

Treating decoherence like a schedulable OS context switch improves fidelity on noisy hardware by 15-25% without requiring new physics — only better scheduling of when and where boundary crossings occur.

## Theoretical Foundation: Informational Base Theory (IBT)

This work builds on **Informational Base Theory (IBT)**, which proposes that all experienced reality emerges from a timeless, static, one-dimensional informational substrate — the **Informational Base B**. By mapping IBT onto OS architecture, we obtain the **Quantum Abstraction Hierarchy (QAH)**:

| Layer | OS Analogue | Physical Content | Accessibility |
|-------|-------------|-----------------|---------------|
| L0 | Bare hardware / RAM | Timeless 1D Informational Base B = (V, E, w) | Completely inaccessible |
| L1 | Microcode / kernel | Quantum substrate (superpositions, entanglement) | Via boundary crossing only |
| L2 | Kernel/userspace boundary | Decoherence boundary = rendering surface (proper time τ) | Hard, expensive, one-way |
| L3 | Userspace processes | Classical rendered spacetime (Ryu-Takayanagi, AdS/CFT bulk) | What observers experience |
| L4 | Applications | Conscious self-model: S_O(τ) ⊃ M_O ≅ Π_O | Subjective experience |

### Proper Time as Local Rendering Speed (Refined IBT)

Proper time τ is the **local rendering speed** (refresh rate) of the projection surface. Different observers or regions experience different rates at which the static Base B is sampled and projected into the classical layer:

- **Gravitational time dilation** = slower rendering refresh rate deeper in gravitational potential (fewer rendering cycles per coordinate time): `dτ/dt = √(1 - 2GM/rc²)`
- **Kinematic time dilation** = faster-moving observers have slower surface refresh rates: `dτ/dt = √(1 - v²/c²)`
- **Speed of light c** = universal maximum causal update bandwidth of the rendering process

This preserves B's immutability while making the experienced flow of time a purely local, variable property of the rendering architecture.

### Key Physical Correspondences

- **Wheeler-DeWitt** (`Ĥ|Ψ⟩ = 0`): The universal wavefunction is static — confirms L0 timelessness
- **Page-Wootters mechanism** (2025 experimental confirmation): Time emerges relationally from entanglement in a timeless universe
- **Ryu-Takayanagi formula**: Entanglement in B renders as geometry in spacetime — `S(A) = Area(γ_A) / 4G_N`
- **Randall-Sundrum brane-world**: Rendering surface = brane worldvolume; Base = boundary CFT; spacetime = bulk geometry
- **Decoherence**: Involuntary interrupt (unscheduled context switch) vs. **Measurement**: System call (scheduled boundary crossing)
- **Topological qubits**: Kernel bypass — non-local encoding immune to local interrupts

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/shawtes/quantum-os-abstraction.git
cd quantum-os-abstraction

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### One-Click Run

```bash
# Run Grover benchmark (4-6 qubits, ~2 min)
jupyter notebook benchmarks/grover_4q.ipynb

# Run QAOA MaxCut benchmark (6-8 qubits, ~3 min)
jupyter notebook benchmarks/qaoa_maxcut_6q.ipynb

# Run all experiments via command line
python -m src.run_experiments
```

### Run Tests

```bash
pytest tests/ -v
```

## Project Structure

```
quantum-os-abstraction/
├── src/
│   ├── __init__.py
│   ├── theory.py              # IBT formal definitions, QAH layers, rendering surface model
│   ├── scheduler.py           # QuantumScheduler + DCN counter
│   ├── noise_model.py         # Realistic noise model (Willow 2024 calibration)
│   ├── invariants.py          # Decoherence-free subspace encoding
│   └── run_experiments.py     # CLI entry point for all benchmarks
├── benchmarks/
│   ├── grover_4q.ipynb        # Grover search benchmark
│   └── qaoa_maxcut_6q.ipynb   # QAOA MaxCut benchmark
├── tests/
│   ├── test_scheduler.py
│   ├── test_noise_model.py
│   └── test_dcn.py
├── results/
│   └── figures/
├── report/
│   └── (final_report.pdf)
├── poster/
├── requirements.txt
├── LICENSE
└── README.md
```

## Noise Model

All experiments use a unified noise model calibrated to Google Willow 2024 superconducting qubit parameters:

- **T1** = 68 µs (energy relaxation time)
- **T2** = 89 µs (dephasing time)
- **Single-qubit gate time** = 10 ns
- **CX depolarizing error** = 0.1%
- **Shots per run** = 1,000
- **Monte Carlo repetitions** = 50-100 per configuration

## Metrics

| Metric | Description |
|--------|-------------|
| Success Probability | Fraction of shots yielding correct answer |
| DCN | Count of deliberate mid-circuit measurements + classical feedback loops |
| Coherence Budget | Σ gate times vs. T₂ per epoch |
| Logical Error Rate | For surface-code pilot tests |
| Wall-Clock Time | Simulation runtime for scalability analysis |

## Statistical Rigor

- 100 independent shots per configuration
- 50 Monte-Carlo repetitions per variant
- Mean ± 95% confidence interval reported
- Two-tailed t-test (scheduled vs. naive) — target p < 0.01

## Success Criteria

- Scheduled version shows ≥15% higher fidelity than naive version at same gate count
- Clear negative correlation between DCN and success probability under noise
- End-to-end runtime < 5 minutes per benchmark on standard laptop

## Semester Timeline (15 Weeks)

| Weeks | Phase | Key Tasks |
|-------|-------|-----------|
| 1-2 | Setup & Literature | Install Qiskit, reproduce tutorials, refine DCN definition |
| 3-4 | Core Implementation | QuantumScheduler class, DCN counter, unit tests |
| 5-6 | Grover Benchmark | 4-6 qubit Grover search, 4 variants, fidelity vs. DCN plots |
| 7-8 | QAOA Benchmark | 6-8 qubit QAOA MaxCut, vary DCN 1-8, Willow noise model |
| 9-10 | Invariant Encoding | Decoherence-free subspace pilot (stretch goal) |
| 11-12 | Analysis & Statistics | Monte Carlo runs, t-tests, publication-quality figures |
| 13 | Writing | 12-15 page technical report draft |
| 14 | Polish & Poster | GSURC poster (36×48) + lightning talk slides |
| 15 | Submission & Defense | Final submission + presentation |

## References

- Google Quantum AI, "Quantum error correction below the surface code threshold" (Willow, 2024)
- QNodeOS: Distributed quantum operating systems (2025)
- Nielsen & Chuang, *Quantum Computation and Quantum Information*
- Qiskit Documentation: [qiskit.org](https://qiskit.org/)

## Author

**Sineshaw Mesfin Tesfaye**
Senior CS Major, Georgia State University

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
