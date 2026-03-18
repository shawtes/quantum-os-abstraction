"""
Realistic noise model calibrated to Google Willow 2024 superconducting qubit parameters.

Hardware reference values:
    T1 = 68 µs (energy relaxation)
    T2 = 89 µs (dephasing)
    Single-qubit gate time = 10 ns
    CX gate time = 50 ns
    CX depolarizing error rate = 0.001
"""

from qiskit_aer.noise import NoiseModel, thermal_relaxation_error, depolarizing_error


# Google Willow 2024 calibration parameters
T1 = 68e-6          # 68 µs energy relaxation time
T2 = 89e-6          # 89 µs dephasing time
SINGLE_GATE_TIME = 10e-9   # 10 ns single-qubit gate time
CX_GATE_TIME = 50e-9       # 50 ns two-qubit gate time
CX_DEPOL_RATE = 0.001      # CX depolarizing error rate
DEFAULT_SHOTS = 1000


def build_willow_noise_model(
    t1: float = T1,
    t2: float = T2,
    single_gate_time: float = SINGLE_GATE_TIME,
    cx_gate_time: float = CX_GATE_TIME,
    cx_depol_rate: float = CX_DEPOL_RATE,
) -> NoiseModel:
    """
    Build a noise model calibrated to Google Willow 2024 parameters.

    Args:
        t1: T1 relaxation time in seconds.
        t2: T2 dephasing time in seconds.
        single_gate_time: Duration of single-qubit gates in seconds.
        cx_gate_time: Duration of CX gates in seconds.
        cx_depol_rate: Depolarizing error rate for CX gates.

    Returns:
        A Qiskit NoiseModel instance.
    """
    noise_model = NoiseModel()

    # Thermal relaxation for single-qubit gates
    single_thermal = thermal_relaxation_error(t1, t2, single_gate_time)
    noise_model.add_all_qubit_quantum_error(single_thermal, ["u1", "u2", "u3", "x", "h", "s", "t", "rz", "sx"])

    # Thermal relaxation + depolarizing for CX gates
    cx_thermal = thermal_relaxation_error(t1, t2, cx_gate_time)
    cx_depol = depolarizing_error(cx_depol_rate, 1)
    cx_combined = cx_thermal.compose(cx_depol)
    noise_model.add_all_qubit_quantum_error(cx_combined, ["cx"])

    return noise_model


def get_coherence_budget(t2: float = T2) -> float:
    """Return the T2 coherence budget in seconds."""
    return t2


def gate_time_fraction(num_single: int, num_cx: int, t2: float = T2) -> float:
    """
    Compute the fraction of T2 coherence budget consumed by a set of gates.

    Args:
        num_single: Number of single-qubit gates.
        num_cx: Number of CX gates.
        t2: T2 dephasing time.

    Returns:
        Fraction of coherence budget used (0.0 to 1.0+).
    """
    total_time = num_single * SINGLE_GATE_TIME + num_cx * CX_GATE_TIME
    return total_time / t2
