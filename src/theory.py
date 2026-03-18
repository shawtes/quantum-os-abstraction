"""
Informational Base Theory (IBT) — Formal Definitions and Constants

Implements the Quantum Abstraction Hierarchy (QAH) layer model and the
refined proper-time-as-rendering-speed interpretation.

Key Insight (Refined IBT):
    Proper time τ is the LOCAL RENDERING SPEED (refresh rate) of the
    projection surface. Different observers/regions experience different
    rates at which the static Base B is sampled and projected into L3.

    Gravitational time dilation → slower rendering refresh rate deeper
    in gravitational potential (fewer rendering cycles per coordinate time).

    Kinematic time dilation → faster-moving observers have slower surface
    refresh rates (fewer rendering cycles along their worldline).

    Speed of light c → universal maximum causal update bandwidth of the
    rendering process (fastest the surface can propagate information
    consistently across the projection).

This preserves B's immutability while making the experienced flow of
time a purely local, variable property of the rendering architecture.

References:
    - Wheeler-DeWitt equation: Ĥ|Ψ⟩ = 0 (L0 timelessness)
    - Page-Wootters mechanism: |Ψ⟩ = Σ_t |t⟩_C ⊗ |ψ(t)⟩_R
    - Ryu-Takayanagi: S(A) = Area(γ_A) / 4G_N
    - Randall-Sundrum brane-world: rendering surface = brane worldvolume
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np


class QAHLayer(IntEnum):
    """Quantum Abstraction Hierarchy layers (OS analogue)."""
    L0_HARDWARE = 0       # Timeless 1D Informational Base B (bare hardware / immutable RAM)
    L1_KERNEL = 1         # Quantum substrate: superpositions, entanglement (microcode/firmware)
    L2_BOUNDARY = 2       # Decoherence/measurement boundary (kernel/userspace interface)
    L3_USERSPACE = 3      # Classical rendered reality: spacetime (userspace processes)
    L4_APPLICATION = 4    # Conscious self-model: self-referential rendering (applications)


@dataclass(frozen=True)
class RenderingSurface:
    """
    Models the local rendering surface properties for an observer.

    Proper time τ is the local rendering speed — the rate at which
    the static Base B is sampled and projected into classical reality.

    Attributes:
        proper_time_rate: dτ/dt — local rendering refresh rate relative
                         to coordinate time. Values < 1 indicate time
                         dilation (slower rendering).
        causal_bandwidth: c — maximum information propagation speed
                         across the rendering surface (m/s).
        coherence_window: T₂ — maximum duration a quantum state can
                         persist before involuntary boundary crossing.
    """
    proper_time_rate: float = 1.0        # dτ/dt (1.0 = no dilation)
    causal_bandwidth: float = 299792458  # c in m/s
    coherence_window: float = 89e-6      # T₂ in seconds (Willow 2024)

    def effective_coherence(self) -> float:
        """
        Compute effective coherence time accounting for time dilation.

        Slower rendering rate → fewer rendering cycles → effectively
        shorter coherence window in coordinate time.
        """
        return self.coherence_window * self.proper_time_rate

    def rendering_cycles(self, coordinate_time: float, gate_time: float) -> int:
        """
        Number of rendering cycles (gate operations) possible in given
        coordinate time, accounting for local rendering speed.
        """
        local_time = coordinate_time * self.proper_time_rate
        return int(local_time / gate_time)


@dataclass(frozen=True)
class GravitationalDilation:
    """
    Models gravitational time dilation as variation in rendering speed.

    Near a mass M at radius r, the rendering surface refresh rate is:
        dτ/dt = √(1 - 2GM/rc²)

    This means deeper-in-potential observers have SLOWER rendering:
    fewer projection cycles per unit coordinate time.
    """
    G: float = 6.674e-11       # gravitational constant
    c: float = 299792458       # speed of light
    M: float = 5.972e24        # mass (default: Earth)

    def rendering_rate(self, r: float) -> float:
        """
        Local rendering speed at radial distance r from mass M.

        Returns dτ/dt = √(1 - r_s/r) where r_s = 2GM/c².
        """
        r_s = 2 * self.G * self.M / (self.c ** 2)
        if r <= r_s:
            return 0.0  # At or below event horizon: rendering halts
        return np.sqrt(1 - r_s / r)

    def rendering_surface(self, r: float, t2: float = 89e-6) -> RenderingSurface:
        """Create a RenderingSurface at radial distance r."""
        return RenderingSurface(
            proper_time_rate=self.rendering_rate(r),
            causal_bandwidth=self.c,
            coherence_window=t2,
        )


@dataclass(frozen=True)
class KinematicDilation:
    """
    Models kinematic (special relativistic) time dilation as
    variation in rendering speed for moving observers.

    An observer moving at velocity v has rendering rate:
        dτ/dt = √(1 - v²/c²) = 1/γ

    Faster motion → slower rendering → fewer projection cycles.
    """
    c: float = 299792458

    def rendering_rate(self, v: float) -> float:
        """
        Local rendering speed for observer moving at velocity v.

        Returns dτ/dt = 1/γ = √(1 - v²/c²).
        """
        beta = v / self.c
        if beta >= 1.0:
            return 0.0  # At light speed: rendering halts for massive observer
        return np.sqrt(1 - beta ** 2)


@dataclass
class InformationalBase:
    """
    Represents the Informational Base B = (V, E, w).

    B is a complete, timeless, directed weighted graph where:
        V = set of all events (past, present, future)
        E = causal relations between events
        w = relational weights encoding physical information

    Four defining properties:
        1. Completeness: every physical event is in V
        2. Timelessness: no privileged ordering beyond causal partial order
        3. Immutability: read-only from userspace (L3/L4)
        4. One-dimensionality: scalar Shannon information, no spatial embedding

    Connection to Causal Set Theory:
        C ↔ B,  ≺ ↔ E,  cardinality of intervals ↔ spacetime volume
    """
    num_events: int
    causal_edges: list[tuple[int, int]]
    weights: dict[tuple[int, int], float]

    @property
    def shannon_entropy(self) -> float:
        """Scalar information content of the Base configuration."""
        if not self.weights:
            return 0.0
        w_vals = np.array(list(self.weights.values()))
        w_vals = np.abs(w_vals) / np.sum(np.abs(w_vals))  # normalize
        w_vals = w_vals[w_vals > 0]
        return -np.sum(w_vals * np.log2(w_vals))

    def project(self, tau: float, past_light_cone: set[int]) -> dict[str, Any]:
        """
        Projection map Π(B, R(τ)):
            S(τ) = {v ∈ V : v ∈ J⁻(γ(τ))} projected via weights w

        Args:
            tau: Current proper time of the rendering surface.
            past_light_cone: Set of event indices within observer's past light cone.

        Returns:
            Rendered slice S(τ) — the classical projection.
        """
        projected_events = [v for v in range(self.num_events) if v in past_light_cone]
        projected_edges = [
            (u, v) for u, v in self.causal_edges
            if u in past_light_cone and v in past_light_cone
        ]
        projected_weights = {
            (u, v): w for (u, v), w in self.weights.items()
            if u in past_light_cone and v in past_light_cone
        }

        return {
            "tau": tau,
            "events": projected_events,
            "causal_structure": projected_edges,
            "weights": projected_weights,
            "information_content": len(projected_events),
        }


# Boundary crossing types (L1 → L3 transitions)
BOUNDARY_CROSSINGS = {
    "decoherence": {
        "type": "involuntary_interrupt",
        "description": "Environmentally triggered boundary crossing",
        "os_analogue": "Hardware interrupt / unscheduled context switch",
        "reversible": False,
    },
    "measurement": {
        "type": "system_call",
        "description": "Deliberate coupling to classical apparatus",
        "os_analogue": "Scheduled system call at architecturally defined point",
        "reversible": False,
    },
    "topological_bypass": {
        "type": "kernel_bypass",
        "description": "Non-local encoding immune to local interrupts",
        "os_analogue": "DMA / kernel bypass via hardware protection",
        "reversible": True,  # Information stays in L1
    },
}

# QAH Layer descriptions from the full IBT framework
QAH_DESCRIPTIONS = {
    QAHLayer.L0_HARDWARE: {
        "name": "Informational Base B",
        "os_analogue": "Bare hardware / physical RAM",
        "content": "Timeless 1D causal graph B = (V, E, w)",
        "accessibility": "Completely inaccessible to observers",
        "physics": "Causal Set Theory, block universe",
    },
    QAHLayer.L1_KERNEL: {
        "name": "Quantum Substrate",
        "os_analogue": "Microcode / firmware / kernel",
        "content": "Superpositions, entanglement in B",
        "accessibility": "Accessible only via boundary crossing",
        "physics": "Quantum mechanics, Wheeler-DeWitt Ĥ|Ψ⟩=0",
    },
    QAHLayer.L2_BOUNDARY: {
        "name": "Decoherence Boundary",
        "os_analogue": "Kernel/userspace interface",
        "content": "Rendering surface = proper time τ",
        "accessibility": "Hard, expensive, mostly one-way",
        "physics": "Decoherence, measurement, Page-Wootters clock",
    },
    QAHLayer.L3_USERSPACE: {
        "name": "Classical Spacetime",
        "os_analogue": "Userspace processes",
        "content": "Definite states, emergent spacetime geometry",
        "accessibility": "What observers directly experience",
        "physics": "GR, Ryu-Takayanagi, AdS/CFT bulk",
    },
    QAHLayer.L4_APPLICATION: {
        "name": "Conscious Self-Model",
        "os_analogue": "Applications",
        "content": "Self-referential rendering: S_O(τ) ⊃ M_O ≅ Π_O",
        "accessibility": "Subjective experience",
        "physics": "Strange loop, Gödel incompleteness bound",
    },
}
