"""Tests for the IBT theoretical framework module."""

import pytest
import numpy as np

from src.theory import (
    QAHLayer,
    RenderingSurface,
    GravitationalDilation,
    KinematicDilation,
    InformationalBase,
    QAH_DESCRIPTIONS,
    BOUNDARY_CROSSINGS,
)


class TestQAHLayers:
    def test_layer_ordering(self):
        """QAH layers should be ordered L0 < L1 < L2 < L3 < L4."""
        assert QAHLayer.L0_HARDWARE < QAHLayer.L1_KERNEL
        assert QAHLayer.L1_KERNEL < QAHLayer.L2_BOUNDARY
        assert QAHLayer.L2_BOUNDARY < QAHLayer.L3_USERSPACE
        assert QAHLayer.L3_USERSPACE < QAHLayer.L4_APPLICATION

    def test_all_layers_described(self):
        """Every QAH layer should have a description entry."""
        for layer in QAHLayer:
            assert layer in QAH_DESCRIPTIONS
            assert "name" in QAH_DESCRIPTIONS[layer]
            assert "os_analogue" in QAH_DESCRIPTIONS[layer]


class TestRenderingSurface:
    def test_default_rendering_rate(self):
        """Default rendering rate should be 1.0 (no dilation)."""
        surface = RenderingSurface()
        assert surface.proper_time_rate == 1.0

    def test_effective_coherence_no_dilation(self):
        """With no dilation, effective coherence equals T₂."""
        surface = RenderingSurface(proper_time_rate=1.0, coherence_window=89e-6)
        assert surface.effective_coherence() == pytest.approx(89e-6)

    def test_effective_coherence_with_dilation(self):
        """Time dilation should reduce effective coherence window."""
        surface = RenderingSurface(proper_time_rate=0.5, coherence_window=89e-6)
        assert surface.effective_coherence() == pytest.approx(89e-6 * 0.5)

    def test_rendering_cycles(self):
        """Should compute correct number of gate operations possible."""
        surface = RenderingSurface(proper_time_rate=1.0)
        cycles = surface.rendering_cycles(1e-6, 10e-9)  # 1µs, 10ns gates
        assert cycles == 100


class TestGravitationalDilation:
    def test_far_from_mass(self):
        """Far from mass, rendering rate approaches 1.0."""
        gd = GravitationalDilation(M=5.972e24)  # Earth
        rate = gd.rendering_rate(1e20)  # Very far away
        assert rate == pytest.approx(1.0, abs=1e-10)

    def test_earth_surface(self):
        """At Earth's surface, rendering rate is slightly less than 1."""
        gd = GravitationalDilation(M=5.972e24)
        rate = gd.rendering_rate(6.371e6)  # Earth radius
        assert 0.99 < rate < 1.0  # Very slight dilation

    def test_event_horizon(self):
        """At event horizon, rendering halts (rate = 0)."""
        gd = GravitationalDilation()
        r_s = 2 * gd.G * gd.M / (gd.c ** 2)
        assert gd.rendering_rate(r_s) == 0.0

    def test_deeper_potential_slower_rendering(self):
        """Closer to mass = slower rendering (time dilation)."""
        gd = GravitationalDilation(M=5.972e24)
        rate_close = gd.rendering_rate(6.371e6)     # Earth surface
        rate_far = gd.rendering_rate(6.371e6 * 10)  # 10x Earth radius
        assert rate_close < rate_far


class TestKinematicDilation:
    def test_stationary(self):
        """Stationary observer has rendering rate 1.0."""
        kd = KinematicDilation()
        assert kd.rendering_rate(0.0) == 1.0

    def test_light_speed(self):
        """At light speed, rendering halts for massive observer."""
        kd = KinematicDilation()
        assert kd.rendering_rate(kd.c) == 0.0

    def test_faster_slower_rendering(self):
        """Faster motion = slower rendering rate."""
        kd = KinematicDilation()
        rate_slow = kd.rendering_rate(0.1 * kd.c)
        rate_fast = kd.rendering_rate(0.9 * kd.c)
        assert rate_fast < rate_slow

    def test_half_light_speed(self):
        """At 0.5c, rendering rate = √(1 - 0.25) = √0.75."""
        kd = KinematicDilation()
        expected = np.sqrt(0.75)
        assert kd.rendering_rate(0.5 * kd.c) == pytest.approx(expected)


class TestInformationalBase:
    def test_empty_base(self):
        """Empty base should have zero entropy."""
        base = InformationalBase(num_events=0, causal_edges=[], weights={})
        assert base.shannon_entropy == 0.0

    def test_projection(self):
        """Projection should return only events in past light cone."""
        base = InformationalBase(
            num_events=5,
            causal_edges=[(0, 1), (1, 2), (2, 3), (3, 4)],
            weights={(0, 1): 1.0, (1, 2): 0.5, (2, 3): 0.8, (3, 4): 0.3},
        )
        # Observer at event 2 sees only {0, 1, 2}
        result = base.project(tau=1.0, past_light_cone={0, 1, 2})
        assert len(result["events"]) == 3
        assert 3 not in result["events"]
        assert 4 not in result["events"]

    def test_projection_preserves_causal_structure(self):
        """Projected edges should only include events in light cone."""
        base = InformationalBase(
            num_events=4,
            causal_edges=[(0, 1), (1, 2), (2, 3)],
            weights={(0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0},
        )
        result = base.project(tau=0.5, past_light_cone={0, 1})
        assert (0, 1) in result["causal_structure"]
        assert (2, 3) not in result["causal_structure"]


class TestBoundaryCrossings:
    def test_decoherence_is_irreversible(self):
        assert BOUNDARY_CROSSINGS["decoherence"]["reversible"] is False

    def test_measurement_is_irreversible(self):
        assert BOUNDARY_CROSSINGS["measurement"]["reversible"] is False

    def test_topological_bypass_is_reversible(self):
        """Topological encoding stays in L1 — no actual crossing."""
        assert BOUNDARY_CROSSINGS["topological_bypass"]["reversible"] is True
