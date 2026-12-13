"""Typed contracts for FROST-ASR (blueprint section 4.3 concepts).

These are data contracts only; no execution engine lives here yet.
Encoding an operator as ``exact_incremental`` requires passing the
numerical-equivalence tests defined in the falsification protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TemporalOpContract:
    """Temporal dependency contract for one graph operator."""

    node_id: str
    op_type: str
    temporal_axis: int | None = None
    left_context: int | None = None
    right_context: int | None = None  # None = unbounded (global)
    requires_future: bool = False
    state_type: str | None = None
    normalization_scope: str = "unknown"
    exact_incremental: bool = False
    approximation_policy: str | None = None
    plugin_required: bool = False

    def __post_init__(self) -> None:
        if self.right_context is not None and self.right_context < 0:
            raise ValueError("right_context must be >= 0 or None (unbounded)")
        if self.exact_incremental and self.plugin_required:
            raise ValueError("unknown/custom ops cannot be marked exact_incremental")


@dataclass
class StreamabilityReport:
    """Per-model capability certificate (machine-readable)."""

    model_id: str
    model_hash: str
    graph_hash: str
    architecture_family: str
    encoder_type: str
    decoder_type: str
    frontend_type: str
    exact_supported: bool = False
    approximate_supported: bool = False
    black_box_supported: bool = False
    unsupported_nodes: list[str] = field(default_factory=list)
    contracts: list[TemporalOpContract] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_hash": self.model_hash,
            "graph_hash": self.graph_hash,
            "architecture_family": self.architecture_family,
            "encoder_type": self.encoder_type,
            "decoder_type": self.decoder_type,
            "frontend_type": self.frontend_type,
            "exact_supported": self.exact_supported,
            "approximate_supported": self.approximate_supported,
            "black_box_supported": self.black_box_supported,
            "unsupported_nodes": list(self.unsupported_nodes),
            "contracts": [vars(c) for c in self.contracts],
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class TokenEvent:
    """One emission from a streaming session. Committed prefix never changes."""

    token_id: int | str
    text: str
    emit_time_s: float
    start_time_s: float | None = None
    end_time_s: float | None = None
    stability: str = "provisional"  # provisional | stable | committed
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.stability not in ("provisional", "stable", "committed"):
            raise ValueError(f"invalid stability: {self.stability!r}")


@dataclass
class StreamMetrics:
    """Per-session runtime accounting (blueprint 14.2 event log fields)."""

    audio_duration_s: float = 0.0
    compute_time_s: float = 0.0
    first_token_latency_ms: float | None = None
    p50_emission_delay_ms: float | None = None
    p95_emission_delay_ms: float | None = None
    cache_bytes: int = 0
    rss_bytes: int = 0
    new_frames: int = 0
    reused_frames: int = 0
    repaired_states: int = 0
    eligible_states: int = 0
    queue_delay_ms: float = 0.0

    @property
    def rtf(self) -> float | None:
        if self.audio_duration_s <= 0:
            return None
        return self.compute_time_s / self.audio_duration_s
