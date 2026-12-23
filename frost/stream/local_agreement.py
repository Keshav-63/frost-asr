"""Exp 1C progressive commit, micro-LocalAgreement, and anti-flicker policy.

This module is deliberately independent of numpy, ONNX Runtime, and the ASR decoder.  It
consumes the token records emitted by Exp 1A/1B (``token``, ``piece``, ``frame``,
``local_j``, and ``horizon``) and maintains one mutable display per utterance.

Input contract
--------------
``observe_provisional`` receives the *whole speculative tail decoded from the current
spine*, not a delta.  LA-k is the longest common prefix (LCP) of the last k consecutive
provisional tails, with the configured trailing holdback removed.  ``commit_spine``
receives the newly settled spine *delta* from an Exp 1B commit/eos-tail chunk.  A spine
chunk with no tokens still breaks tick adjacency because the next probe has a new basis.

Agreement-committed text is append-only, just like spine-committed text.  Consequently a
provisional tail that conflicts with it is rejected, and a contradictory spine delta raises
``SpineConflictError`` without changing policy state.  Applications that want spine rescue
to override LA locks should present LA locks as a visual style rather than final user text;
this strict policy never silently un-commits them.

Anti-flicker debounce/rewrite budgets apply to replacements and deletions in the mutable
preview.  Appends are not rewrites.  An authoritative spine/agreement commit is never
blocked by a preview budget; such a correction is still included in the ``rewrites``
counter.  ``preview_chars`` and ``committed_chars`` are current rendered lengths; all other
counters are cumulative since ``reset``.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar


SPINE_KINDS = frozenset({"commit", "eos_tail", "spine", "committed"})
PROVISIONAL_KINDS = frozenset({"probe", "provisional", "warmup_probe", "steady_probe"})


class SpineConflictError(ValueError):
    """A spine delta would retract text already committed by micro-LocalAgreement."""


@dataclass(frozen=True)
class SpeculativeToken:
    """Dependency-light normalized form of an Exp 1A/1B token record.

    ``frame`` is the global encoder frame when supplied by the producer.  ``local_j`` and
    ``horizon`` are retained for diagnostics but do not affect prefix identity: agreement
    requires both vocabulary id and SentencePiece text to match.
    """

    token: int
    piece: str
    frame: int = -1
    local_j: int = -1
    horizon: int = -1
    tick: int = -1


TokenRecord = SpeculativeToken | Mapping[str, Any]
T = TypeVar("T")


def pieces_to_text(pieces: Iterable[str]) -> str:
    """Join raw SentencePiece pieces exactly as Frost's ``TDTDecoder`` does."""

    return "".join(str(piece) for piece in pieces).replace("▁", " ").strip()


def tokens_to_text(tokens: Iterable[TokenRecord]) -> str:
    """Normalize token records and render their pieces (a pure convenience function)."""

    return pieces_to_text(token.piece for token in _normalize_tokens(tokens, tick=-1))


def fold_committed_spine(
    chunks: Iterable[Sequence[T] | Mapping[str, Any]],
    *,
    initial: Sequence[T] = (),
) -> list[T]:
    """Fold committed spine chunks into a new list without altering any token record.

    Exp 1B ``commit`` and ``eos_tail`` dictionaries are accepted directly.  Token records
    are appended by reference: ids, pieces, frame/horizon metadata, and even object identity
    pass through unchanged.  Neither ``initial`` nor any input chunk is mutated.  A
    provisional chunk is rejected rather than accidentally promoted to immutable text.
    """

    folded = list(initial)
    for chunk in chunks:
        if isinstance(chunk, Mapping):
            kind = chunk.get("kind")
            if kind is not None and str(kind) not in SPINE_KINDS:
                raise ValueError(f"not a committed spine chunk: kind={kind!r}")
            tokens = chunk.get("tokens", ())
        else:
            tokens = chunk
        folded.extend(tokens)
    return folded


def _normalize_token(record: TokenRecord, *, tick: int, spine_s: int | None) -> SpeculativeToken:
    if isinstance(record, SpeculativeToken):
        local_j = int(record.local_j)
        frame = int(record.frame)
        if frame < 0 and local_j >= 0 and spine_s is not None:
            frame = int(spine_s) + local_j
        return SpeculativeToken(
            token=int(record.token),
            piece=str(record.piece),
            frame=frame,
            local_j=local_j,
            horizon=int(record.horizon),
            tick=int(tick),
        )
    if not isinstance(record, Mapping):
        raise TypeError(f"token must be SpeculativeToken or a mapping, got {type(record).__name__}")
    token_value = record.get("token", record.get("token_id"))
    if token_value is None:
        raise KeyError("token record is missing 'token' (or 'token_id')")
    piece_value = record.get("piece", record.get("text"))
    if piece_value is None:
        raise KeyError("token record is missing 'piece' (or 'text')")
    local_value = record.get("local_j", -1)
    local_j = int(local_value if local_value is not None else -1)
    frame_value = record.get("frame", record.get("global_frame", -1))
    frame = int(frame_value if frame_value is not None else -1)
    if frame < 0 and local_j >= 0 and spine_s is not None:
        frame = int(spine_s) + local_j
    if local_j < 0 and frame >= 0 and spine_s is not None:
        local_j = frame - int(spine_s)
    horizon_value = record.get("horizon", -1)
    return SpeculativeToken(
        token=int(token_value),
        piece=str(piece_value),
        frame=frame,
        local_j=local_j,
        horizon=int(horizon_value if horizon_value is not None else -1),
        tick=int(tick),
    )


def _normalize_tokens(
    records: Iterable[TokenRecord], *, tick: int, spine_s: int | None = None
) -> list[SpeculativeToken]:
    if isinstance(records, (str, bytes)) or isinstance(records, Mapping):
        raise TypeError("tokens must be an iterable of token records, not a string or one mapping")
    return [_normalize_token(record, tick=tick, spine_s=spine_s) for record in records]


def _identities(tokens: Sequence[SpeculativeToken]) -> tuple[tuple[int, str], ...]:
    return tuple((token.token, token.piece) for token in tokens)


def _lcp_length(a: Sequence, b: Sequence) -> int:
    limit = min(len(a), len(b))
    index = 0
    while index < limit and a[index] == b[index]:
        index += 1
    return index


def _is_prefix(prefix: Sequence, sequence: Sequence) -> bool:
    return len(prefix) <= len(sequence) and _lcp_length(prefix, sequence) == len(prefix)


def _slot_keys(tokens: Sequence[SpeculativeToken]) -> tuple[tuple[Any, ...], ...]:
    """Return stable per-token slots, using frame + within-frame occurrence when available."""

    occurrences: dict[Any, int] = {}
    slots = []
    for index, token in enumerate(tokens):
        base: tuple[Any, ...]
        if token.frame >= 0:
            base = ("frame", token.frame)
        else:
            base = ("index", index)
        occurrence = occurrences.get(base, 0)
        occurrences[base] = occurrence + 1
        slots.append((base[0], base[1], occurrence))
    return tuple(slots)


def _changed_slots(
    old: Sequence[SpeculativeToken], new: Sequence[SpeculativeToken]
) -> frozenset[tuple[Any, ...]]:
    old_ids, new_ids = _identities(old), _identities(new)
    common = _lcp_length(old_ids, new_ids)
    old_slots = _slot_keys(old)
    new_slots = _slot_keys(new)
    return frozenset(old_slots[common:]) | frozenset(new_slots[common:])


class LocalAgreementPolicy:
    """Mutable-preview and append-only commit state for one utterance.

    Parameters are intentionally small and replayable.  ``k=2`` selects the plan's LA-2
    operating point; ``holdback_tokens=1`` keeps the rightmost LCP token provisional.
    ``min_stable_ticks`` debounces a changed preview candidate before it can replace visible
    text.  ``max_rewrites`` bounds rewrites of each frame/token slot inside the trailing
    ``rewrite_window_ticks``; ``max_window_rewrites`` also bounds total rewrite batches in
    that window.  The anti-flicker defaults are hypotheses pending Exp 1B log replay.
    """

    def __init__(
        self,
        *,
        k: int = 2,
        holdback_tokens: int = 1,
        min_stable_ticks: int = 2,
        max_rewrites: int = 2,
        rewrite_window_ticks: int = 8,
        max_window_rewrites: int = 4,
        utterance_id: str = "",
    ) -> None:
        self.k = int(k)
        self.holdback_tokens = int(holdback_tokens)
        self.min_stable_ticks = int(min_stable_ticks)
        self.max_rewrites = int(max_rewrites)
        self.rewrite_window_ticks = int(rewrite_window_ticks)
        self.max_window_rewrites = int(max_window_rewrites)
        if self.k < 1:
            raise ValueError("k must be >= 1")
        if self.holdback_tokens < 0:
            raise ValueError("holdback_tokens must be >= 0")
        if self.min_stable_ticks < 1:
            raise ValueError("min_stable_ticks must be >= 1")
        if self.max_rewrites < 0 or self.max_window_rewrites < 0:
            raise ValueError("rewrite limits must be >= 0")
        if self.rewrite_window_ticks < 1:
            raise ValueError("rewrite_window_ticks must be >= 1")
        self.utterance_id = str(utterance_id)
        self._history: deque[tuple[SpeculativeToken, ...]] = deque(maxlen=self.k)
        self._rewrite_events: deque[tuple[int, frozenset[tuple[Any, ...]]]] = deque()
        self._pending_candidate: tuple[tuple[int, str], ...] | None = None
        self._pending_run = 0
        self.reset()

    def reset(self, utterance_id: str | None = None) -> None:
        """Clear all utterance text, histories, and counters; retain policy parameters."""

        if utterance_id is not None:
            self.utterance_id = str(utterance_id)
        self._committed: list[SpeculativeToken] = []
        self._preview: list[SpeculativeToken] = []
        self._spine_len = 0
        self._history.clear()
        self._rewrite_events.clear()
        self._pending_candidate = None
        self._pending_run = 0
        self._last_tick = -1
        self._last_provisional_tick: int | None = None
        self._commits = 0
        self._agreement_commits = 0
        self._spine_commits = 0
        self._rewrites = 0
        self._suppressed_rewrites = 0
        self._agreement_failures = 0

    @property
    def committed_tokens(self) -> tuple[SpeculativeToken, ...]:
        return tuple(self._committed)

    @property
    def preview_tokens(self) -> tuple[SpeculativeToken, ...]:
        return tuple(self._preview)

    @property
    def committed_text(self) -> str:
        return pieces_to_text(token.piece for token in self._committed)

    @property
    def preview_text(self) -> str:
        return pieces_to_text(token.piece for token in self._preview)

    @property
    def text(self) -> str:
        # Render the combined pieces once so a leading ▁ in the preview is not lost at the
        # committed/preview boundary by rendering and stripping each part independently.
        return pieces_to_text(token.piece for token in self._committed + self._preview)

    @property
    def spine_token_count(self) -> int:
        return int(self._spine_len)

    @property
    def counters(self) -> dict[str, int]:
        return {
            "commits": int(self._commits),
            "rewrites": int(self._rewrites),
            "preview_chars": len(self.preview_text),
            "committed_chars": len(self.committed_text),
            "agreement_failures": int(self._agreement_failures),
            "suppressed_rewrites": int(self._suppressed_rewrites),
            "agreement_commits": int(self._agreement_commits),
            "spine_commits": int(self._spine_commits),
            "committed_tokens": len(self._committed),
        }

    def _resolve_tick(self, tick: int | None) -> int:
        if tick is None:
            return self._last_tick + 1
        resolved = int(tick)
        if resolved < 0:
            raise ValueError("tick must be >= 0")
        if resolved <= self._last_tick:
            raise ValueError(f"ticks must be strictly increasing: {resolved} <= {self._last_tick}")
        return resolved

    def _clear_pending(self) -> None:
        self._pending_candidate = None
        self._pending_run = 0

    def _prune_rewrites(self, tick: int) -> None:
        while self._rewrite_events and tick - self._rewrite_events[0][0] >= self.rewrite_window_ticks:
            self._rewrite_events.popleft()

    def _rewrite_allowed(
        self,
        tick: int,
        old: Sequence[SpeculativeToken],
        new: Sequence[SpeculativeToken],
    ) -> bool:
        self._prune_rewrites(tick)
        if len(self._rewrite_events) >= self.max_window_rewrites:
            return False
        changed = _changed_slots(old, new)
        if changed and self.max_rewrites == 0:
            return False
        counts: dict[tuple[Any, ...], int] = {}
        for _event_tick, slots in self._rewrite_events:
            for slot in slots:
                counts[slot] = counts.get(slot, 0) + 1
        return all(counts.get(slot, 0) < self.max_rewrites for slot in changed)

    def _record_rewrite(
        self,
        tick: int,
        old: Sequence[SpeculativeToken],
        new: Sequence[SpeculativeToken],
    ) -> None:
        self._prune_rewrites(tick)
        self._rewrite_events.append((int(tick), _changed_slots(old, new)))
        self._rewrites += 1

    def _snapshot(
        self,
        *,
        tick: int,
        kind: str,
        new_committed: int = 0,
        rewritten: bool = False,
        suppressed_rewrite: bool = False,
        agreement_failure: bool = False,
    ) -> dict[str, Any]:
        return {
            "utterance_id": self.utterance_id,
            "tick": int(tick),
            "kind": str(kind),
            "committed_text": self.committed_text,
            "preview_text": self.preview_text,
            "text": self.text,
            "committed_tokens": self.committed_tokens,
            "preview_tokens": self.preview_tokens,
            "new_committed": int(new_committed),
            "rewritten": bool(rewritten),
            "suppressed_rewrite": bool(suppressed_rewrite),
            "agreement_failure": bool(agreement_failure),
            "counters": self.counters,
        }

    def _reconcile_visible(
        self,
        *,
        tick: int,
        kind: str,
        old_visible: Sequence[SpeculativeToken],
        candidate_visible: Sequence[SpeculativeToken],
        new_committed: int,
        authoritative: bool = False,
    ) -> dict[str, Any]:
        old_ids = _identities(old_visible)
        candidate_ids = _identities(candidate_visible)
        committed_ids = _identities(self._committed)

        if old_ids == candidate_ids or _is_prefix(old_ids, candidate_ids):
            # Metadata-only refresh, stability-only commit, and append are flicker-free.
            self._preview = list(candidate_visible[len(self._committed):])
            self._clear_pending()
            return self._snapshot(tick=tick, kind=kind, new_committed=new_committed)

        # If the newly committed prefix differs from the old visible prefix, omitting the
        # candidate would violate append-only commit.  Such authoritative corrections bypass
        # preview debounce/budgets but are still counted as visible rewrites.
        commit_driven = old_ids[: len(committed_ids)] != committed_ids
        if not authoritative and not commit_driven:
            if self._pending_candidate == candidate_ids:
                self._pending_run += 1
            else:
                self._pending_candidate = candidate_ids
                self._pending_run = 1
            stable = self._pending_run >= self.min_stable_ticks
            allowed = stable and self._rewrite_allowed(tick, old_visible, candidate_visible)
            if not allowed:
                self._suppressed_rewrites += 1
                # This branch guarantees the old visible sequence contains the committed
                # prefix; otherwise commit_driven would have forced acceptance above.
                if len(old_visible) < len(self._committed) or old_ids[: len(committed_ids)] != committed_ids:
                    raise AssertionError("internal error: suppressed candidate would omit committed text")
                self._preview = list(old_visible[len(self._committed):])
                return self._snapshot(
                    tick=tick,
                    kind=kind,
                    new_committed=new_committed,
                    suppressed_rewrite=True,
                )

        self._preview = list(candidate_visible[len(self._committed):])
        self._clear_pending()
        self._record_rewrite(tick, old_visible, candidate_visible)
        return self._snapshot(
            tick=tick,
            kind=kind,
            new_committed=new_committed,
            rewritten=True,
        )

    def observe_provisional(
        self,
        tokens: Iterable[TokenRecord],
        *,
        tick: int | None = None,
        spine_s: int | None = None,
    ) -> dict[str, Any]:
        """Observe one full speculative tail and return a display/counter snapshot."""

        resolved_tick = self._resolve_tick(tick)
        raw = _normalize_tokens(tokens, tick=resolved_tick, spine_s=spine_s)
        raw_ids = _identities(raw)
        old_visible = list(self._committed + self._preview)
        self._last_tick = resolved_tick

        adjacent = (
            self._last_provisional_tick is not None
            and resolved_tick == self._last_provisional_tick + 1
        )
        if not adjacent:
            self._history.clear()
            self._clear_pending()
        self._last_provisional_tick = resolved_tick

        # A probe starts at the actual spine.  Any LA-committed tail therefore has to be an
        # exact prefix of this probe; otherwise retaining the old display is the only way to
        # honor the no-uncommit contract without guessing an alignment.
        agreement_tail = self._committed[self._spine_len :]
        agreement_ids = _identities(agreement_tail)
        if not _is_prefix(agreement_ids, raw_ids):
            self._history.clear()
            self._clear_pending()
            self._agreement_failures += 1
            return self._snapshot(
                tick=resolved_tick,
                kind="provisional",
                suppressed_rewrite=True,
                agreement_failure=True,
            )

        # A failure means a token that was outside the previous trailing holdback (and was
        # therefore eligible for LA) changed or disappeared.  Count at most one per tick.
        if self.k > 1 and self._history:
            comparisons = list(self._history)[-(self.k - 1) :]
            if any(
                _lcp_length(_identities(previous), raw_ids)
                < max(0, len(previous) - self.holdback_tokens)
                for previous in comparisons
            ):
                self._agreement_failures += 1
        self._history.append(tuple(raw))

        new_committed = 0
        if len(self._history) == self.k:
            histories = list(self._history)
            common_length = len(raw)
            for previous in histories:
                common_length = min(common_length, _lcp_length(_identities(previous), raw_ids))
            stable_length = max(0, common_length - self.holdback_tokens)
            current_tail_length = len(self._committed) - self._spine_len
            if stable_length > current_tail_length:
                additions = raw[current_tail_length:stable_length]
                self._committed.extend(additions)
                new_committed = len(additions)
                self._commits += 1
                self._agreement_commits += 1

        committed_tail_length = len(self._committed) - self._spine_len
        candidate_visible = list(self._committed + raw[committed_tail_length:])
        return self._reconcile_visible(
            tick=resolved_tick,
            kind="provisional",
            old_visible=old_visible,
            candidate_visible=candidate_visible,
            new_committed=new_committed,
        )

    def commit_spine(
        self,
        tokens: Iterable[TokenRecord],
        *,
        tick: int | None = None,
    ) -> dict[str, Any]:
        """Fold one newly settled spine delta into the append-only display.

        Spine deltas may confirm tokens already committed by LA.  They are not duplicated.
        A conflicting overlap raises ``SpineConflictError`` and leaves all state untouched.
        """

        resolved_tick = self._resolve_tick(tick)
        spine_tokens = _normalize_tokens(tokens, tick=resolved_tick)
        spine_ids = _identities(spine_tokens)
        agreement_tail = self._committed[self._spine_len :]
        agreement_ids = _identities(agreement_tail)
        overlap = min(len(spine_tokens), len(agreement_tail))
        if spine_ids[:overlap] != agreement_ids[:overlap]:
            raise SpineConflictError(
                "spine delta conflicts with agreement-committed text at token "
                f"{_lcp_length(spine_ids[:overlap], agreement_ids[:overlap])}; "
                "strict no-uncommit policy left unchanged"
            )

        old_visible = list(self._committed + self._preview)
        old_committed_length = len(self._committed)
        if len(spine_tokens) > len(agreement_tail):
            self._committed.extend(spine_tokens[len(agreement_tail) :])
        self._spine_len += len(spine_tokens)
        new_committed = len(self._committed) - old_committed_length
        self._last_tick = resolved_tick
        self._last_provisional_tick = None
        self._history.clear()
        self._clear_pending()
        if spine_tokens:
            self._commits += 1
            self._spine_commits += 1

        # Promote a matching provisional prefix without changing visible text.  If the spine
        # corrects that prefix, keep the exact spine and drop the now-unalignable old tail.
        committed_ids = _identities(self._committed)
        old_ids = _identities(old_visible)
        overlap_visible = min(len(old_ids), len(committed_ids))
        if old_ids[:overlap_visible] == committed_ids[:overlap_visible]:
            if len(old_visible) >= len(self._committed):
                candidate_visible = old_visible
            else:
                candidate_visible = list(self._committed)
        else:
            candidate_visible = list(self._committed)
        return self._reconcile_visible(
            tick=resolved_tick,
            kind="spine",
            old_visible=old_visible,
            candidate_visible=candidate_visible,
            new_committed=new_committed,
            authoritative=True,
        )

    def update(self, record: Mapping[str, Any], *, tick: int | None = None) -> dict[str, Any]:
        """Adapt an Exp 1B probe/commit record without importing the prototype or ORT."""

        if not isinstance(record, Mapping):
            raise TypeError("update expects one probe/commit mapping")
        kind = str(record.get("kind", "provisional"))
        record_tick = tick
        if record_tick is None:
            record_tick = record.get("tick", record.get("tick_idx", record.get("chunk")))
        tokens = record.get("tokens", ())
        if kind in PROVISIONAL_KINDS or kind.endswith("_probe"):
            spine_value = record.get("spine_s")
            return self.observe_provisional(
                tokens,
                tick=record_tick,
                spine_s=(int(spine_value) if spine_value is not None else None),
            )
        if kind in SPINE_KINDS:
            return self.commit_spine(tokens, tick=record_tick)
        raise ValueError(f"unknown speculative tick kind: {kind!r}")
