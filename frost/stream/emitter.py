"""Emitter: ghost / provisional / committed channels (spec §4.6).

Committed is append-only and asserted: emitted committed text must always
extend the previous committed text (never rewrite). Ghost = newest-window
raw decode (small right guard), provisional = active-region best hypothesis;
both are replaceable snapshots, never scored as committed.
"""

from __future__ import annotations

from frost.types import TokenEvent


class Emitter:
    def __init__(self) -> None:
        self.committed_text = ""

    def committed(self, delta_words: list[str], start_s: float, end_s: float,
                  emit_s: float) -> TokenEvent | None:
        delta = " ".join(delta_words)
        if not delta:
            return None
        new_text = (self.committed_text + " " + delta) if self.committed_text else delta
        assert new_text.startswith(self.committed_text), "committed rewrite attempt"
        self.committed_text = new_text
        return TokenEvent(token_id="words", text=(" " + delta if len(new_text) > len(delta) else delta),
                         emit_time_s=emit_s, start_time_s=start_s, end_time_s=end_s,
                         stability="committed")

    def provisional(self, text: str, start_s: float, end_s: float, emit_s: float,
                    ghost: bool = False) -> TokenEvent:
        return TokenEvent(token_id="ghost" if ghost else "words", text=text,
                          emit_time_s=emit_s, start_time_s=start_s, end_time_s=end_s,
                          stability="provisional")
