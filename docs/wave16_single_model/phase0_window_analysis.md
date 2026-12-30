# Phase 0 — offline window curve and what it implies for Exp 1.1 (DERIVED)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Measured: `results/wave16_offline_window_curve.json` (Step 0.3, stock offline whole-prefix path).

Threads=2 medians: 0.64 s → 74.9 ms, 0.96 → 125.2, 1.28 → 129.7, 1.60 → 160.6, 2.00 → 166.9,
2.56 → 200.5, 3.20 → 191.4, 4.00 → 206.2, 4.80 → 249.5, 6.40 → ~350 (log), 8.00 → ~450, 10.00 → 497.5.
Threads=1: 0.64 → 74.9, 3.20 → 207.3, 10.00 → 610.2 ms.

## DERIVED hop feasibility for the zero-pad-free sliding prefix (Exp 1.1)

A sliding-prefix strategy re-encodes the whole active buffer every hop. Approximate marginal cost
from the measured curve (threads=2): ~50–60 ms per additional audio second plus ~70–100 ms fixed
per-call overhead.

| W_cap_s | est. pass wall (DERIVED) | hop=0.24 s | hop=0.32 s | hop=0.48 s |
|---|---|---|---|---|
| 3.2 | ~190 ms | RTF ~0.79 | ~0.59 | ~0.40 |
| 4.8 | ~250 ms | ~1.04 | ~0.78 | ~0.52 |
| 6.4 | ~340 ms | ~1.42 | ~1.06 | ~0.71 |

Consequences for the Exp 1.1 gates (RTF ≤ 0.55 PASS / > 0.75 KILL):
- **W_cap=3.2 s** can pass only with hop ≥ ~0.4–0.48 s (or the adaptive overload guard raising hop).
- **W_cap=4.8 s** needs hop ≥ ~0.48 s; **W_cap=6.4 s** fails the gate even at 0.48 s on this CPU.
- Expected operating point if accuracy allows: W_cap 3.2–4.8 s + hop 0.48 s + adaptive guard.
  This is a DERIVED estimate from the measured window curve; the harness measures actuals.
