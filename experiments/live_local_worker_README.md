# Long-lived worker prototype (Temp only, no repo edits)

Minimal viable core of `%LOCALAPPDATA%\Temp\opencode\frost-longlived-worker-design.md`
(§2–§4), built in `%LOCALAPPDATA%\Temp\opencode\worker_proto\`:

| File | What |
|---|---|
| `live_local_worker.py` | The worker. Experiments-style process owning ONE `FrostASR.from_en_vad_transducer` engine (`models-native/parakeet06b-v2`, `threads=2`), loaded once at boot. `--fake` runs a stub engine for protocol tests (no model load). |
| `smoke_harness.py` | Client + benchmark. `--fake` = protocol test (no lock/model). Default = real run under `rtbench.lock` (mkdir mutex, acquired before any model load): 2 sequential sessions on testing_video slices vs spawn-per-session `live_local_server.py`, same (slice, mode) pairs both arms. |
| `results.json` | Timings + transcripts (written by the real run). |
| `worker_stderr.log`, `baseline_*.log`, `worker_fake_stderr.log` | Child stderr (per-session `create_session=…ms` / `finalize+flush=…ms` lines). |

## Protocol (implemented subset)

Parent → worker stdin (one `os.read` byte buffer, HEADER/PAYLOAD sub-FSM, §3.3):

```
HELLO proto=1
START <sid> mode=<off|gated6|gated10> [k=v ...]
DATA <sid> <nbytes>\n<payload: exactly nbytes, int16le mono 16kHz>   (2..65536, even)
STOP <sid>     flush remainder + finalize -> FINAL, DONE; stays alive
ABORT <sid>    discard -> ABORTED, DONE
PING [nonce]   -> PONG
SHUTDOWN       -> BYE, exit 0        (stdin EOF also exit 0, session discarded)
```

Worker → parent stdout (tab-separated, sid on every session line):

```
WORKER_READY \t proto=1
READY   \t <sid> \t <mode>
COMMIT  \t <sid> \t <seq> \t <text>
PROV    \t <sid> \t <seq> \t <text>
FINAL   \t <sid> \t <seq> \t <text>
ABORTED \t <sid> \t <seq>
DONE    \t <sid>
ERROR   \t <sid|-> \t <busy|bad_start|unknown_session|bad_command|decode_failed|finalize_failed|session_create_failed|bad_frame> \t <msg>
PONG    \t <nonce>
BYE
```

One active session; `START` while ACTIVE → `ERROR busy` (tested).
`DATA`/`STOP` wrong sid → `ERROR unknown_session`, payload skipped by
trusted length. Unrecoverable framing (odd/huge `nbytes`, >4096 B header)
→ `ERROR bad_frame`, exit 3 (parent must respawn). PCM re-sliced into
100 ms quanta as bytes arrive, exactly like `live_local_server.py`.
Text CR/LF/TAB sanitised to spaces.

Per-session mode: no repo edits allowed, so `create_session(**overrides)`
(§5.1) is replaced by the §5.2 stopgap —
`EnglishVadSegmentSession(engine._rec, **{**engine._ctx, **overrides})` —
with MODES taken from `web_ui/server.py:41-45`. Worker logs
`intra_commit=` per session so override landing is visible in stderr.

## Run

```
python smoke_harness.py --fake   # protocol test, ~1 s, no lock/model
python smoke_harness.py          # real timings (waits for rtbench.lock)
```

Slices (same both arms): A = testing_video_english_16k.wav[2s..10s] mode=off;
B = [18s..26s] mode=gated6. Audio fed as fast as the pipe drains in both
arms; line timestamps taken in reader threads. Headline metric:
worker `START→first-PROV` vs baseline `spawn→first-PROV` (baseline includes
the 0.6B load; worker boot reported separately).

## Timings (real run, under rtbench.lock)

Run 2026-12-14 ~19:37, lock acquired after 107.6s wait on attempt 2
(attempt 1 timed out at 1800s — lost the 19:33:43 release race to
`repro_swarm_keybenches`). Full data: `results.json`.

| Metric | sliceA off (2–10s) | sliceB gated6 (18–26s) |
|---|---|---|
| Worker boot spawn→WORKER_READY | 2.625s (once) | same process |
| Worker START→READY (create_session) | 0.094s (internal 97.6ms) | 0.125s (internal 111.0ms) |
| **Worker START→first-PROV** | **0.187s** | **0.219s** |
| Worker STOP→FINAL/DONE | 0.985s | 1.719s |
| **Baseline spawn→first-PROV** | **2.703s** | **2.719s** |
| Baseline spawn→FINAL | 6.485s | 7.391s |
| First-PROV speedup | 14.5× | 12.4× |

Transcript parity: FINAL texts byte-identical between arms on both
slices; PROV/COMMIT counts identical (A: 10 prov/1 commit, B: 9/0).
Worker stderr confirms per-session mode landed (`intra_commit=False`
for off, `True` for gated6) via the §5.2 stopgap ctx merge.

Caveats: (1) boot 2.4s is page-cache-warm (audit's 6–40s presumably
colder) — cold-cache first-PROV gap should be larger, warm START→PROV
numbers are the steady-state claim. (2) Audio fed as fast as the pipe
drains in both arms, so START→PROV is compute latency (~0.1s VAD
create + first provisional decode), not realtime-paced mic latency.
(3) n=1 per arm; no variance estimate.

## Gaps vs full design

- **No `FrostASR.create_session(**overrides)` (§5.1)** — repo edits were
  out of scope; the §5.2 private-attr stopgap is used instead. Real
  integration should land §5.1 (~15 lines) and switch `make_session`.
- **No server integration (§6, §9):** no LocalWorker manager, admission
  queue, SSE demux, writer lock, watchdog/restart, `/api/worker`, idle
  reaper, queue caps, or `FROST_LOCAL_WORKER` flag in `web_ui/server.py`.
  The harness is a single-threaded sequential client only.
- **No warm-up session (§4 Phase 1.5)** — first real session may pay
  first-decode graph/thread-pool init on top of VAD construction.
- **No soak/RSS (§4, §10 Phase 4):** only 2 sessions run; no ≥50-cycle
  RSS-drift check, no proactive restart-after-N-sessions policy.
- **Crash paths untested against the real engine:** fake engine covers
  busy/bad_frame/2-session reuse/EOF/SHUTDOWN; real decode_failed /
  finalize_failed / mid-session crash recovery is code-present but
  unexercised (no fault injection in this run).
- **Mode coverage:** off + gated6 only (gated10 is wired in MODES but not
  smoked); extra `k=v` overrides parsed/whitelisted but not timing-run.
- **Lock protocol caveat:** the swarm mixes mkdir-dir and msvcrt-file
  `rtbench.lock` protocols; this harness uses the dominant mkdir protocol
  and waits rather than stealing (see final report for wait time).
- **vm110 untouched** (by design, design §12.3).
- Prototype-only hacks: `FROST_ASR_ROOT` defaults to the Desktop frost-asr
  checkout (worker lives in Temp, so `parents[1]` is meaningless);
  `--fake` stub engine ships in the same file.
