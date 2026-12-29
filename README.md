# claude-quota-shadow

High-throughput, cache-aware HTTP/1.1 passthrough and active history-governance proxy for Anthropic `/v1/messages` clients (including Claude Code).

## What It Does

`claude-quota-shadow` sits locally between your Anthropic API client and upstream (`https://api.anthropic.com` or a local upstream proxy):

1. **Zero-overhead passthrough & shadow telemetry (`cqshadow/proxy.py`, `cqshadow/analyze.py`)**:
   - Streams HTTP/1.1 & SSE responses chunk-by-chunk with `TCP_NODELAY`, Linux `TCP_QUICKACK`, IPv4-first connect, and upstream keep-alive pooling.
   - Runs a separate low-priority analysis worker (`os.nice(19)`) that logs **sizes only** (never message content) to `state/shadow.jsonl`.
2. **Cache-priced active history governor (`cqshadow/active.py`)**:
   - **Kill-switch gated**: active rewriting is OFF unless `state/active.on` exists; deleting the flag disables rewriting immediately with zero restart.
   - **Cold-TTL free rewrites + warm payback gating**: never breaks an active Anthropic prompt cache (`5m` or `1h` TTL) unless measured downstream savings beat the exact cache-write break-even cost.
   - **Envelope-invariant zero-parse wire splice**: C99 (`_fast_scan.c`) + SHA-256 prefix authentication handles rolling `cache_control` markers and dynamic `system`/`metadata`/`max_tokens` headers in `<1 ms` p50 on warm multi-turn sessions.
   - **Lossless disk-backed blob store**: original tool outputs are saved on disk with collision-widening SHA-256 handles so nothing is lost.
3. **Opt-in cache-economics-gated levers**:
   - **Stale assistant prose compaction** (`state/active_prose.on` or `CQ_ACTIVE_PROSE=1`, default OFF): compacts verbose assistant `text` blocks strictly inside `[0..w)` while preserving 100% of signed `thinking` blocks, `tool_use` blocks, user constraints, and recent messages (`>= w`).
   - **Cold-init + monotonic-union tool catalog pruning** (`state/active_tools.on` or `CQ_ACTIVE_TOOLS=1`, default OFF): prunes large tool catalogs (`>= 15` tools) on cold starts / TTL expirations, freezes `tools` during warm turns to avoid KV-cache thrashing, and monotonically appends newly demanded tools on topic shifts.
4. **Anthropic Prompt-Cache Economics Replay Harness (`cqshadow/econ_replay.py`)**:
   - Deterministic prefix-match billing simulator (`0.10x` cache read, `1.25x` 5m cache write / `2.00x` 1h write, `1.00x` uncached) verifying net billed-token impact before enabling any lever live.

## Measured Prompt-Cache Replay Results

Across 6 multi-turn workloads (prose-heavy warm, log-heavy warm, 150-tool MCP fleet with topic shift, idle-TTL resume, short large-catalog warm, and 4-domain multi-topic oscillation) via `python3 -m cqshadow.econ_replay`:

| Policy | Total Billed Tokens | vs Raw | vs Tool-Only Active | Warm Cache Breaks | Safety & Recall |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `P0_raw` (unmodified) | 2,455,149 | 0.00% | -7.82% | 0 | PASS |
| `P1_active_tool_only` (default active) | 2,277,133 | +7.25% | 0.00% | 1 | PASS |
| `P3_active_prose_gated` (`CQ_ACTIVE_PROSE=1`) | 2,106,975 | +14.18% | +7.47% | 1 | PASS |
| `P4_tools_naive_per_turn` (anti-pattern) | 3,572,386 | **-45.51%** | **-56.88%** | **24** | PASS |
| `P5_tools_cold_monotonic` (`CQ_ACTIVE_TOOLS=1`) | 2,066,100 | +15.85% | +9.27% | 4 | PASS |
| `P6_combined_gated` (prose + monotonic tools) | 1,891,470 | **+22.96%** | **+16.94%** | 4 | PASS |

> Key takeaway: naive per-turn tool pruning (`P4`) breaks the `tools -> system -> messages` KV cache prefix on topic oscillation and increases billed tokens by up to 5x (`-401.9%` on `W6_multi_topic_oscillation`). Cold-init + monotonic-union gating (`P5`/`P6`) avoids thrashing while delivering `+16.94%` additional billed-token savings over tool-output compression alone.

## Quick Start

### 1. Build the optional C99 fast scanner (recommended)

```bash
make build-ext
```

If `_fast_scan.so` is not compiled, all Python fallbacks continue to work transparently.

### 2. Run the test suite

```bash
make test
```

### 3. Run the proxy

```bash
python3 -m cqshadow.proxy \
  --port 8743 \
  --upstream https://api.anthropic.com
```

Point your client at `http://127.0.0.1:8743` (for example `ANTHROPIC_BASE_URL=http://127.0.0.1:8743`).

### 4. Instant Kill-Switch Controls

- Enable active tool-output governance: `touch state/active.on` (disable: `rm state/active.on`)
- Enable opt-in stale assistant prose compaction: `touch state/active_prose.on` (or `CQ_ACTIVE_PROSE=1`)
- Enable opt-in cold+monotonic tool catalog pruning: `touch state/active_tools.on` (or `CQ_ACTIVE_TOOLS=1`)
- Inspect live health & latency telemetry: `curl -s http://127.0.0.1:8743/_cqshadow/health`

### 5. Run the Prompt-Cache Economics Replay Benchmark

```bash
python3 -m cqshadow.econ_replay
```

## Safety Invariants

- **Fail-open forwarding**: any rewrite or analysis exception logs the error type and forwards the exact original request bytes untouched.
- **No content logging**: `state/shadow.jsonl` and `state/active.jsonl` record sizes, timings, and counters only.
- **Signed thinking immunity**: `thinking` blocks (signed or unsigned), `tool_use` blocks, `is_error` tool results, and user constraints are never mutated.

## License

MIT — see [LICENSE](LICENSE).
