<p align="center">
  <img src="assets/logo.svg" alt="claude-quota-shadow logo" width="780" />
</p>

# claude-quota-shadow

Long coding sessions with Claude burn through usage limits quickly because every new turn re-sends old terminal logs, verbose past replies, and dozens of tool definitions. `claude-quota-shadow` is a lightweight local proxy that sits between your Claude client and the Anthropic API to trim that wasted input without breaking prompt caching or losing important errors and code context.

Before trimming any wasted input, the proxy starts in pure passthrough mode and forwards every byte unchanged while logging sizes only. You decide when to turn compression on, and you can switch any optimization off immediately by deleting a single flag file. Nothing is ever modified without your explicit opt-in.

## How It Works

Because the local proxy runs on `127.0.0.1:8743`, every request from your client (such as Claude Code) passes through it on the way to `https://api.anthropic.com`. Streaming responses return chunk by chunk with no buffering delay, while a separate low-priority background worker estimates how much space each compression lever would save (`Claude Client -> claude-quota-shadow (127.0.0.1:8743) -> Anthropic API`).

That separation between shadow measurement and active rewriting lets you observe real savings on your own workload before changing a single byte of live traffic. Yet measuring raw character savings alone is not enough, because careless compression can actually raise your API bill.

## Why Naive Compression Backfires

Careless compression raises your API bill because Anthropic prompt caching bills unchanged prefix tokens at `0.10x` of the base rate, while writing new cached tokens costs `1.25x` on a 5-minute cache (or `2.00x` on a 1-hour cache). Since Anthropic matches the cached prefix strictly from the start in the order `tools -> system -> messages`, changing a single tool definition or editing an older cached message invalidates everything after that point.

When a proxy blindly trims tools or rewrites old messages on every turn, that cache invalidation forces the API to re-bill the entire conversation at `1.25x` instead of reading it at `0.10x`. Therefore, `claude-quota-shadow` tracks each session's cache lifetime and only rewrites history when a session starts fresh, after a cache timeout expires, or when measured future read savings outweigh the one-time rewrite cost.

## Three Opt-In Savings Levers

Because each part of a prompt obeys different cache rules, `claude-quota-shadow` keeps all three savings levers behind separate instant kill switches. Deleting a lever's flag file turns it off on the very next request with zero restart required.

- **Old tool output compression (`state/active.on`)**: Compresses repetitive old command logs, test output, and large listings while keeping your recent messages untouched and preserving errors, stack traces, and file paths. Every compressed output is saved verbatim in `state/blobs/` by its SHA-256 hash so the original text stays recoverable on disk.
- **Old assistant prose compaction (`state/active_prose.on` or `CQ_ACTIVE_PROSE=1`, default off)**: Shortens verbose narration in older assistant replies inside the archive window without touching recent turns. It never alters `thinking` blocks (preserving Anthropic cryptographic signatures), tool calls, user prompts, or error outputs.
- **Cache-safe tool catalog pruning (`state/active_tools.on` or `CQ_ACTIVE_TOOLS=1`, default off)**: When a client sends 15 or more tool schemas, this lever keeps core tools plus tools relevant to your prompt while the session is cold, then freezes the list while the cache is warm. If your conversation switches topics mid-session, it appends only the newly needed tools instead of dropping old ones, avoiding repeated cache resets.

To verify that these three levers save real billed tokens rather than merely shrinking raw JSON, the repository includes a deterministic Anthropic prompt-cache billing simulator (`python3 -m cqshadow.econ_replay`). It replays full multi-turn conversations under Anthropic's exact cache-prefix matching rules so you can inspect the net cost impact before enabling any switch live.

## Measured Billing Results

Running that billing simulator across six multi-turn coding workloads (prose-heavy sessions, heavy test logs, a 150-tool MCP catalog with a topic shift, idle cache timeouts, short large-catalog sessions, and a 4-domain alternating workflow) measures exact net billed tokens. In the table below, compare both total billed tokens (`0.10x` cache reads, `1.25x` cache writes, and `1.00x` uncached input) and warm cache breaks across each strategy.

| Strategy | Total Billed Tokens | Savings vs Raw | Savings vs Default Active | Warm Cache Breaks | Safety & Recall |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Unmodified baseline (`P0_raw`) | 2,455,149 | 0.00% | -7.82% | 0 | PASS |
| Old tool outputs only (`state/active.on`) | 2,277,133 | +7.25% | 0.00% | 1 | PASS |
| Tool outputs + gated old prose (`active_prose.on`) | 2,106,975 | +14.18% | +7.47% | 1 | PASS |
| Naive per-turn tool pruning (anti-pattern) | 3,572,386 | **-45.51%** | **-56.88%** | **24** | PASS |
| Cache-safe monotonic tool pruning (`active_tools.on`) | 2,066,100 | +15.85% | +9.27% | 4 | PASS |
| Combined gated prose + monotonic tools | 1,891,470 | **+22.96%** | **+16.94%** | 4 | PASS |

The contrast in that table shows why cache-aware gating matters so much in real sessions. Naive per-turn tool pruning caused 24 warm cache breaks and increased total billed tokens by 45.51% (more than 5x higher on the alternating 4-domain workload), whereas combining cache-safe prose compaction with monotonic tool pruning cut total billed tokens by 22.96% while passing every safety and tool-recall check, ready to run locally in under a minute.

## Quick Start

Running the proxy locally in under a minute requires only Python 3.10 or newer plus a standard C compiler (`cc`) for the optional fast scanner. Follow these four steps from the repository root to verify the installation, start the proxy, connect your client, and control the kill switches:

- **Build and test**: Run `make test` to compile the C99 scanner (`vendor/claude_quota_frontier/_fast_scan.so`) and run all 48 unit and proxy tests.
- **Start the proxy**: Run `python3 -m cqshadow.proxy --port 8743 --upstream https://api.anthropic.com` to start in shadow passthrough mode (forwards every byte unchanged).
- **Connect your client**: Set `ANTHROPIC_BASE_URL=http://127.0.0.1:8743` in your shell and check live health anytime with `curl -s http://127.0.0.1:8743/_cqshadow/health`.
- **Toggle savings levers or replay**: Create `state/active.on` for tool-output compression, `state/active_prose.on` for gated old prose, or `state/active_tools.on` for monotonic tool pruning; delete `state/active.on` to revert to pure passthrough immediately, or run `make replay` to reproduce the billing benchmark above.

Even with all three savings levers turned on, the proxy enforces strict safety guardrails so an unexpected payload never disrupts a live session. Every switch can also be verified safely in shadow mode before forwarding any rewritten traffic.

## Safety Guarantees

Those safety guardrails ensure every forwarding and rewriting path fails open, keeps prompt data private, and preserves Anthropic API contracts. If any rewrite helper encounters malformed input or raises an error, the proxy records only the exception type and forwards your exact original request bytes untouched.

Telemetry logs in `state/shadow.jsonl` and `state/active.jsonl` store only byte counts, token estimates, timings, and counters, so prompt text and API keys are never written to disk logs. Inside message history, `thinking` blocks, `tool_use` blocks, `is_error` tool results, and recent turns stay strictly untouched, and the proxy binds to `127.0.0.1` by default so it is never exposed to the network.

## License

This safety-first proxy is open-source software licensed under the MIT License. See [LICENSE](LICENSE) for full license terms and [SECURITY.md](SECURITY.md) for security details and vulnerability reporting instructions. Contributions and issue reports are welcome once you run `make test` locally.
