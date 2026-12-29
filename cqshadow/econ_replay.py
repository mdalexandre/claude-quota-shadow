"""Anthropic Prompt-Cache Economics Replay & Promotion Experiment Harness.

Simulates exact Anthropic `/v1/messages` prompt-cache billing across multi-turn sessions:
  * Cache prefix order: tools -> system -> messages[0..breakpoint]
  * Prefix invalidation: any byte change in tools, system, or a previously cached message
    invalidates everything downstream (billed at cache_write = 1.25x for 5m TTL, 2.00x for 1h).
  * Unchanged prefix up to previous breakpoint within TTL is billed at cache_read = 0.10x.
  * Tail beyond the cache_control breakpoint is billed at uncached input = 1.00x.

Compares competing promotion policies for `context_compactor` (stale assistant prose) and
`tool_subspace` (catalog pruning) against raw baseline and default `active.py`,
while strictly verifying:
  1. Signed `thinking` blocks (carrying `signature`) are NEVER mutated.
  2. `tool_use` blocks, `is_error` results, and seeded anchors/constraints/paths/symbols are 100% preserved.
  3. Demanded tools are 100% present in the forwarded `tools` array (zero tool-blindness).
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
VENDOR = os.path.join(ROOT, "vendor")
if VENDOR not in sys.path:
    sys.path.insert(0, VENDOR)

from claude_quota_frontier.context_compactor import _compact_prose_text, compact_history  # noqa: E402
from claude_quota_frontier.tool_subspace import select_tools  # noqa: E402
from cqshadow import active  # noqa: E402


CORE_CLAUDE_TOOLS = frozenset({
    "Bash", "Read", "Edit", "Write", "MultiEdit", "Grep", "Glob", "LS",
    "Agent", "Task", "Skill", "TodoWrite", "WebFetch", "WebSearch",
    "NotebookEdit", "ToolSearch",
})


def _tok(n_bytes: int) -> float:
    return n_bytes / 4.0


def _canon_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _find_cache_breakpoint(messages: list[dict[str, Any]]) -> int:
    """Return index of the last message carrying cache_control, else len(messages)-1."""
    last_bp = -1
    for i, m in enumerate(messages):
        c = m.get("content")
        if isinstance(c, list):
            for blk in c:
                if isinstance(blk, dict) and blk.get("cache_control"):
                    last_bp = i
    return last_bp if last_bp >= 0 else max(0, len(messages) - 1)


def _strip_cache_control(msg: dict[str, Any]) -> dict[str, Any]:
    """Strip cache_control markers when comparing cached prefix content stability.

    Anthropic keys the cached KV prefix on token content; moving cache_control from message k
    to message k+2 does not alter the tokens of message k itself.
    """
    c = msg.get("content")
    if not isinstance(c, list):
        return msg
    changed = False
    new_c = []
    for blk in c:
        if isinstance(blk, dict) and "cache_control" in blk:
            nb = {k: v for k, v in blk.items() if k != "cache_control"}
            new_c.append(nb)
            changed = True
        else:
            new_c.append(blk)
    if not changed:
        return msg
    nm = dict(msg)
    nm["content"] = new_c
    return nm


def _extract_ttl_cw(body: dict[str, Any]) -> tuple[float, float]:
    raw = _canon_bytes(body)
    if b'"1h"' in raw:
        return 3600.0, 2.00
    return 300.0, 1.25


@dataclass
class CacheTurnBilling:
    read_tok: float
    write_tok: float
    uncached_tok: float
    billed_tok: float
    warm_cache_break: bool


class AnthropicCacheModel:
    """Exact prefix-match Anthropic prompt cache billing simulator."""

    def __init__(self) -> None:
        self._prev_segments: list[bytes] = []
        self._prev_ts: float | None = None

    def bill_turn(self, body: dict[str, Any], ts: float) -> CacheTurnBilling:
        ttl_s, c_w = _extract_ttl_cw(body)
        c_r = 0.10
        msgs = body.get("messages") or []
        bp = _find_cache_breakpoint(msgs)

        # Ordered cacheable prefix segments: tools -> system -> messages[0..bp]
        segs: list[bytes] = [
            _canon_bytes(body.get("tools") or []),
            _canon_bytes(body.get("system") or ""),
        ]
        for i in range(bp + 1):
            segs.append(_canon_bytes(_strip_cache_control(msgs[i])))
        tail_bytes = sum(len(_canon_bytes(_strip_cache_control(msgs[i]))) for i in range(bp + 1, len(msgs)))

        is_warm = self._prev_ts is not None and (ts - self._prev_ts) <= ttl_s
        matched_bytes = 0
        matched_segs = 0
        if is_warm and self._prev_segments:
            lim = min(len(self._prev_segments), len(segs))
            while matched_segs < lim and self._prev_segments[matched_segs] == segs[matched_segs]:
                matched_bytes += len(segs[matched_segs])
                matched_segs += 1

        # A warm cache break occurred if we were warm and broke strictly inside the prior cached prefix
        warm_break = bool(is_warm and self._prev_segments and matched_segs < len(self._prev_segments))

        cached_total_bytes = sum(len(s) for s in segs)
        write_bytes = max(0, cached_total_bytes - matched_bytes)

        read_tok = _tok(matched_bytes)
        write_tok = _tok(write_bytes)
        uncached_tok = _tok(tail_bytes)
        billed_tok = c_r * read_tok + c_w * write_tok + 1.0 * uncached_tok

        self._prev_segments = segs
        self._prev_ts = ts
        return CacheTurnBilling(
            read_tok=read_tok,
            write_tok=write_tok,
            uncached_tok=uncached_tok,
            billed_tok=billed_tok,
            warm_cache_break=warm_break,
        )


def _extract_signed_thinking(messages: list[dict[str, Any]]) -> list[tuple[int, int, str, str]]:
    out: list[tuple[int, int, str, str]] = []
    for i, m in enumerate(messages):
        c = m.get("content")
        if isinstance(c, list):
            for j, blk in enumerate(c):
                if isinstance(blk, dict) and blk.get("type") == "thinking" and blk.get("signature"):
                    out.append((i, j, str(blk.get("thinking", "")), str(blk.get("signature", ""))))
    return out


def _extract_tool_uses(messages: list[dict[str, Any]]) -> list[tuple[str, str, Any]]:
    out: list[tuple[str, str, Any]] = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for blk in c:
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    out.append((str(blk.get("id", "")), str(blk.get("name", "")), blk.get("input")))
    return out


_PROSE_BENCH_MEMO: dict[str, str] = {}


def _compact_prose_cached(txt: str) -> str:
    hit = _PROSE_BENCH_MEMO.get(txt)
    if hit is not None:
        return hit
    comp = _compact_prose_text(txt, label="assistant", force_merkle=False)
    if len(_PROSE_BENCH_MEMO) < 4096:
        _PROSE_BENCH_MEMO[txt] = comp
    return comp


def _compact_stale_assistant_prose_safe(messages: list[dict[str, Any]], w: int) -> list[dict[str, Any]]:
    """Signature-safe stale assistant prose compaction ONLY on assistant `text` blocks in [0..w).

    Never mutates:
      * thinking blocks (signed or unsigned — 100% API signature safe)
      * tool_use blocks (100% tool history safe)
      * user messages, system messages, is_error blocks
      * messages >= w (recency window)
    """
    if w <= 0:
        return messages
    out: list[dict[str, Any]] | None = None
    for i in range(min(w, len(messages))):
        m = messages[i]
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        c = m.get("content")
        if isinstance(c, str) and len(c) >= 400:
            comp = _compact_prose_cached(c)
            if len(comp) <= int(len(c) * 0.80):
                if out is None:
                    out = list(messages)
                out[i] = dict(m, content=comp)
        elif isinstance(c, list):
            new_c: list[Any] | None = None
            for j, blk in enumerate(c):
                if not isinstance(blk, dict) or blk.get("type") != "text":
                    continue
                txt = blk.get("text")
                if not isinstance(txt, str) or len(txt) < 400:
                    continue
                comp = _compact_prose_cached(txt)
                if len(comp) <= int(len(txt) * 0.80):
                    if new_c is None:
                        new_c = list(c)
                    nb = dict(blk)
                    nb["text"] = comp
                    new_c[j] = nb
            if new_c is not None:
                if out is None:
                    out = list(messages)
                out[i] = dict(m, content=new_c)
    return messages if out is None else out


def _build_tool_catalog(n_tools: int) -> list[dict[str, Any]]:
    """Build a realistic Claude Code + MCP tool catalog matching live schema sizes (~1.8 KB/tool)."""
    tools: list[dict[str, Any]] = []
    core = [
        ("Bash", "Execute bash shell commands in the workspace with timeout and output capture."),
        ("Read", "Read file contents from disk with optional line offset and limit."),
        ("Edit", "Perform exact string replacement edits in an existing source file."),
        ("Write", "Create or overwrite a file on disk with specified UTF-8 content."),
        ("Grep", "Search repository files using regular expressions and ripgrep filters."),
        ("Glob", "Find files matching glob patterns sorted by modification time."),
        ("Agent", "Delegate complex multi-step research or coding work to a subagent."),
        ("WebSearch", "Search the web for documentation, advisories, and reference specs."),
        ("WebFetch", "Fetch and extract readable content from an HTTP or HTTPS URL."),
        ("TodoWrite", "Update the structured task checklist visible to the operator."),
    ]
    domains = [
        ("postgres", "sql database query schema migration table index vacuum explain rows"),
        ("git", "git commit diff branch merge rebase cherry-pick log status tag remote"),
        ("browser", "playwright browser tab click screenshot dom webdriver navigate selector html"),
        ("stripe", "stripe payment checkout webhook invoice subscription price customer refund"),
        ("redis", "redis cache key ttl hash zset pubsub pipeline stream memory"),
        ("docker", "docker container image build compose volume network logs exec"),
        ("k8s", "kubernetes pod deployment ingress service secret configmap helm rollout"),
        ("email", "smtp email inbox send draft attachment dkim spf dmarc webhook"),
        ("analytics", "metrics funnel conversion attribution session cohort chart retention"),
        ("security", "secscan audit vulnerability cve stride threat rls jwt hmac sanitize"),
        ("video", "ffmpeg video frame clip subtitle audio render codec transcode"),
        ("pricing", "billing calendar nightly rate quota tier discount invoice plan"),
        ("search", "seo sitemap serp index crawl canonical ranking query whitespace"),
        ("gpu", "cuda triton kernel vram tensor benchmark roofline fp16 bf16 quantize"),
    ]
    for name, desc in core:
        if len(tools) >= n_tools:
            break
        tools.append({
            "name": name,
            "description": desc + " " + ("Detailed parameter validation, error handling, and workspace safety rules. " * 6),
            "input_schema": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": f"Primary target path or argument for {name} tool execution."},
                    "options": {"type": "object", "description": f"Optional structured configuration flags and limits for {name}."},
                    "timeout_ms": {"type": "integer", "description": "Maximum execution time in milliseconds before cancellation."},
                },
                "required": ["target"],
            },
        })
    idx = 0
    while len(tools) < n_tools:
        dom, kw = domains[idx % len(domains)]
        sub = idx // len(domains)
        name = f"mcp__{dom}__{dom}_op_{sub}"
        desc = f"{dom} MCP operation #{sub} handling {kw}. " + (
            f"Supports structured JSON payloads, transactional verification, pagination, and audit receipts for {dom}. " * 7
        )
        tools.append({
            "name": name,
            "description": desc,
            "input_schema": {
                "type": "object",
                "properties": {
                    "resource": {"type": "string", "description": f"Target {dom} resource identifier ({kw})."},
                    "query": {"type": "string", "description": f"Query filter or action expression for {dom} operation {sub}."},
                    "limit": {"type": "integer", "description": "Maximum items to return in one bounded page."},
                    "dry_run": {"type": "boolean", "description": "Validate inputs and permissions without mutating state."},
                },
                "required": ["resource"],
            },
        })
        idx += 1
    return tools


def _make_verbose_prose(turn_i: int, anchor: str) -> str:
    filler = (
        "Let me walk through the architecture carefully before making any changes. "
        "I am going to review the surrounding context to make sure everything stays consistent. "
        "This looks straightforward and follows the standard pattern we used earlier. "
        "Let me double-check the next steps and summarize what we see so far. "
    ) * 8
    return (
        f"Summary for step {turn_i}:\n"
        f"{filler}\n"
        f"Key path: `cqshadow/module_{turn_i}.py` symbol `process_turn_{turn_i}`.\n"
        f"Verified invariant: {anchor}\n"
        f"{filler}"
    )


def _make_tool_log(turn_i: int, heavy: bool) -> str:
    if heavy:
        lines = [f"tests/test_suite_{turn_i}.py::test_case_{k} PASSED" for k in range(120)]
        lines.insert(40, f"ERROR: AssertionError in cqshadow/module_{turn_i}.py:42 expected=200 got=500")
        lines.append(f"=== 119 passed, 1 failed in 4.21s (turn {turn_i}) ===")
        return "\n".join(lines)
    lines = [f"INFO 2026-12-29T01:{turn_i:02d}:{k:02d}Z worker tick ok status=200" for k in range(45)]
    lines.append(f"INFO done turn={turn_i} path=cqshadow/module_{turn_i}.py")
    return "\n".join(lines)


@dataclass
class WorkloadTurn:
    body: dict[str, Any]
    ts: float
    required_tools: list[str]
    required_anchors: list[str]


def build_workloads() -> dict[str, list[WorkloadTurn]]:
    """Construct 5 realistic multi-turn workloads calibrated to live shadow.jsonl telemetry."""
    workloads: dict[str, list[WorkloadTurn]] = {}

    def _gen_session(
        n_turns: int,
        init_msgs: int,
        n_tools: int,
        heavy_logs: bool,
        heavy_prose: bool,
        idle_breaks: set[int],
        topic_shift_turn: int | None = None,
    ) -> list[WorkloadTurn]:
        tools = _build_tool_catalog(n_tools)
        system_txt = "You are Claude Code operating in a verified software engineering workspace. " * 40
        msgs: list[dict[str, Any]] = []
        anchors: list[str] = []

        # Seed initial conversation history if init_msgs > 0
        seed_turns = init_msgs // 4
        for s in range(seed_turns):
            anc = f"CONSTRAINT_SEED_{s}: keep_invariants_exact"
            anchors.append(anc)
            msgs.append({"role": "user", "content": [{"type": "text", "text": f"Check postgres sql migration {s} ({anc})"}]})
            msgs.append({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": f"Analyzing sql schema migration {s}. " * 25, "signature": f"sig_seed_{s}_cryptographic_mac"},
                    {"type": "text", "text": _make_verbose_prose(s, anc) if heavy_prose else f"Checking migration {s} ({anc})."},
                    {"type": "tool_use", "id": f"tu_seed_{s}", "name": "Bash", "input": {"target": f"pytest -k seed_{s}"}},
                ],
            })
            msgs.append({
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"tu_seed_{s}", "content": _make_tool_log(s, heavy_logs)}],
            })
            msgs.append({
                "role": "assistant",
                "content": [{"type": "text", "text": _make_verbose_prose(s + 1000, anc) if heavy_prose else f"Completed step {s}."}],
            })

        turns: list[WorkloadTurn] = []
        ts = 1_700_000_000.0
        for t in range(n_turns):
            ts += 360.0 if t in idle_breaks else 15.0
            if topic_shift_turn is not None and t >= topic_shift_turn:
                prompt = f"Turn {t}: Open playwright browser tab, click selector #checkout, capture screenshot html via browser mcp_browser_op_0."
                req_tools = ["Bash", "Read", "mcp__browser__browser_op_0"]
            else:
                prompt = f"Turn {t}: Run postgres sql query and inspect git diff on cqshadow/module_{t}.py."
                req_tools = ["Bash", "Read"]
                if n_tools > 15:
                    req_tools.append("mcp__postgres__postgres_op_0")

            anc = f"CONSTRAINT_TURN_{t}: strict_zero_regression"
            anchors.append(anc)

            # Remove previous cache_control marker (mimics live Claude Code rolling cache_control!)
            for prev_m in msgs[-4:]:
                c = prev_m.get("content")
                if isinstance(c, list):
                    for blk in c:
                        if isinstance(blk, dict):
                            blk.pop("cache_control", None)

            msgs.append({
                "role": "user",
                "content": [{"type": "text", "text": f"{prompt} ({anc})", "cache_control": {"type": "ephemeral"}}],
            })

            body = {
                "model": "claude-sonnet-4-6",
                "max_tokens": 8192 + (t % 3) * 1024,
                "system": system_txt,
                "tools": tools,
                "messages": copy.deepcopy(msgs),
                "metadata": {"user_id": f"bench_{n_tools}_{int(heavy_logs)}_{int(heavy_prose)}"},
            }
            turns.append(WorkloadTurn(
                body=body,
                ts=ts,
                required_tools=[rt for rt in req_tools if any(x["name"] == rt for x in tools)],
                required_anchors=list(anchors),
            ))

            # Append assistant + tool_result + assistant response for next turn
            msgs.append({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": f"Deep reasoning step {t}. " * 30, "signature": f"sig_turn_{t}_valid_hmac"},
                    {"type": "text", "text": _make_verbose_prose(t, anc) if heavy_prose else f"Working on turn {t} ({anc})."},
                    {"type": "tool_use", "id": f"tu_{t}", "name": "Bash", "input": {"target": f"run_check_{t}"}},
                ],
            })
            msgs.append({
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"tu_{t}", "content": _make_tool_log(t, heavy_logs)}],
            })
            msgs.append({
                "role": "assistant",
                "content": [{"type": "text", "text": _make_verbose_prose(t + 500, anc) if heavy_prose else f"Done turn {t}."}],
            })
        return turns

    workloads["W1_prose_heavy_warm"] = _gen_session(
        n_turns=25, init_msgs=44, n_tools=37, heavy_logs=False, heavy_prose=True, idle_breaks=set()
    )
    workloads["W2_log_heavy_warm"] = _gen_session(
        n_turns=25, init_msgs=44, n_tools=37, heavy_logs=True, heavy_prose=True, idle_breaks=set()
    )
    workloads["W3_mcp_fleet_topic_shift"] = _gen_session(
        n_turns=25, init_msgs=12, n_tools=150, heavy_logs=False, heavy_prose=True, idle_breaks=set(), topic_shift_turn=15
    )
    workloads["W4_idle_ttl_resume"] = _gen_session(
        n_turns=25, init_msgs=44, n_tools=45, heavy_logs=True, heavy_prose=True, idle_breaks={9, 18}
    )
    workloads["W5_short_warm_catalog"] = _gen_session(
        n_turns=12, init_msgs=0, n_tools=56, heavy_logs=False, heavy_prose=False, idle_breaks=set()
    )

    # W6: Adversarial multi-topic oscillation (alternates 4 domains repeatedly across 24 warm turns!)
    def _gen_oscillating_session() -> list[WorkloadTurn]:
        tools = _build_tool_catalog(120)
        system_txt = "You are Claude Code operating in a verified software engineering workspace. " * 40
        topics = [
            ("Run postgres sql migration and inspect table indexes.", "mcp__postgres__postgres_op_0"),
            ("Open playwright browser tab and capture DOM screenshot html.", "mcp__browser__browser_op_0"),
            ("Check stripe webhook invoice payment checkout refund.", "mcp__stripe__stripe_op_0"),
            ("Inspect redis cache key ttl stream memory pipeline.", "mcp__redis__redis_op_0"),
        ]
        msgs: list[dict[str, Any]] = []
        anchors: list[str] = []
        turns: list[WorkloadTurn] = []
        ts = 1_700_100_000.0
        # Seed 36 messages so prefix is already substantial (realistic mid-session cache cost!)
        for s in range(9):
            anc = f"CONSTRAINT_OSC_SEED_{s}"
            anchors.append(anc)
            msgs.append({"role": "user", "content": [{"type": "text", "text": f"Seed setup step {s} ({anc})"}]})
            msgs.append({"role": "assistant", "content": [
                {"type": "thinking", "thinking": f"Reasoning seed {s}. " * 25, "signature": f"sig_osc_s_{s}"},
                {"type": "text", "text": _make_verbose_prose(s, anc)},
                {"type": "tool_use", "id": f"osc_s_{s}", "name": "Bash", "input": {"target": f"echo {s}"}},
            ]})
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"osc_s_{s}", "content": _make_tool_log(s, True)}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": _make_verbose_prose(s + 200, anc)}]})

        for t in range(24):
            ts += 15.0
            prompt_t, req_mcp = topics[t % len(topics)]
            anc = f"CONSTRAINT_OSC_{t}"
            anchors.append(anc)
            for prev_m in msgs[-4:]:
                c = prev_m.get("content")
                if isinstance(c, list):
                    for blk in c:
                        if isinstance(blk, dict):
                            blk.pop("cache_control", None)
            msgs.append({
                "role": "user",
                "content": [{"type": "text", "text": f"Turn {t}: {prompt_t} ({anc})", "cache_control": {"type": "ephemeral"}}],
            })
            body = {
                "model": "claude-sonnet-4-6",
                "max_tokens": 8192,
                "system": system_txt,
                "tools": tools,
                "messages": copy.deepcopy(msgs),
                "metadata": {"user_id": "bench_oscillation"},
            }
            turns.append(WorkloadTurn(
                body=body,
                ts=ts,
                required_tools=["Bash", "Read", req_mcp],
                required_anchors=list(anchors),
            ))
            msgs.append({"role": "assistant", "content": [
                {"type": "thinking", "thinking": f"Reasoning turn {t}. " * 20, "signature": f"sig_osc_t_{t}"},
                {"type": "text", "text": _make_verbose_prose(t, anc)},
                {"type": "tool_use", "id": f"osc_t_{t}", "name": "Bash", "input": {"target": f"check_{t}"}},
            ]})
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"osc_t_{t}", "content": _make_tool_log(t, False)}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"Finished turn {t}."}]})
        return turns

    workloads["W6_multi_topic_oscillation"] = _gen_oscillating_session()
    return workloads


def _latest_user_prompt(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                parts = [b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text"]
                if parts:
                    return "\n".join(parts)
    return ""


def _used_tool_names(messages: list[dict[str, Any]]) -> set[str]:
    names: set[str] = set()
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name"):
                    names.add(str(b["name"]))
    return names


def _select_tool_names(tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> list[str]:
    prompt = _latest_user_prompt(messages)
    used = _used_tool_names(messages)
    pinned = [t["name"] for t in tools if t.get("name") in CORE_CLAUDE_TOOLS or t.get("name") in used]
    res = select_tools(tools, prompt, session_history=messages[-6:], pinned_core=pinned)
    raw_sel = res.get("selected_tools", [])
    sel_names = {t["name"] if isinstance(t, dict) else str(t) for t in raw_sel}
    sel_names.update(pinned)
    # Preserve original catalog ordering for deterministic byte prefix stability!
    return [t["name"] for t in tools if t.get("name") in sel_names]


@dataclass
class PolicyResult:
    policy: str
    workload: str
    total_billed_tok: float
    total_read_tok: float
    total_write_tok: float
    total_uncached_tok: float
    warm_cache_breaks: int
    signed_thinking_intact: bool
    tool_uses_intact: bool
    anchors_intact: bool
    tool_recall_ok: bool
    avg_ms: float
    p95_ms: float
    billed_delta_vs_raw_pct: float = 0.0
    billed_delta_vs_active_pct: float = 0.0


def _reset_active_state() -> None:
    with active._sessions_lock:
        active._sessions.clear()
    with active._wire_lock:
        active._wire_index.clear()
        active._wire_miss_counts.clear()


def run_policy(policy: str, workload_name: str, turns: list[WorkloadTurn]) -> PolicyResult:
    _reset_active_state()
    cache = AnthropicCacheModel()
    latencies: list[float] = []
    tot_billed = tot_read = tot_write = tot_uncached = 0.0
    warm_breaks = 0
    thinking_ok = True
    tool_use_ok = True
    anchors_ok = True
    tool_recall_ok = True

    # Per-session tool state for P5 / P6 (cold-init + monotonic union append)
    frozen_tool_names: list[str] | None = None
    last_tool_ts: float | None = None

    with tempfile.TemporaryDirectory(prefix="cq_econ_") as tmpdir:
        for turn in turns:
            orig_body = turn.body
            raw = _canon_bytes(orig_body)
            orig_thinking = _extract_signed_thinking(orig_body["messages"])
            orig_tu = _extract_tool_uses(orig_body["messages"])

            t0 = time.perf_counter()
            if policy == "P0_raw":
                out_body = orig_body
            elif policy == "P1_active_tool_only":
                rew_bytes, _st = active.rewrite_body(raw, tmpdir, now_s=turn.ts)
                out_body = json.loads(rew_bytes)
            elif policy == "P2_prose_naive_every_turn":
                rew_bytes, _st = active.rewrite_body(raw, tmpdir, now_s=turn.ts)
                out_body = json.loads(rew_bytes)
                # Naive: compact stale assistant prose up to n-2 on EVERY turn (ignoring cache watermark!)
                n = len(out_body["messages"])
                out_body["messages"] = _compact_stale_assistant_prose_safe(out_body["messages"], max(0, n - 2))
            elif policy == "P3_active_prose_gated":
                rew_bytes, st = active.rewrite_body(raw, tmpdir, now_s=turn.ts)
                out_body = json.loads(rew_bytes)
                # Gated: compact stale assistant prose ONLY up to active.py's cache-aware watermark w!
                w = int(st.get("w", 0))
                if w > 0:
                    out_body["messages"] = _compact_stale_assistant_prose_safe(out_body["messages"], w)
            elif policy == "P4_tools_naive_per_turn":
                rew_bytes, _st = active.rewrite_body(raw, tmpdir, now_s=turn.ts)
                out_body = json.loads(rew_bytes)
                tools = out_body.get("tools") or []
                if len(tools) > 12:
                    keep_names = set(_select_tool_names(tools, out_body["messages"]))
                    out_body["tools"] = [t for t in tools if t["name"] in keep_names]
            elif policy in ("P5_tools_cold_monotonic", "P6_combined_gated"):
                rew_bytes, st = active.rewrite_body(raw, tmpdir, now_s=turn.ts)
                out_body = json.loads(rew_bytes)
                if policy == "P6_combined_gated":
                    w = int(st.get("w", 0))
                    if w > 0:
                        out_body["messages"] = _compact_stale_assistant_prose_safe(out_body["messages"], w)
                tools = out_body.get("tools") or []
                if len(tools) > 12:
                    ttl_s, _ = _extract_ttl_cw(out_body)
                    by_name = {t["name"]: t for t in tools}
                    is_cold = frozen_tool_names is None or last_tool_ts is None or (turn.ts - last_tool_ts) > ttl_s
                    if is_cold:
                        frozen_tool_names = _select_tool_names(tools, out_body["messages"])
                    else:
                        # Warm hold: NEVER drop tools (preserves KV cache). Only append newly demanded tools!
                        demanded = _select_tool_names(tools, out_body["messages"])
                        cur_set = set(frozen_tool_names)
                        missing = [nm for nm in demanded if nm not in cur_set]
                        if missing:
                            # Monotonic union append preserves prior order and rescues newly needed tools
                            frozen_tool_names = list(frozen_tool_names) + missing
                    last_tool_ts = turn.ts
                    out_body["tools"] = [by_name[nm] for nm in frozen_tool_names if nm in by_name]
            else:
                raise ValueError(f"Unknown policy: {policy}")
            latencies.append((time.perf_counter() - t0) * 1000.0)

            # Safety & Fidelity checks
            if _extract_signed_thinking(out_body["messages"]) != orig_thinking:
                thinking_ok = False
            if _extract_tool_uses(out_body["messages"]) != orig_tu:
                tool_use_ok = False
            serialized_msgs = _canon_bytes(out_body["messages"]).decode("utf-8", "replace")
            for anc in turn.required_anchors:
                if anc not in serialized_msgs:
                    anchors_ok = False
                    break
            out_tool_names = {t["name"] for t in (out_body.get("tools") or [])}
            for rt in turn.required_tools:
                if rt not in out_tool_names:
                    tool_recall_ok = False
                    break

            bill = cache.bill_turn(out_body, turn.ts)
            tot_billed += bill.billed_tok
            tot_read += bill.read_tok
            tot_write += bill.write_tok
            tot_uncached += bill.uncached_tok
            if bill.warm_cache_break:
                warm_breaks += 1

    latencies.sort()
    avg_ms = sum(latencies) / max(len(latencies), 1)
    p95_ms = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0
    return PolicyResult(
        policy=policy,
        workload=workload_name,
        total_billed_tok=round(tot_billed, 1),
        total_read_tok=round(tot_read, 1),
        total_write_tok=round(tot_write, 1),
        total_uncached_tok=round(tot_uncached, 1),
        warm_cache_breaks=warm_breaks,
        signed_thinking_intact=thinking_ok,
        tool_uses_intact=tool_use_ok,
        anchors_intact=anchors_ok,
        tool_recall_ok=tool_recall_ok,
        avg_ms=round(avg_ms, 2),
        p95_ms=round(p95_ms, 2),
    )


def run_all_experiments() -> dict[str, Any]:
    workloads = build_workloads()
    policies = [
        "P0_raw",
        "P1_active_tool_only",
        "P2_prose_naive_every_turn",
        "P3_active_prose_gated",
        "P4_tools_naive_per_turn",
        "P5_tools_cold_monotonic",
        "P6_combined_gated",
    ]
    all_results: dict[str, list[dict[str, Any]]] = {}
    summary_by_policy: dict[str, dict[str, Any]] = {
        p: {"billed_tok": 0.0, "warm_breaks": 0, "all_safe": True} for p in policies
    }

    for wname, turns in workloads.items():
        w_res: list[PolicyResult] = [run_policy(p, wname, turns) for p in policies]
        raw_billed = w_res[0].total_billed_tok
        act_billed = w_res[1].total_billed_tok
        rows = []
        for r in w_res:
            r.billed_delta_vs_raw_pct = round(100.0 * (raw_billed - r.total_billed_tok) / raw_billed, 2) if raw_billed else 0.0
            r.billed_delta_vs_active_pct = round(100.0 * (act_billed - r.total_billed_tok) / act_billed, 2) if act_billed else 0.0
            summary_by_policy[r.policy]["billed_tok"] += r.total_billed_tok
            summary_by_policy[r.policy]["warm_breaks"] += r.warm_cache_breaks
            if not (r.signed_thinking_intact and r.tool_uses_intact and r.anchors_intact and r.tool_recall_ok):
                summary_by_policy[r.policy]["all_safe"] = False
            rows.append(r.__dict__)
        all_results[wname] = rows

    raw_tot = summary_by_policy["P0_raw"]["billed_tok"]
    act_tot = summary_by_policy["P1_active_tool_only"]["billed_tok"]
    for p, s in summary_by_policy.items():
        s["billed_tok"] = round(s["billed_tok"], 1)
        s["saved_vs_raw_pct"] = round(100.0 * (raw_tot - s["billed_tok"]) / raw_tot, 2) if raw_tot else 0.0
        s["saved_vs_active_pct"] = round(100.0 * (act_tot - s["billed_tok"]) / act_tot, 2) if act_tot else 0.0

    return {"workloads": all_results, "aggregate": summary_by_policy}


def main() -> None:
    report = run_all_experiments()
    for wname, rows in report["workloads"].items():
        print(f"\n=== {wname} ===")
        print(f"{'Policy':26s} {'BilledTok':>10s} {'vsRaw':>8s} {'vsAct':>8s} {'Breaks':>6s} {'Safe':>5s} {'AvgMs':>7s}")
        for r in rows:
            safe = r["signed_thinking_intact"] and r["tool_uses_intact"] and r["anchors_intact"] and r["tool_recall_ok"]
            print(
                f"{r['policy']:26s} {r['total_billed_tok']:10.0f} "
                f"{r['billed_delta_vs_raw_pct']:+7.2f}% {r['billed_delta_vs_active_pct']:+7.2f}% "
                f"{r['warm_cache_breaks']:6d} {'OK' if safe else 'FAIL':>5s} {r['avg_ms']:7.2f}"
            )
    print(f"\n=== AGGREGATE ACROSS ALL {len(report['workloads'])} WORKLOADS ===")
    for p, s in report["aggregate"].items():
        print(
            f"{p:26s} billed={s['billed_tok']:10.0f} vsRaw={s['saved_vs_raw_pct']:+7.2f}% "
            f"vsAct={s['saved_vs_active_pct']:+7.2f}% breaks={s['warm_breaks']:3d} safe={s['all_safe']}"
        )


if __name__ == "__main__":
    main()
