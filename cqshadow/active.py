"""Active mode: cache-priced history governor for Anthropic /v1/messages.

Cache-aware multi-tier history governance engine:
  * Cold-TTL free rewrites + byte-budgeted recency window (KEEP_MIN..KEEP, KEEP_BYTES=48KB).
  * Generational 2-tier archival (Tier-1: 10/8 + salient, Tier-2: 2/2 + salient) with
    exact measured-savings warm-cache break-even gating (staged vs direct archival).
  * Structure-preserving shape-run folding with salient error/needle immunity.
  * Prefix-stable backward references ([=addr blob:...] and [~addr blob:...|edits]) for exact
    repeats (>=256 chars), near-duplicate ingress views, repeated numeric substitutions, shifted
    folded-log prologues, chained references, and diagnostic-as-edit folding.
  * Collision-widening SHA-256 handles (16 -> 32 -> 64 hex) durably persisted to disk.
  * Cost-gated 256-byte cache-block tail alignment padding + cold-turn pad dropping.

Only non-error tool_result text in user messages is ever rewritten. Assistant messages, thinking
blocks, tool_use blocks, IDs, error results, and images are never mutated.
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import hashlib
import json
import os
import re
import sys
import threading
import time
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vendor'))

from claude_quota_frontier.output_compressor import (  # noqa: E402
    _FAST_SCAN_LIB,
    compress_tool_output,
)

KEEP = 40               # max recent messages kept verbatim
KEEP_MIN = 10           # always keep at least the last 10 messages verbatim
KEEP_BYTES = 48 * 1024  # byte-budgeted recency cap for compressible tool output
STEP = int(os.environ.get("CQ_ACTIVE_STEP", "40"))  # fallback stateless watermark granularity
MIN_CHARS = 2000        # smaller tool results stay as they are under watermark compaction
MAX_RATIO = 0.8         # a compressed result is used only when <= 80% of the original
TIER2_LAG = 20          # generational lag behind tier-1 watermark
T1_HEAD, T1_TAIL = 10, 8
T2_HEAD, T2_TAIL = 2, 2
RAW_DUP_MIN = 256       # exact raw repeats shorter than this cost less than a reference
RAW_DELTA_MIN = 512     # minimum size for raw near-duplicate delta referencing
RAW_DELTA_MAX_LINES = 8
RAW_HUNK_MAX_LINES = 12
RAW_DELTA_MAX_RATIO = 0.40
DELTA_MAX_LINES = 6
DELTA_MAX_RATIO = 0.5
CACHE_BLOCK = 256       # prompt-cache alignment block size
HANDLE_WIDTHS = (16, 32, 64)
MAX_MEMO_ENTRIES = 4096
MAX_MEMO_BYTES = 32 * 1024 * 1024  # 32 MiB cap on cached compressed outputs
MAX_SESSIONS = 256
MAX_SESSION_BYTES = int(os.environ.get("CQ_MAX_SESSION_BYTES", str(64 * 1024 * 1024)))  # 64 MiB cap on retained wire caches
MAX_WIRE_PREFIX_BYTES = int(os.environ.get("CQ_MAX_WIRE_PREFIX_BYTES", str(4 * 1024 * 1024)))  # 4 MiB per-session prefix cap
MAX_WIRE_BUCKET = 8
EXPECTED_REMAINING_TURNS = int(os.environ.get("CQ_EXPECTED_REMAINING_TURNS", "12"))
PROSE_MIN_CHARS = 400
TOOLS_MIN_CATALOG = 15
MAX_PROSE_MEMO = 2048
CORE_CLAUDE_TOOLS = frozenset({
    "Bash", "Read", "Edit", "Write", "MultiEdit", "Grep", "Glob", "LS",
    "Agent", "Task", "Skill", "TodoWrite", "WebFetch", "WebSearch",
    "NotebookEdit", "ToolSearch",
})

_INGRESS_HEADERS = ("[vmm-skeleton:", "[vmm-folded:", "[vmm-paged:")
_INGRESS_BLOB_RE = re.compile(r"(?:blob:|sha256=)([0-9a-f]{16,64})(?:\]|\s|\|)")
_BLOB_FIRST_RE = re.compile(r"blob:[0-9a-f]{16,64}")
_DIGITS_RE = re.compile(r"\d+")
_DECIMAL_RE = re.compile(r"[0-9]+")
_WS_RE = re.compile(r"[ \t]+")
_REPEAT_RE = re.compile(r"(\S)\1{7,}")
_FOLD_RUN_RE = re.compile(r"  \.\.\. ([0-9]+) similar lines L([0-9]{1,18})-L([0-9]{1,18}) \.\.\.")
_FOLD_PREFIX_LIMIT = 3
_NUMBERED_PROLOGUE_RE = re.compile(r"(#[ \t]+(?:[^\W\d_]+[ \t]+)+)([0-9]+)")
_STRUCTURE_RE = re.compile(
    r'^\s*(?:#|["\']|(?:async\s+)?(?:def|class)\s|key\s+`|File\s+["\']|\^+)'
)
_SALIENT_RE = re.compile(
    r"(?:ERROR|CRITICAL|FATAL|FAILED|AssertionError|Traceback|Exception|ValueError|TypeError|KeyError|exit code [1-9]|CRITICAL_TOKEN|KPI_|CONSTRAINT_)",
    re.IGNORECASE,
)

_memo: OrderedDict[str, str | None] = OrderedDict()
_memo_bytes = 0
_memo_lock = threading.Lock()
_delta_memo: OrderedDict[tuple[str, str], str | None] = OrderedDict()
_delta_lock = threading.Lock()
_sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
_sessions_lock = threading.Lock()
_wire_index: OrderedDict[tuple[str, bytes], list[tuple[str, dict[str, Any]]]] = OrderedDict()
_wire_lock = threading.Lock()
_wire_miss_counts: dict[str, int] = {}
_blob_key_sha: OrderedDict[tuple[str, str], str] = OrderedDict()
_blob_key_lock = threading.Lock()
_MAX_BLOB_KEY_SHA = 4096
_prose_memo: OrderedDict[str, str] = OrderedDict()
_prose_memo_lock = threading.Lock()
_tool_sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
_tool_sessions_lock = threading.Lock()
_compact_prose_fn: Any = None
_select_tools_fn: Any = None
_optin_import_lock = threading.Lock()
_lock = _sessions_lock  # alias for module introspection; sessions use per-session st['_lock']


def _get_compact_prose_fn() -> Any:
    global _compact_prose_fn
    fn = _compact_prose_fn
    if fn is not None:
        return fn
    with _optin_import_lock:
        if _compact_prose_fn is None:
            from claude_quota_frontier.context_compactor import _compact_prose_text
            _compact_prose_fn = _compact_prose_text
        return _compact_prose_fn


def _get_select_tools_fn() -> Any:
    global _select_tools_fn
    fn = _select_tools_fn
    if fn is not None:
        return fn
    with _optin_import_lock:
        if _select_tools_fn is None:
            from claude_quota_frontier.tool_subspace import select_tools
            _select_tools_fn = select_tools
        return _select_tools_fn


def _compact_prose_cached(text: str) -> str:
    key = _sha(text)
    with _prose_memo_lock:
        hit = _prose_memo.get(key)
        if hit is not None:
            _prose_memo.move_to_end(key)
            return hit
    comp = _get_compact_prose_fn()(text, label='assistant', force_merkle=False)
    with _prose_memo_lock:
        _prose_memo[key] = comp
        _prose_memo.move_to_end(key)
        while len(_prose_memo) > MAX_PROSE_MEMO:
            _prose_memo.popitem(last=False)
    return comp


def _iter_assistant_prose_texts(msg: Any) -> list[str]:
    """Extract compressible assistant text strings (NEVER thinking blocks, NEVER tool_use)."""
    if not isinstance(msg, dict) or msg.get('role') != 'assistant':
        return []
    c = msg.get('content')
    if isinstance(c, str):
        return [c] if len(c) >= PROSE_MIN_CHARS else []
    if isinstance(c, list):
        out: list[str] = []
        for blk in c:
            if isinstance(blk, dict) and blk.get('type') == 'text':
                txt = blk.get('text')
                if isinstance(txt, str) and len(txt) >= PROSE_MIN_CHARS:
                    out.append(txt)
        return out
    return []


def _assistant_prose_savings_bytes(msg: Any) -> int:
    saved = 0
    for txt in _iter_assistant_prose_texts(msg):
        comp = _compact_prose_cached(txt)
        if len(comp) <= int(len(txt) * MAX_RATIO):
            saved += len(txt.encode('utf-8', 'surrogatepass')) - len(comp.encode('utf-8', 'surrogatepass'))
    return max(0, saved)


def _rewrite_assistant_prose_prefix(
    messages: list[Any],
    w: int,
) -> tuple[list[Any], int, int, int]:
    """Signature-safe stale assistant prose compaction ONLY on assistant `text` blocks in [0..w).

    Strictly preserves:
      * all thinking blocks (signed or unsigned — 100% Anthropic signature safe)
      * all tool_use blocks (IDs, names, inputs)
      * all user/system messages and is_error blocks
      * all messages >= w (recency window)
    """
    if w <= 0:
        return messages, 0, 0, 0
    out: list[Any] | None = None
    count = 0
    before_chars = 0
    after_chars = 0
    for i in range(min(w, len(messages))):
        m = messages[i]
        if not isinstance(m, dict) or m.get('role') != 'assistant':
            continue
        c = m.get('content')
        if isinstance(c, str) and len(c) >= PROSE_MIN_CHARS:
            comp = _compact_prose_cached(c)
            if len(comp) <= int(len(c) * MAX_RATIO):
                if out is None:
                    out = list(messages)
                out[i] = dict(m, content=comp)
                count += 1
                before_chars += len(c)
                after_chars += len(comp)
        elif isinstance(c, list):
            new_c: list[Any] | None = None
            for j, blk in enumerate(c):
                if not isinstance(blk, dict) or blk.get('type') != 'text':
                    continue
                txt = blk.get('text')
                if not isinstance(txt, str) or len(txt) < PROSE_MIN_CHARS:
                    continue
                comp = _compact_prose_cached(txt)
                if len(comp) <= int(len(txt) * MAX_RATIO):
                    if new_c is None:
                        new_c = list(c)
                    nb = dict(blk)
                    nb['text'] = comp
                    new_c[j] = nb
                    count += 1
                    before_chars += len(txt)
                    after_chars += len(comp)
            if new_c is not None:
                if out is None:
                    out = list(messages)
                out[i] = dict(m, content=new_c)
    return (messages if out is None else out), count, before_chars, after_chars


def _latest_user_prompt_and_history(messages: list[Any]) -> tuple[str, list[str]]:
    users: list[str] = []
    for m in messages:
        if not isinstance(m, dict) or m.get('role') != 'user':
            continue
        c = m.get('content')
        if isinstance(c, str):
            if c.strip():
                users.append(c)
        elif isinstance(c, list):
            t = ' '.join(
                b.get('text', '') for b in c
                if isinstance(b, dict) and b.get('type') == 'text' and isinstance(b.get('text'), str)
            )
            if t.strip():
                users.append(t)
    if not users:
        return '', []
    return users[-1], users[:-1][-6:]


def _used_tool_names(messages: list[Any]) -> set[str]:
    used: set[str] = set()
    for m in messages:
        if not isinstance(m, dict):
            continue
        c = m.get('content')
        if isinstance(c, list):
            for blk in c:
                if isinstance(blk, dict) and blk.get('type') == 'tool_use' and blk.get('name'):
                    used.add(str(blk['name']))
    return used


def _select_tool_names_ordered(tools: list[dict[str, Any]], messages: list[Any]) -> list[str]:
    prompt, hist = _latest_user_prompt_and_history(messages)
    used = _used_tool_names(messages)
    prompt_lower = prompt.lower()
    pinned: list[str] = []
    catalog: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict) or not t.get('name'):
            continue
        nm = str(t['name'])
        catalog.append({
            'name': nm,
            'description': t.get('description', ''),
            'server': nm.split('__')[1] if nm.startswith('mcp__') and '__' in nm[5:] else 'core',
            'input_schema': t.get('input_schema', {}),
        })
        if nm in CORE_CLAUDE_TOOLS or nm in used or (len(nm) >= 4 and nm.lower() in prompt_lower):
            pinned.append(nm)
    res = _get_select_tools_fn()(catalog, prompt, hist, pinned_core=pinned)
    raw_sel = res.get('selected_tools', [])
    sel_set = {p['name'] if isinstance(p, dict) else str(p) for p in raw_sel}
    sel_set.update(pinned)
    return [str(t['name']) for t in tools if isinstance(t, dict) and str(t.get('name', '')) in sel_set]


def _prune_tools_monotonic(
    body: dict[str, Any],
    messages: list[Any],
    now_s: float,
    blob_dir: str,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    """Cache-economics-gated cold-init + monotonic-union tool catalog pruning.

    Runs `select_tools` at cold_init / cold_free_rewrite (idle > TTL), then holds the
    forwarded `tools` list strictly frozen during warm turns unless a newly demanded tool
    is missing — in which case it monotonically appends the missing tool(s) without ever
    dropping previously kept tools (preventing warm KV-cache thrashing).
    """
    tools = body.get('tools')
    if not isinstance(tools, list) or len(tools) < TOOLS_MIN_CATALOG:
        return None, {}
    by_name: dict[str, dict[str, Any]] = {}
    all_names: list[str] = []
    for t in tools:
        if isinstance(t, dict) and t.get('name'):
            nm = str(t['name'])
            by_name[nm] = t
            all_names.append(nm)
    if len(all_names) < TOOLS_MIN_CATALOG:
        return None, {}

    ttl_s, _ = _detect_ttl_and_cw(body)
    fp = _session_fp(body, messages, blob_dir)
    cat_fp = hashlib.sha256('\0'.join(all_names).encode('utf-8', 'surrogatepass')).digest()[:16]
    with _tool_sessions_lock:
        ts_rec = _tool_sessions.get(fp)
        is_cold = (
            ts_rec is None
            or ts_rec.get('cat_fp') != cat_fp
            or (now_s - float(ts_rec.get('ts', 0.0))) > ttl_s
        )
        prev_frozen = list(ts_rec['frozen']) if (ts_rec is not None and not is_cold) else None

    if is_cold:
        frozen = _select_tool_names_ordered(tools, messages)
        mode = 'cold_prune'
    else:
        frozen = list(prev_frozen or [])
        demanded = _select_tool_names_ordered(tools, messages)
        cur_set = set(frozen)
        missing = [nm for nm in demanded if nm not in cur_set]
        if missing:
            frozen.extend(missing)
            mode = 'warm_append'
        else:
            mode = 'warm_frozen'

    with _tool_sessions_lock:
        _tool_sessions[fp] = {'frozen': frozen, 'cat_fp': cat_fp, 'ts': now_s}
        _tool_sessions.move_to_end(fp)
        while len(_tool_sessions) > MAX_SESSIONS:
            _tool_sessions.popitem(last=False)

    kept = [by_name[nm] for nm in frozen if nm in by_name]
    meta = {'tools_before': len(tools), 'tools_after': len(kept), 'tools_mode': mode}
    if len(kept) >= len(tools):
        return None, meta
    return kept, meta


class DiskBlobStore:
    """Lossless disk-backed store with collision-widening SHA-256 handles (16 -> 32 -> 64)."""

    def __init__(self, blob_dir: str) -> None:
        self.blob_dir = blob_dir
        self._seen: dict[str, str] = {}

    def put(self, text: str) -> str:
        digest = _sha(text)
        for width in HANDLE_WIDTHS:
            key = digest[:width]
            held = self._seen.get(key)
            if held == text:
                return key
            path = os.path.join(self.blob_dir, key + '.txt')
            if held is None:
                if os.path.exists(path):
                    ck = (self.blob_dir, key)
                    with _blob_key_lock:
                        cached_sha = _blob_key_sha.get(ck)
                        if cached_sha == digest:
                            _blob_key_sha.move_to_end(ck)
                    if cached_sha == digest:
                        self._seen[key] = text
                        return key
                    try:
                        with open(path, 'r', encoding='utf-8', errors='surrogatepass') as f:
                            existing = f.read()
                        if existing == text:
                            with _blob_key_lock:
                                _blob_key_sha[ck] = digest
                                _blob_key_sha.move_to_end(ck)
                                while len(_blob_key_sha) > _MAX_BLOB_KEY_SHA:
                                    _blob_key_sha.popitem(last=False)
                            self._seen[key] = text
                            return key
                        continue  # prefix collision on disk -> widen handle
                    except OSError:
                        pass
                if self.blob_dir not in _known_blob_dirs:
                    os.makedirs(self.blob_dir, mode=0o700, exist_ok=True)
                    _known_blob_dirs.add(self.blob_dir)
                tmp = f'{path}.{os.getpid()}.{threading.get_ident()}.tmp'
                try:
                    with open(tmp, 'w', encoding='utf-8', errors='surrogatepass') as f:
                        f.write(text)
                except FileNotFoundError:
                    os.makedirs(self.blob_dir, mode=0o700, exist_ok=True)
                    with open(tmp, 'w', encoding='utf-8', errors='surrogatepass') as f:
                        f.write(text)
                os.chmod(tmp, 0o600)
                os.replace(tmp, path)
                ck = (self.blob_dir, key)
                with _blob_key_lock:
                    _blob_key_sha[ck] = digest
                    _blob_key_sha.move_to_end(ck)
                    while len(_blob_key_sha) > _MAX_BLOB_KEY_SHA:
                        _blob_key_sha.popitem(last=False)
                self._seen[key] = text
                return key
        raise ValueError("SHA-256 collision")  # pragma: no cover

    def path_for(self, handle: str) -> str:
        key = handle.replace("blob:", "").strip()
        return os.path.join(self.blob_dir, key + '.txt')


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()


def _blob_path(blob_dir: str, sha: str) -> str:
    return os.path.join(blob_dir, sha[:32] + '.txt')


_GC_INTERVAL_S = 3600.0
_gc_last_ts: dict[str, float] = {}
_gc_lock = threading.Lock()
_known_blob_dirs: set[str] = set()


def prune_stale_blobs(
    blob_dir: str,
    *,
    now_s: float | None = None,
    max_age_s: float = 7.0 * 86400.0,
    max_bytes: int = 256 * 1024 * 1024,
    active_protect_s: float = 6.0 * 3600.0,
) -> dict[str, int]:
    """Bounded active-safe GC for state/blobs (never deletes recent or active-session blobs)."""
    now = time.time() if now_s is None else float(now_s)
    protected: set[str] = set()
    with _sessions_lock:
        for st in _sessions.values():
            w_rec = st.get("wire")
            if isinstance(w_rec, dict) and isinstance(w_rec.get("sentinel"), str):
                protected.add(w_rec["sentinel"])
            rc = st.get("rew_cache")
            if isinstance(rc, dict) and isinstance(rc.get("sentinel"), str):
                protected.add(rc["sentinel"])
    removed = 0
    freed = 0
    kept_entries: list[tuple[float, int, str]] = []
    total_bytes = 0
    try:
        with os.scandir(blob_dir) as it:
            for ent in it:
                if not ent.is_file(follow_symlinks=False):
                    continue
                if not (ent.name.endswith(".txt") or ent.name.endswith(".tmp")):
                    continue
                try:
                    st_f = ent.stat(follow_symlinks=False)
                except OSError:
                    continue
                age = now - st_f.st_mtime
                if ent.name.endswith(".tmp"):
                    if age > 300.0:
                        try:
                            os.unlink(ent.path)
                            removed += 1
                            freed += st_f.st_size
                        except OSError:
                            pass
                    continue
                if ent.path in protected or age < active_protect_s:
                    total_bytes += st_f.st_size
                    continue
                if age > max_age_s:
                    try:
                        os.unlink(ent.path)
                        removed += 1
                        freed += st_f.st_size
                    except OSError:
                        pass
                else:
                    total_bytes += st_f.st_size
                    kept_entries.append((st_f.st_mtime, st_f.st_size, ent.path))
    except OSError:
        return {"removed": 0, "freed_bytes": 0}

    if total_bytes > max_bytes and kept_entries:
        kept_entries.sort(key=lambda x: x[0])  # oldest first
        for _, sz, path in kept_entries:
            if total_bytes <= max_bytes:
                break
            try:
                os.unlink(path)
                total_bytes -= sz
                removed += 1
                freed += sz
            except OSError:
                pass
    return {"removed": removed, "freed_bytes": freed}


def _maybe_schedule_blob_gc(blob_dir: str) -> None:
    now = time.time()
    with _gc_lock:
        if now - _gc_last_ts.get(blob_dir, 0.0) < _GC_INTERVAL_S:
            return
        _gc_last_ts[blob_dir] = now
    threading.Thread(target=prune_stale_blobs, args=(blob_dir,), daemon=True).start()


def _store(blob_dir: str, sha: str, text: str) -> str:
    path = _blob_path(blob_dir, sha)
    if not os.path.exists(path):
        if blob_dir not in _known_blob_dirs:
            os.makedirs(blob_dir, mode=0o700, exist_ok=True)
            _known_blob_dirs.add(blob_dir)
        tmp = f'{path}.{os.getpid()}.{threading.get_ident()}.tmp'
        try:
            with open(tmp, 'w', encoding='utf-8', errors='surrogatepass') as f:
                f.write(text)
        except FileNotFoundError:
            os.makedirs(blob_dir, mode=0o700, exist_ok=True)
            with open(tmp, 'w', encoding='utf-8', errors='surrogatepass') as f:
                f.write(text)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        _maybe_schedule_blob_gc(blob_dir)
    return path


def watermark(n: int) -> int:
    return max(0, (n - KEEP) // STEP * STEP)


def _tier2_target(w: int) -> int:
    return max(0, w - TIER2_LAG)


def _shape_fold_text(text: str) -> str:
    """structure-preserving shape-run folding: collapses >=4 consecutive
    same-template non-salient lines into first/last + count while keeping errors/needles verbatim."""
    if _FAST_SCAN_LIB is not None and len(text) >= 128:
        raw_b = text.encode("utf-8", "surrogatepass")
        max_runs = max(64, (raw_b.count(b"\n") + 1) // 4 + 2)
        runs_buf = (ctypes.c_int32 * (max_runs * 2))()
        n_lines_out = ctypes.c_size_t(0)
        n_runs = _FAST_SCAN_LIB.find_shape_runs(raw_b, len(raw_b), runs_buf, max_runs, ctypes.byref(n_lines_out))
        if n_runs >= 0:
            if n_runs == 0:
                return text
            lines = text.splitlines()
            if len(lines) == n_lines_out.value:
                out_c: list[str] = []
                prev = 0
                for r in range(n_runs):
                    st_i = runs_buf[r * 2]
                    en_i = runs_buf[r * 2 + 1]
                    if st_i > prev:
                        out_c.extend(lines[prev:st_i])
                    out_c.append(lines[st_i])
                    out_c.append(f"  ... {en_i - st_i - 2} similar lines L{st_i + 2}-L{en_i - 1} ...")
                    out_c.append(lines[en_i - 1])
                    prev = en_i
                if prev < len(lines):
                    out_c.extend(lines[prev:])
                return "\n".join(out_c)
    lines = text.splitlines()
    n = len(lines)
    if n < 8:
        return text
    joined = "\n".join(lines)
    shaped = _REPEAT_RE.sub(r"\1*", _WS_RE.sub(" ", _DIGITS_RE.sub("#", joined))).split("\n")
    if len(shaped) != n:
        shaped = [_REPEAT_RE.sub(r"\1*", _WS_RE.sub(" ", _DIGITS_RE.sub("#", ln))) for ln in lines]
    shapes: list[str | None] = [
        None if _SALIENT_RE.search(ln) else sh.strip()
        for ln, sh in zip(lines, shaped)
    ]
    out: list[str] = []
    i = 0
    while i < n:
        sh = shapes[i]
        j = i + 1
        if sh is not None:
            while j < n and shapes[j] == sh:
                j += 1
        if j - i >= 4:
            out.append(lines[i])
            out.append(f"  ... {j - i - 2} similar lines L{i + 2}-L{j - 1} ...")
            out.append(lines[j - 1])
        else:
            out.extend(lines[i:j])
        i = j
    return "\n".join(out)


def _json_val_type(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "num"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        return f"list[{len(v)}]"
    if isinstance(v, dict):
        return f"dict[{len(v)}]"
    return type(v).__name__


_BENIGN_JSON_ERR_RE = re.compile(
    r'"(?:error|errors|err|failed|failures|warnings?|exception|fatal)"\s*:\s*(?:null|false|0|""|\[\]|\{\})',
    re.IGNORECASE,
)


def _has_real_salient(s: str) -> bool:
    """True if s contains a genuine salient error/failure signal (ignoring benign `"error":null/0/false/""`)."""
    if not _SALIENT_RE.search(s):
        return False
    if '":' in s or '": ' in s:
        cleaned = _BENIGN_JSON_ERR_RE.sub("", s)
        return bool(_SALIENT_RE.search(cleaned))
    return True


def _fold_json_list(arr: list[Any], *, max_salient: int = 8) -> str | None:
    n = len(arr)
    if n < 5:
        return None
    parts: list[str] = []
    if all(isinstance(x, dict) for x in arr[:min(n, 20)]):
        schema: dict[str, str] = {}
        for item in arr[:min(n, 20)]:
            if isinstance(item, dict):
                for k, v in item.items():
                    if k not in schema:
                        schema[str(k)] = _json_val_type(v)
        schema_str = ", ".join(f"{k}:{t}" for k, t in list(schema.items())[:24])
        parts.append(f"array[{n}] schema=" + "{" + schema_str + "}")
    else:
        parts.append(f"array[{n}]")
    # Preserve first 2, last 2, and every salient item in the middle verbatim
    keep_idxs: list[int] = [0, 1]
    salient_kept = 0
    for idx in range(2, n - 2):
        s_item = json.dumps(arr[idx], ensure_ascii=False, separators=(",", ":"))
        if _has_real_salient(s_item):
            keep_idxs.append(idx)
            salient_kept += 1
            if salient_kept >= max_salient:
                break
    keep_idxs.extend([n - 2, n - 1])
    prev = -1
    for idx in keep_idxs:
        if prev >= 0 and idx > prev + 1:
            parts.append(f"  ... ({idx - prev - 1} items [{prev + 1}..{idx - 1}] omitted) ...")
        s_item = json.dumps(arr[idx], ensure_ascii=False, separators=(",", ":"))
        if len(s_item) > 320 and not _has_real_salient(s_item):
            s_item = s_item[:317] + "..."
        parts.append(f"[{idx}] {s_item}")
        prev = idx
    return "\n".join(parts)


_PSQL_SEP_RE = re.compile(r"^\s*-+\+(?:-+\+)*-+\s*$")
_MD_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_PSQL_FOOTER_RE = re.compile(r"^\(\d+\s+rows?\)\s*$")
_CSV_HDR_CELL_RE = re.compile(r"^[A-Za-z0-9_.\-/ ]{1,48}$")
_GREP_LINE_RE = re.compile(r"^([^\s:][^\n:]*?/[^\s:]+|[^\s:]+?\.[A-Za-z0-9_]{1,8}):(\d+)(?::\d+)?:(.*)$")
_PATH_LINE_RE = re.compile(r"^(?:[A-Za-z0-9_.@~-]+/)+[A-Za-z0-9_.@+-]+$")
_HTML_NOISE_TAGS = (
    ("style", re.compile(r"<style\b[^>]*>.*?</style>", re.IGNORECASE | re.DOTALL)),
    ("script", re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)),
    ("svg", re.compile(r"<svg\b[^>]*>.*?</svg>", re.IGNORECASE | re.DOTALL)),
    ("comment", re.compile(r"<!--.*?-->", re.DOTALL)),
)
_HTML_TITLE_RE = re.compile(r"<title\b[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_HTML_HEADING_RE = re.compile(r"<h([12])\b[^>]*>(.*?)</h\1>", re.IGNORECASE | re.DOTALL)
_HTML_BLOCK_BREAK_RE = re.compile(r"</?(?:p|div|li|tr|h[1-6]|section|article|main|header|footer|br|hr)\b[^>]*>", re.IGNORECASE)
_HTML_ANY_TAG_RE = re.compile(r"<[^>]+>")
_XML_ROOT_RE = re.compile(r"<([A-Za-z_][A-Za-z0-9_.:-]*)\b")
_XML_ITEM_RE = re.compile(r"<(url|sitemap|item|entry|record|row)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)


def _structural_markup_fold(text: str, *, max_salient: int = 8) -> str | None:
    """Structural HTML/DOM & XML/Sitemap/RSS folder (strips CSS/JS/SVG bloat, keeps headings + salient)."""
    s = text.lstrip()
    if len(s) < 1200 or s[0] != "<":
        return None
    head_low = s[:64].lower()

    # 1. XML / Sitemap / RSS / Atom feeds
    if head_low.startswith(("<?xml", "<urlset", "<sitemapindex", "<rss", "<feed")):
        body_no_decl = re.sub(r"<\?xml[^>]*\?>", "", s, count=1, flags=re.IGNORECASE).lstrip()
        rm = _XML_ROOT_RE.match(body_no_decl)
        root_tag = rm.group(1) if rm else "xml"
        items = [m.group(0).strip() for m in _XML_ITEM_RE.finditer(s)]
        if len(items) >= 6:
            tag_m = _XML_ROOT_RE.match(items[0])
            child_tag = tag_m.group(1) if tag_m else "item"
            parts = [f"xml[<{root_tag}>, {len(items)} <{child_tag}> entries]:"]
            keep = [0, 1]
            sal = 0
            for idx in range(2, len(items) - 2):
                if _has_real_salient(items[idx]):
                    keep.append(idx)
                    sal += 1
                    if sal >= max_salient:
                        break
            keep.extend([len(items) - 2, len(items) - 1])
            prev = -1
            emitted_blob = []
            for idx in keep:
                if prev >= 0 and idx > prev + 1:
                    parts.append(f"  ... ({idx - prev - 1} <{child_tag}> entries omitted) ...")
                entry = _WS_RE.sub(" ", items[idx].replace("\n", " "))
                parts.append(f"[{idx}] {entry[:240]}" + ("..." if len(entry) > 240 else ""))
                emitted_blob.append(items[idx])
                prev = idx
            emitted_joined = "\n".join(emitted_blob)
            for am in re.finditer(r"<(?:error|fault|warning|exception|failure)\b[^>]*>.*?</(?:error|fault|warning|exception|failure)>", s, re.IGNORECASE | re.DOTALL):
                frag = _WS_RE.sub(" ", am.group(0).replace("\n", " ")).strip()
                if frag and frag not in emitted_joined:
                    parts.append(f"[alert] {frag[:240]}")
                    emitted_joined += "\n" + frag
                    sal += 1
                    if sal >= max_salient + 4:
                        break
            return "\n".join(parts)
        return None

    # 2. HTML / DOM documents
    if not head_low.startswith(("<!doctype html", "<html", "<head", "<body", "<main", "<div", "<section", "<article")):
        return None
    if s.count("<") < 10:
        return None

    stripped_stats: list[str] = []
    cleaned = s
    for tname, pat in _HTML_NOISE_TAGS:
        before_len = len(cleaned)
        cleaned = pat.sub("", cleaned)
        diff = before_len - len(cleaned)
        if diff > 0:
            stripped_stats.append(f"{tname}={diff}B")

    title_m = _HTML_TITLE_RE.search(cleaned)
    title = _WS_RE.sub(" ", _HTML_ANY_TAG_RE.sub("", title_m.group(1))).strip()[:140] if title_m else ""
    headings: list[str] = []
    for hm in _HTML_HEADING_RE.finditer(cleaned):
        ht = _WS_RE.sub(" ", _HTML_ANY_TAG_RE.sub("", hm.group(2))).strip()[:120]
        if ht and ht not in headings:
            headings.append(f"h{hm.group(1)}: {ht}")
        if len(headings) >= 6:
            break

    # Extract visible text chunks across block boundaries
    text_blob = _HTML_ANY_TAG_RE.sub(" ", _HTML_BLOCK_BREAK_RE.sub("\n", cleaned))
    vis_lines = [_WS_RE.sub(" ", ln).strip() for ln in text_blob.splitlines()]
    vis_lines = [ln for ln in vis_lines if ln and ln != title]
    if not vis_lines and not title and not headings:
        return None

    parts = [
        f"html[{len(text)}B" + (f", stripped: {' '.join(stripped_stats)}" if stripped_stats else "") + f", {len(vis_lines)} text blocks]:"
    ]
    if title:
        parts.append(f"title: {title}")
    if headings:
        parts.extend(headings)
    salient: list[str] = []
    for ln in vis_lines:
        if _has_real_salient(ln) and ln not in salient:
            salient.append(ln[:220])
            if len(salient) >= max_salient:
                break
    if salient:
        parts.append("salient:")
        parts.extend(f"  {sl}" for sl in salient)
    head_vis = [ln[:160] for ln in vis_lines[:4] if ln[:220] not in salient]
    tail_vis = [ln[:160] for ln in vis_lines[-3:] if len(vis_lines) > 7 and ln[:220] not in salient]
    if head_vis:
        parts.append("text_head:")
        parts.extend(f"  {ln}" for ln in head_vis)
    if len(vis_lines) > 7:
        parts.append(f"  ... ({len(vis_lines) - 7} text blocks omitted) ...")
    if tail_vis:
        parts.append("text_tail:")
        parts.extend(f"  {ln}" for ln in tail_vis)
    return "\n".join(parts)


def _common_dir_prefix(paths: list[str]) -> str:
    if len(paths) < 2:
        return ""
    pref = os.path.commonprefix(paths)
    slash = pref.rfind("/")
    return pref[: slash + 1] if slash >= 0 else ""


def _structural_grep_or_path_fold(text: str, *, max_salient: int = 12) -> str | None:
    """Path-prefix-factored brace grouping for grep/rg/linter floods & find/git ls-files trees."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    n = len(lines)
    if n < 15:
        return None

    # 1. grep / rg / compiler file:line: match flood
    sample_idxs = [(k * n) // 12 for k in range(12)]
    if sum(1 for i in sample_idxs if _GREP_LINE_RE.match(lines[i])) >= 10:
        by_file: dict[str, list[str]] = {}
        salient: list[str] = []
        matched = 0
        for ln in lines:
            m = _GREP_LINE_RE.match(ln)
            if not m:
                continue
            matched += 1
            fp, lno, rest = m.group(1), m.group(2), m.group(3)
            by_file.setdefault(fp, []).append(lno)
            if len(salient) < max_salient and _has_real_salient(rest):
                salient.append(f"{fp}:{lno}:{rest.strip()[:140]}")
        if matched >= int(n * 0.8) and len(by_file) >= 3:
            all_paths = list(by_file.keys())
            root = _common_dir_prefix(all_paths)
            rlen = len(root)
            by_dir: dict[str, list[str]] = {}
            for fp, lnos in by_file.items():
                rel = fp[rlen:]
                slash = rel.rfind("/")
                dkey = rel[: slash + 1] if slash >= 0 else ""
                fname = rel[slash + 1 :] if slash >= 0 else rel
                lstr = ",".join(lnos[:6]) + (f"+{len(lnos) - 6}" if len(lnos) > 6 else "")
                by_dir.setdefault(dkey, []).append(f"{fname}@{lstr}")
            parts = [f"grep[{matched} matches, {len(by_file)} files" + (f", root={root}]" if root else "]")]
            if salient:
                parts.append("salient:")
                for sl in salient:
                    parts.append("  " + (sl[rlen:] if root and sl.startswith(root) else sl))
            for dkey, items in by_dir.items():
                if len(items) == 1:
                    parts.append(f"{dkey}{items[0]}")
                else:
                    parts.append(dkey + "{" + ",".join(items) + "}")
            return "\n".join(parts)

    # 2. find / git ls-files clean path listing (>= 20 paths)
    if n >= 20 and sum(1 for i in sample_idxs if _PATH_LINE_RE.match(lines[i])) >= 10:
        valid = [ln for ln in lines if _PATH_LINE_RE.match(ln)]
        if len(valid) >= int(n * 0.85):
            root = _common_dir_prefix(valid)
            rlen = len(root)
            by_dir_p: dict[str, list[str]] = {}
            for fp in valid:
                rel = fp[rlen:]
                slash = rel.rfind("/")
                dkey = rel[: slash + 1] if slash >= 0 else ""
                fname = rel[slash + 1 :] if slash >= 0 else rel
                by_dir_p.setdefault(dkey, []).append(fname)
            if len(by_dir_p) < len(valid):
                parts = [f"files[{len(valid)} paths, {len(by_dir_p)} dirs" + (f", root={root}]" if root else "]")]
                for dkey, fnames in by_dir_p.items():
                    if len(fnames) == 1:
                        parts.append(f"{dkey}{fnames[0]}")
                    else:
                        parts.append(dkey + "{" + ",".join(fnames) + "}")
                return "\n".join(parts)
    return None


def _structural_ndjson_fold(text: str, *, max_salient: int = 12) -> str | None:
    """Fast O(N) structural summarizer for NDJSON / JSONL logs & exports.

    Infers union schema from the first 20 objects without parsing the full file, keeping
    exact row count, first 2 + last 2 rows, and 100% of salient or malformed rows verbatim.
    """
    raw_lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    n = len(raw_lines)
    if n < 10:
        return None
    schema: dict[str, str] = {}
    parsed_head = 0
    for idx in range(min(n, 20)):
        ln = raw_lines[idx].lstrip()
        if not ln.startswith("{") or not ln.endswith("}"):
            if idx < 5:
                return None
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            if idx < 5:
                return None
            continue
        if not isinstance(obj, dict):
            if idx < 5:
                return None
            continue
        parsed_head += 1
        for k, v in obj.items():
            if k not in schema:
                schema[str(k)] = _json_val_type(v)
    if parsed_head < 5 or not schema:
        return None

    schema_str = ", ".join(f"{k}:{t}" for k, t in list(schema.items())[:24])
    parts: list[str] = [f"ndjson[{n}] schema=" + "{" + schema_str + "}"]
    keep_idxs: list[int] = [0, 1]
    salient_kept = 0
    for idx in range(2, n - 2):
        ln = raw_lines[idx]
        if _has_real_salient(ln) or not ln.lstrip().startswith("{"):
            keep_idxs.append(idx)
            salient_kept += 1
            if salient_kept >= max_salient:
                break
    keep_idxs.extend([n - 2, n - 1])
    prev = -1
    for idx in keep_idxs:
        if prev >= 0 and idx > prev + 1:
            parts.append(f"  ... ({idx - prev - 1} records [L{prev + 2}..L{idx}] omitted) ...")
        ln = raw_lines[idx]
        if len(ln) > 360 and not _has_real_salient(ln):
            ln = ln[:357] + "..."
        parts.append(f"[L{idx + 1}] {ln}")
        prev = idx
    return "\n".join(parts)


def _structural_table_fold(text: str, *, max_salient: int = 12) -> str | None:
    """Lossless-recall structural folder for psql ASCII, Markdown, and CSV/TSV tables."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    n = len(lines)
    if n < 12:
        return None
    kind = ""
    header_end = 0
    data_end = n
    ncols = 0
    l0, l1 = lines[0], lines[1]

    if "|" in l0 and _PSQL_SEP_RE.match(l1):
        ncols = l0.count("|") + 1
        if ncols >= 2:
            if _PSQL_FOOTER_RE.match(lines[-1]):
                data_end = n - 1
            if data_end - 2 >= 8:
                sample_idxs = [2 + (k * (data_end - 2)) // 10 for k in range(10)]
                if sum(1 for i in sample_idxs if lines[i].count("|") + 1 == ncols) >= 8:
                    kind = "psql"
                    header_end = 2
    elif l0.lstrip().startswith("|") and l0.count("|") >= 2 and _MD_SEP_RE.match(l1):
        ncols = max(2, len([c for c in l0.strip().strip("|").split("|")]))
        sample_idxs = [2 + (k * (n - 2)) // 10 for k in range(10)]
        if sum(1 for i in sample_idxs if lines[i].lstrip().startswith("|")) >= 8:
            kind = "markdown"
            header_end = 2
    elif not l0.lstrip().startswith(("{", "[", "#", "/", "<")) and ";" not in l0:
        for delim, kname in (("\t", "tsv"), (",", "csv")):
            dc = l0.count(delim)
            if dc >= 2:
                cells = [c.strip().strip('"') for c in l0.split(delim)]
                if len(cells) == dc + 1 and all(c and _CSV_HDR_CELL_RE.match(c) for c in cells):
                    sample_idxs = [1 + (k * (n - 1)) // 10 for k in range(10)]
                    if sum(1 for i in sample_idxs if lines[i].count(delim) == dc) >= 8:
                        kind = kname
                        header_end = 1
                        ncols = dc + 1
                        break
    if not kind:
        return None

    n_rows = data_end - header_end
    if n_rows < 8:
        return None
    parts: list[str] = [f"table[{kind}, {n_rows} rows, {ncols} cols]:"]
    parts.extend(lines[:header_end])
    keep_idxs: list[int] = [header_end, header_end + 1]
    salient_kept = 0
    for idx in range(header_end + 2, data_end - 2):
        if _SALIENT_RE.search(lines[idx]):
            keep_idxs.append(idx)
            salient_kept += 1
            if salient_kept >= max_salient:
                break
    keep_idxs.extend([data_end - 2, data_end - 1])
    prev = header_end - 1
    for idx in keep_idxs:
        if idx > prev + 1:
            parts.append(f"  ... ({idx - prev - 1} rows omitted) ...")
        ln = lines[idx]
        if idx >= header_end + 2 and idx < data_end - 2:
            parts.append(f"L{idx + 1}: {ln}")
        else:
            parts.append(ln)
        prev = idx
    if data_end < n:
        parts.append(lines[-1])
    return "\n".join(parts)


def _structural_json_fold(text: str) -> str | None:
    """Lossless structural summarizer for JSON arrays/envelopes and NDJSON/JSONL.

    Preserves scalar metadata, exact item counts, schema types, first/last items, and 100%
    of salient error/warning/critical items while cutting 85-95% of repetitive JSON bytes.
    """
    s = text.lstrip()
    if not s or s[0] not in "{[":
        return None
    try:
        data = json.loads(s)
    except Exception:
        if s[0] == "{":
            return _structural_ndjson_fold(text)
        return None
    if isinstance(data, list):
        return _fold_json_list(data)
    if isinstance(data, dict):
        out: list[str] = [f"json_object ({len(data)} keys):"]
        folded_any = False
        salient_lines = 0
        for idx, (k, v) in enumerate(data.items()):
            if isinstance(v, list) and len(v) >= 5:
                fl = _fold_json_list(v)
                if fl is not None:
                    out.append(f"{k}: {fl}")
                    folded_any = True
                    continue
            sv = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
            is_sal = bool(_SALIENT_RE.search(f"{k}:{sv}"))
            if is_sal and salient_lines < 12:
                out.append(f"{k}: {sv[:360]}")
                salient_lines += 1
            elif len(data) <= 24 or idx < 4 or idx >= len(data) - 2:
                out.append(f"{k}: {sv[:220]}" + ("..." if len(sv) > 220 else ""))
        if not folded_any and len(data) >= 25:
            out.append(f"... ({len(data) - 6} middle keys omitted) ...")
            folded_any = True
        return "\n".join(out) if folded_any else None
    return None


def _periodic_block_fold(text: str, max_period: int = 8) -> str | None:
    """Generalizes (period-1) to multi-line repeating blocks (period P=2..8)."""
    lines = text.splitlines()
    n = len(lines)
    if n < 16:
        return None
    joined = "\n".join(lines)
    shaped = _REPEAT_RE.sub(r"\1*", _WS_RE.sub(" ", _DIGITS_RE.sub("#", joined))).split("\n")
    if len(shaped) != n:
        return None
    shapes: list[str | None] = [
        None if _SALIENT_RE.search(ln) else sh.strip()
        for ln, sh in zip(lines, shaped)
    ]
    out: list[str] = []
    i = 0
    folded_any = False
    while i < n:
        matched_p = 0
        matched_blocks = 0
        for p in range(2, max_period + 1):
            if i + p * 4 > n:
                break
            pat = shapes[i : i + p]
            if any(x is None for x in pat):
                continue
            blocks = 1
            pos = i + p
            while pos + p <= n and shapes[pos : pos + p] == pat:
                blocks += 1
                pos += p
            if blocks >= 4:
                matched_p = p
                matched_blocks = blocks
                break
        if matched_p:
            folded_any = True
            end = i + matched_p * matched_blocks
            out.extend(lines[i : i + matched_p])
            out.append(
                f"  ... ({matched_blocks - 2} similar {matched_p}-line blocks L{i + matched_p + 1}-L{end - matched_p}) ..."
            )
            out.extend(lines[end - matched_p : end])
            i = end
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out) if folded_any else None


def _tier2_stub(text: str, sha: str, blob_dir: str) -> str | None:
    """thin archive stub (2 head / 2 tail + all salient lines + disk path)."""
    lines = text.splitlines()
    n = len(lines)
    if n <= 20:
        # Huge minified JSON or HTML (1..20 lines) still archives cleanly via structural fold
        if len(text) >= MIN_CHARS:
            jf = _structural_json_fold(text) or _structural_markup_fold(text)
            if jf is not None:
                path = _blob_path(blob_dir, sha)
                cand_j = f"[cq-shadow: archived structured tool output; full original at {path}]\n{jf}"
                if len(cand_j) <= MAX_RATIO * len(text):
                    _store(blob_dir, sha, text)
                    return cand_j
        return None
    nh, nt = T2_HEAD, T2_TAIL
    end = n - nt
    salient: list[str] = []
    seen: set[str] = set()
    used_c = False
    if _FAST_SCAN_LIB is not None and end > nh:
        raw_b = text.encode("utf-8", "surrogatepass")
        if b"\r" not in raw_b and raw_b.count(b"\n") + (0 if raw_b.endswith(b"\n") else 1) == n:
            flags = (ctypes.c_char * n)()
            hits = _FAST_SCAN_LIB.scan_salient_lines(raw_b, len(raw_b), flags, n)
            if hits >= 0:
                used_c = True
                if hits > 0:
                    fb = memoryview(flags).cast("B")
                    for idx in range(nh, end):
                        if fb[idx]:
                            ln = lines[idx]
                            if ln not in seen:
                                seen.add(ln)
                                salient.append(f"L{idx + 1}: {ln}")
    if not used_c:
        for idx in range(nh, end):
            ln = lines[idx]
            if _SALIENT_RE.search(ln) and ln not in seen:
                seen.add(ln)
                salient.append(f"L{idx + 1}: {ln}")
    path = _blob_path(blob_dir, sha)
    cand = (
        f"[cq-shadow: archived tool output; full original at {path}]\n"
        + "\n".join(lines[:nh])
        + f"\n... ({end - nh} lines omitted) ...\n"
        + ("\n".join(salient) + "\n" if salient else "")
        + "\n".join(lines[end:])
    )
    if len(cand) <= MAX_RATIO * len(text):
        _store(blob_dir, sha, text)
        return cand
    return None


def _compress(text: str, sha: str, blob_dir: str, tier: int = 1) -> str:
    global _memo_bytes
    mkey = sha if tier == 1 else f"{sha}:t2"
    hit_found = False
    hit: str | None = None
    with _memo_lock:
        if mkey in _memo:
            hit = _memo[mkey]
            _memo.move_to_end(mkey)
            hit_found = True
    if hit_found:
        if hit is None:
            return text
        # Ensure blob exists in this blob_dir (memo can outlive tempdir in tests); runs lock-free
        if _blob_path(blob_dir, sha) in hit:
            _store(blob_dir, sha, text)
            return hit
    out: str | None = None
    if tier == 2:
        out = _tier2_stub(text, sha, blob_dir)
    if out is None:
        sf = (
            _structural_json_fold(text)
            or _structural_markup_fold(text)
            or _structural_table_fold(text)
            or _structural_grep_or_path_fold(text)
        )
        if sf is not None:
            cand_s = f'[cq-shadow: older tool output shortened; full original at {_blob_path(blob_dir, sha)}]\n{sf}'
            if len(cand_s) <= MAX_RATIO * len(text):
                _store(blob_dir, sha, text)
                out = cand_s
    if out is None:
        body = compress_tool_output('auto', text)['compressed_text']
        folded = _shape_fold_text(text)
        if len(folded) < len(body):
            body = folded
        if len(body) > int(0.45 * len(text)):
            pf = _periodic_block_fold(text)
            if pf is not None and len(pf) < len(body):
                body = pf
        cand = f'[cq-shadow: older tool output shortened; full original at {_blob_path(blob_dir, sha)}]\n{body}'
        if len(cand) <= MAX_RATIO * len(text):
            _store(blob_dir, sha, text)
            out = cand
    with _memo_lock:
        if not _memo:
            _memo_bytes = 0
        if mkey in _memo:
            old = _memo.pop(mkey)
            if old is not None:
                _memo_bytes -= len(old)
        entry_bytes = len(out) if out is not None else 0
        if entry_bytes <= MAX_MEMO_BYTES:
            _memo[mkey] = out
            _memo_bytes += entry_bytes
            while _memo and (len(_memo) > MAX_MEMO_ENTRIES or _memo_bytes > MAX_MEMO_BYTES):
                _, evicted = _memo.popitem(last=False)
                if evicted is not None:
                    _memo_bytes -= len(evicted)
    return text if out is None else out


def _shrink(text: str, seen: set[str], blob_dir: str, st: dict[str, int], tier: int = 1) -> str:
    if len(text) < MIN_CHARS:
        return text
    if text.startswith(_INGRESS_HEADERS) or text.startswith("[=") or text.startswith("[~"):
        return text
    sha = _sha(text)
    if sha in seen:
        st['dups'] += 1
        return f'[cq-shadow: identical to an earlier tool result; full original at {_store(blob_dir, sha, text)}]'
    seen.add(sha)
    out = _compress(text, sha, blob_dir, tier=tier)
    if out is not text:
        st['compressed'] += 1
    return out


def _rewrite_block(blk: dict[str, Any], seen: set[str], blob_dir: str, st: dict[str, int], tier: int = 1) -> dict[str, Any] | None:
    c = blk.get('content')
    if isinstance(c, str):
        nc = _shrink(c, seen, blob_dir, st, tier=tier)
        return None if nc is c else dict(blk, content=nc)
    if isinstance(c, list):
        subs = list(c)
        changed = False
        for k, sub in enumerate(c):
            if isinstance(sub, dict) and sub.get('type') == 'text' and isinstance(sub.get('text'), str):
                nt = _shrink(sub['text'], seen, blob_dir, st, tier=tier)
                if nt is not sub['text']:
                    subs[k] = dict(sub, text=nt)
                    changed = True
        return dict(blk, content=subs) if changed else None
    return None


def _tool_text_blocks(msg: Any) -> list[tuple[int, dict[str, Any]]]:
    if not isinstance(msg, dict) or msg.get('role') != 'user':
        return []
    content = msg.get('content')
    if not isinstance(content, list):
        return []
    return [
        (i, blk) for i, blk in enumerate(content, 1)
        if isinstance(blk, dict)
        and blk.get('type') == 'tool_result'
        and blk.get('is_error') is not True
        and isinstance(blk.get('content'), str)
    ]


def _iter_tool_text_slots(msg: Any) -> list[tuple[int, int, int, str]]:
    """Yield (block_num, blk_idx, sub_idx, text) across BOTH str and list[text] tool_results.

    Never touches is_error=True blocks or non-text sub-blocks (e.g. image blocks).
    `sub_idx == -1` denotes `blk['content']` is a `str`; `sub_idx >= 0` denotes `blk['content'][sub_idx]['text']`.
    """
    if not isinstance(msg, dict) or msg.get('role') != 'user':
        return []
    content = msg.get('content')
    if not isinstance(content, list):
        return []
    slots: list[tuple[int, int, int, str]] = []
    for blk_idx, blk in enumerate(content):
        if not isinstance(blk, dict) or blk.get('type') != 'tool_result' or blk.get('is_error') is True:
            continue
        c = blk.get('content')
        if isinstance(c, str):
            slots.append((blk_idx + 1, blk_idx, -1, c))
        elif isinstance(c, list):
            for sub_idx, sub in enumerate(c):
                if isinstance(sub, dict) and sub.get('type') == 'text' and isinstance(sub.get('text'), str):
                    slots.append((blk_idx + 1, blk_idx, sub_idx, sub['text']))
    return slots


def _eligible_chars(msg: Any) -> int:
    if not isinstance(msg, dict) or msg.get('role') != 'user' or not isinstance(msg.get('content'), list):
        return 0
    total = 0
    for blk in msg['content']:
        if not isinstance(blk, dict) or blk.get('type') != 'tool_result' or blk.get('is_error'):
            continue
        c = blk.get('content')
        if isinstance(c, str) and len(c) >= MIN_CHARS and not c.startswith(_INGRESS_HEADERS) and not c.startswith(("[=", "[~")):
            total += len(c)
        elif isinstance(c, list):
            for sub in c:
                if (
                    isinstance(sub, dict)
                    and sub.get('type') == 'text'
                    and isinstance(sub.get('text'), str)
                    and len(sub['text']) >= MIN_CHARS
                    and not sub['text'].startswith(_INGRESS_HEADERS)
                    and not sub['text'].startswith(("[=", "[~"))
                ):
                    total += len(sub['text'])
    return total


def _keep_target(messages: list[Any]) -> int:
    """byte-budgeted recency window: always >= KEEP_MIN, <= KEEP, stops past KEEP_BYTES."""
    n = len(messages)
    lo = max(0, n - KEEP)
    i = n
    acc = 0
    while i > lo:
        acc += _eligible_chars(messages[i - 1])
        if n - (i - 1) > KEEP_MIN and acc > KEEP_BYTES:
            break
        i -= 1
    return i


def _decimal_edit(before: str, after: str) -> tuple[str, str] | None:
    """Find a single whole-number substitution that reconstructs the line."""
    if _SALIENT_RE.search(before) or _SALIENT_RE.search(after) or _STRUCTURE_RE.match(before):
        return None
    old = _DECIMAL_RE.findall(before)
    new = _DECIMAL_RE.findall(after)
    edits = {(a, b) for a, b in zip(old, new) if a != b}
    if len(edits) != 1:
        return None
    source, replacement = edits.pop()
    if _DECIMAL_RE.sub(lambda m: replacement if m[0] == source else m[0], before) == after:
        return source, replacement
    return None


def _delta_changes(view: str, canon: str) -> str | None:
    """compact line-delta encoder for near-duplicate ingress views."""
    a, b = view.split("\n"), canon.split("\n")
    if len(a) != len(b) or len(a) < 2:
        return None
    run_samples: set[int] = set()
    stable_markers = True
    if view.startswith("[vmm-folded:"):
        for i in range(2, len(a) - 1):
            if a[i] == b[i]:
                if _FOLD_RUN_RE.fullmatch(a[i]):
                    run_samples.update((i - 1, i + 1))
            elif _FOLD_RUN_RE.fullmatch(a[i]) or _FOLD_RUN_RE.fullmatch(b[i]):
                stable_markers = False
    literals: dict[int, str] = {}
    edits: dict[tuple[str, str], list[int]] = {}
    evidence: dict[tuple[str, str], int] = {}
    for i, (x, y) in enumerate(zip(a, b)):
        if x == y or i == 0 or (i == len(a) - 1 and x.startswith("recover:") and y.startswith("recover:")):
            continue
        number = i + 1
        literals[number] = f"L{number} `{x}`"
        if i == 1 and view.startswith("[vmm-folded:"):
            old_label = _NUMBERED_PROLOGUE_RE.fullmatch(y)
            new_label = _NUMBERED_PROLOGUE_RE.fullmatch(x)
            if old_label and new_label and old_label[1] == new_label[1] and not _SALIENT_RE.search(x):
                patch = f"L{number}-{len(old_label[2])}={new_label[2]}"
                if len(patch) < len(literals[number]):
                    literals[number] = patch
        edit = _decimal_edit(y, x) if i in run_samples else None
        if edit is not None:
            edits.setdefault(edit, []).append(number)
        elif run_samples and stable_markers and "`" not in x and _SALIENT_RE.search(x):
            old_digits = _DECIMAL_RE.findall(y)
            new_digits = _DECIMAL_RE.findall(x)
            if len(old_digits) == len(new_digits) == 1:
                evidence.setdefault((old_digits[0], new_digits[0]), number)
    for (source, replacement), numbers in edits.items():
        if len(numbers) < 2:
            continue
        evidence_line = evidence.get((source, replacement))
        if evidence_line is not None and {n - 1 for n in numbers} == run_samples:
            literals[evidence_line] = f"L{evidence_line}+ `{a[evidence_line - 1]}`"
            for n in numbers:
                del literals[n]
            continue
        locations = ",".join(map(str, numbers))
        patch = f"L{locations} digits {source}->{replacement}"
        if len(patch) < sum(len(literals[n]) for n in numbers):
            for n in numbers:
                del literals[n]
            literals[numbers[0]] = patch
    if len(literals) > DELTA_MAX_LINES:
        return None
    return "; ".join(literals[n] for n in sorted(literals)) or "metadata only"


def _view_reference(
    view: str, message: int, block: int, store: DiskBlobStore, change: str | None = None
) -> str:
    """ultra-compact address + disk-backed blob handle."""
    address = f"{message}" if block == 1 else f"{message}:{block}"
    handle = f"blob:{store.put(view)}"
    if change is None:
        return f"[={address} {handle}]"
    return f"[~{address} {handle}|{change}]"


def _delta_reference(view: str, canon: str, message: int, block: int, store: DiskBlobStore) -> str | None:
    key = (_sha(view)[:32], _sha(canon)[:32])
    missed = False
    with _delta_lock:
        if key in _delta_memo:
            change = _delta_memo[key]
            _delta_memo.move_to_end(key)
        else:
            change = None
            missed = True
    if missed:
        change = _delta_changes(view, canon)
        with _delta_lock:
            _delta_memo[key] = change
            while len(_delta_memo) > MAX_MEMO_ENTRIES:
                _delta_memo.popitem(last=False)
    if change is None:
        return None
    ref = _view_reference(view, message, block, store, change)
    if len(ref) >= DELTA_MAX_RATIO * len(view):
        return None
    return ref


def _shifted_fold_change(body: list[str], canonical: list[str]) -> str | None:
    """prologue-shift alignment for folded logs."""
    shift = len(body) - len(canonical)
    if not 0 < abs(shift) <= _FOLD_PREFIX_LIMIT:
        return None
    added, removed = max(0, shift), max(0, -shift)
    moved_ranges = False
    for new, old in zip(body[added:], canonical[removed:]):
        old_run = _FOLD_RUN_RE.fullmatch(old)
        new_run = _FOLD_RUN_RE.fullmatch(new)
        if new == old and old_run is None:
            continue
        if not old_run or not new_run or old_run[1] != new_run[1]:
            return None
        if any(int(new_run[i]) - int(old_run[i]) != shift for i in (2, 3)):
            return None
        moved_ranges = True
    if added:
        prologue = "\n".join(body[:added])
        if "blob:" in prologue or "`" in prologue or any(_FOLD_RUN_RE.fullmatch(line) for line in body[:added]):
            return None
        edit = f"prepend log lines `{prologue}`"
    else:
        if any(_FOLD_RUN_RE.fullmatch(line) for line in canonical[:removed]):
            return None
        edit = f"drop the first {removed} log line(s)"
    if moved_ranges:
        edit += f"; shift folded ranges by {shift:+d}"
    return edit


def _cow_set_block(
    msgs: list[Any],
    out: list[Any] | None,
    msg_idx: int,
    blk_idx: int,
    new_text: str,
    sub_idx: int = -1,
) -> list[Any]:
    """Structural Copy-on-Write: clone only the exact (msg, content, block[, sub]) path being mutated."""
    if out is None:
        out = list(msgs)
    msg = out[msg_idx]
    content = list(msg["content"])
    if sub_idx < 0:
        content[blk_idx] = dict(content[blk_idx], content=new_text)
    else:
        blk = content[blk_idx]
        subs = list(blk["content"])
        subs[sub_idx] = dict(subs[sub_idx], text=new_text)
        content[blk_idx] = dict(blk, content=subs)
    out[msg_idx] = dict(msg, content=content)
    return out


def _raw_bucket_key(view: str) -> tuple[str, str] | None:
    """Fast O(1) structural bucket key for raw multi-line tool_result near-duplicate matching.

    Keys on (line1_shape, line2_shape) independent of exact line count so edits that
    insert/delete lines still collide into the bucket and match via O(N) prefix/suffix hunk diff.
    """
    if len(view) < RAW_DELTA_MIN or view.startswith(("[=", "[~", "[cq-shadow:")):
        return None
    first_nl = view.find("\n")
    if first_nl < 0:
        return None
    second_nl = view.find("\n", first_nl + 1)
    head1 = _DIGITS_RE.sub("#", view[:min(first_nl, 64)])
    line2_end = second_nl if second_nl >= 0 else len(view)
    head2 = _DIGITS_RE.sub("#", view[first_nl + 1 : min(line2_end, first_nl + 65)])
    return (head1, head2)


def _raw_head_tail_sketch(
    view: str,
) -> tuple[int, tuple[tuple[int, str], ...], tuple[tuple[int, str], ...]] | None:
    """Zero-split O(1)-slice 12-line sketch (n_lines, first-6, last-6).

    Each line token is (line_len, line[:256]) — 100% sound (exact equality implies equal length and prefix)
    while bounding sketch memory to <= 3 KB even on multi-megabyte single lines.
    """
    n_lines = view.count("\n") + 1
    if n_lines < 6:
        return None
    vlen = len(view)
    head6: list[tuple[int, str]] = []
    pos = 0
    for _ in range(6):
        nl = view.find("\n", pos)
        end = vlen if nl < 0 else nl
        head6.append((end - pos, view[pos : pos + 256 if end - pos > 256 else end]))
        if nl < 0:
            break
        pos = nl + 1
    tail_rev: list[tuple[int, str]] = []
    end = vlen
    for _ in range(6):
        nl = view.rfind("\n", 0, end)
        start = 0 if nl < 0 else nl + 1
        tail_rev.append((end - start, view[start : start + 256 if end - start > 256 else end]))
        if nl < 0:
            break
        end = nl
    tail_rev.reverse()
    return (n_lines, tuple(head6), tuple(tail_rev))


def _raw_sketch_could_match(
    v_nl: int,
    v_h6: tuple[tuple[int, str], ...],
    v_t6: tuple[tuple[int, str], ...],
    c_nl: int,
    c_h6: tuple[tuple[int, str], ...],
    c_t6: tuple[tuple[int, str], ...],
) -> bool:
    """Sound O(1) Pigeonhole & prefix+suffix rejection before any view.split('\\n')."""
    if abs(v_nl - c_nl) > RAW_HUNK_MAX_LINES:
        return False
    if v_nl == c_nl:
        if v_nl < 12:
            return True
        matches = 0
        for k in range(6):
            if v_h6[k] == c_h6[k]:
                matches += 1
            if v_t6[k] == c_t6[k]:
                matches += 1
        return matches >= 4
    max_n = v_nl if v_nl > c_nl else c_nl
    p_m = 0
    while p_m < 6 and v_h6[p_m] == c_h6[p_m]:
        p_m += 1
    s_m = 0
    while s_m < 6 and v_t6[5 - s_m] == c_t6[5 - s_m]:
        s_m += 1
    return p_m == 6 or s_m == 6 or (p_m + s_m) * 2 >= max_n


def _raw_delta_changes_lines(v_lines: list[str], c_lines: list[str]) -> str | None:
    """Exact line-level delta or O(N) ±K hunk diff with sound 9-point O(1) rejection."""
    nv, nc = len(v_lines), len(c_lines)
    if abs(nv - nc) > RAW_HUNK_MAX_LINES or min(nv, nc) < 6:
        return None
    if nv == nc:
        # Sound O(1) 9-point strided rejection: if 9 distinct indices all differ, diffs >= 9 > RAW_DELTA_MAX_LINES (8)
        if nv >= 18:
            step = nv // 9
            if all(v_lines[k * step] != c_lines[k * step] for k in range(9)):
                return None
        diffs: list[str] = []
        for idx, (cur, prev) in enumerate(zip(v_lines, c_lines), 1):
            if cur == prev:
                continue
            if len(diffs) >= RAW_DELTA_MAX_LINES:
                return None
            diffs.append(f"L{idx}: {cur}")
        return "; ".join(diffs) if diffs else None

    # Sound O(1) endpoint rejection: if both line 0 and last line differ, p == 0 and s == 0 -> guaranteed reject
    if v_lines[0] != c_lines[0] and v_lines[-1] != c_lines[-1]:
        return None
    p = 0
    lim = min(nv, nc)
    while p < lim and v_lines[p] == c_lines[p]:
        p += 1
    s = 0
    rem = lim - p
    while s < rem and v_lines[nv - 1 - s] == c_lines[nc - 1 - s]:
        s += 1
    if (p + s) * 2 < max(nv, nc):
        return None
    del_n = nc - p - s
    add_n = nv - p - s
    if del_n > RAW_HUNK_MAX_LINES or add_n > RAW_HUNK_MAX_LINES or (del_n == 0 and add_n == 0):
        return None
    added_body = "\n".join(v_lines[p : nv - s])
    if del_n == 0:
        return f"@L{p + 1} +{add_n}:\n{added_body}"
    if add_n == 0:
        return f"@L{p + 1}-L{p + del_n} deleted"
    return f"@L{p + 1}-L{p + del_n} -> +{add_n}:\n{added_body}"


def _raw_delta_changes(view: str, canon: str) -> str | None:
    return _raw_delta_changes_lines(view.split("\n"), canon.split("\n"))


def _reference_repeated_views(
    msgs: list[Any],
    store: DiskBlobStore,
    *,
    start_msg_number: int = 1,
    seed_state: tuple[Any, ...] | None = None,
    snapshot_at: int | None = None,
    snapshot_out: list[Any] | None = None,
    end_snapshot_out: list[Any] | None = None,
) -> tuple[list[Any], int]:
    """Prefix-stable interning & raw/ingress delta referencing via CoW.

    Every decision depends strictly on earlier messages, so earlier prefix bytes never change.
    Never mutates input `msgs`; clones only mutated (message, block) paths in O(refs).
    Optionally resumes from `seed_state` at `start_msg_number` or captures state at `snapshot_at`.
    """
    if seed_state is not None:
        # Lazy Copy-On-Write seed dicts (0 dict clones when delta writes nothing!)
        first = seed_state[0]
        family = seed_state[1]
        folded = seed_state[2]
        raw_family = seed_state[3] if len(seed_state) > 3 else {}
        first_own = False
        family_own = False
        folded_own = False
        raw_own = False
    else:
        first = {}
        family = {}
        folded = {}
        raw_family = {}
        first_own = True
        family_own = True
        folded_own = True
        raw_own = True

    def _mut_first() -> dict[Any, Any]:
        nonlocal first, first_own
        if not first_own:
            first = dict(first)
            first_own = True
        return first

    def _mut_family() -> dict[Any, Any]:
        nonlocal family, family_own
        if not family_own:
            family = dict(family)
            family_own = True
        return family

    def _mut_folded() -> dict[Any, Any]:
        nonlocal folded, folded_own
        if not folded_own:
            folded = dict(folded)
            folded_own = True
        return folded

    def _mut_raw_family() -> dict[Any, Any]:
        nonlocal raw_family, raw_own
        if not raw_own:
            raw_family = {k: list(v) for k, v in raw_family.items()}
            raw_own = True
        return raw_family
    out: list[Any] | None = None
    refs = 0
    split_cache: dict[tuple[int, int], list[str]] = {}
    for msg_idx, msg in enumerate(msgs):
        if snapshot_at is not None and msg_idx == snapshot_at and snapshot_out is not None:
            snapshot_out.append((dict(first), dict(family), dict(folded), {k: list(v) for k, v in raw_family.items()}, refs))
        message_number = start_msg_number + msg_idx
        for block_number, blk_idx, sub_idx, view in _iter_tool_text_slots(msg):
            previous = first.get(view)
            if not view.startswith(_INGRESS_HEADERS):
                if len(view) < RAW_DUP_MIN:
                    continue
                if previous is None:
                    rkey = _raw_bucket_key(view)
                    if rkey is not None:
                        sketch = _raw_head_tail_sketch(view)
                        if sketch is not None:
                            v_nl, v_h6, v_t6 = sketch
                            rcands = raw_family.get(rkey)
                            matched_raw = False
                            v_lines_cache: list[str] | None = None
                            if rcands is not None:
                                for rmsg, rblk, rview, c_nl, c_h6, c_t6 in rcands:
                                    if not _raw_sketch_could_match(v_nl, v_h6, v_t6, c_nl, c_h6, c_t6):
                                        continue
                                    if v_lines_cache is None:
                                        v_lines_cache = view.split("\n")
                                    ckey = (rmsg, rblk)
                                    rcanon_lines = split_cache.get(ckey)
                                    if rcanon_lines is None:
                                        rcanon_lines = rview.split("\n")
                                        split_cache[ckey] = rcanon_lines
                                    rchange = _raw_delta_changes_lines(v_lines_cache, rcanon_lines)
                                    if rchange is not None:
                                        rref = _view_reference(view, rmsg, rblk, store, rchange)
                                        if len(rref) < RAW_DELTA_MAX_RATIO * len(view):
                                            _mut_first()[view] = (message_number, block_number, "")
                                            out = _cow_set_block(msgs, out, msg_idx, blk_idx, rref, sub_idx=sub_idx)
                                            refs += 1
                                            matched_raw = True
                                            break
                                if matched_raw:
                                    continue
                                if len(rcands) < 4:
                                    _mut_raw_family()[rkey].append((message_number, block_number, view, v_nl, v_h6, v_t6))
                            else:
                                _mut_raw_family()[rkey] = [(message_number, block_number, view, v_nl, v_h6, v_t6)]
                    _mut_first()[view] = (message_number, block_number, "")
                    continue
            elif previous is None:
                head = view.partition("\n")[0]
                handle = _INGRESS_BLOB_RE.search(head)
                if handle:
                    kind = head.partition(" ")[0]
                    fkey = (kind, view.count("\n"))
                    canon = family.get(fkey)
                    if canon is not None:
                        ref = _delta_reference(view, canon[2], canon[0], canon[1], store)
                        if ref is not None:
                            _mut_first()[view] = (message_number, block_number, "")
                            out = _cow_set_block(msgs, out, msg_idx, blk_idx, ref, sub_idx=sub_idx)
                            refs += 1
                            continue
                    if kind.startswith("[vmm-folded:"):
                        lines = view.split("\n")
                        if len(lines) > 4:
                            body = lines[1:]
                            anchor = (kind, body[-1])
                            base = folded.get(anchor)
                            if base is None:
                                _mut_folded()[anchor] = (message_number, block_number, body)
                            else:
                                message, block, base_body = base
                                change = _shifted_fold_change(body, base_body)
                                if change is not None:
                                    ref = _view_reference(view, message, block, store, change)
                                    if len(ref) < DELTA_MAX_RATIO * len(view):
                                        _mut_first()[view] = (message_number, block_number, "")
                                        if canon is None:
                                            _mut_family()[fkey] = (message_number, block_number, view)
                                        out = _cow_set_block(msgs, out, msg_idx, blk_idx, ref, sub_idx=sub_idx)
                                        refs += 1
                                        continue
                    if canon is None:
                        _mut_family()[fkey] = (message_number, block_number, view)
                    _mut_first()[view] = (message_number, block_number, "")
                continue

            message, block, reference = previous
            if not reference:
                reference = _view_reference(view, message, block, store)
                _mut_first()[view] = (message, block, reference)
            if len(reference) < len(view):
                out = _cow_set_block(msgs, out, msg_idx, blk_idx, reference, sub_idx=sub_idx)
                refs += 1
    if snapshot_at is not None and snapshot_at >= len(msgs) and snapshot_out is not None and not snapshot_out:
        snapshot_out.append((dict(first), dict(family), dict(folded), {k: list(v) for k, v in raw_family.items()}, refs))
    if end_snapshot_out is not None:
        end_snapshot_out.append((first, family, folded, raw_family, refs))
    return (msgs if out is None else out), refs


def _detect_ttl_and_cw(body: dict[str, Any]) -> tuple[float, float]:
    """Detect Anthropic prompt-cache TTL & write multiplier from request payload."""
    try:
        raw_hint = json.dumps(body.get('system', ''), ensure_ascii=False)[:4000]
        if '"ttl":"1h"' in raw_hint or '"ttl": "1h"' in raw_hint:
            return 3600.0, 2.0
    except Exception:
        pass
    if os.environ.get("CQ_CACHE_TTL", "5m").lower() == "1h":
        return 3600.0, 2.0
    return 300.0, 1.25


def _session_fp(body: dict[str, Any], messages: list[Any], blob_dir: str) -> str:
    head = {'sys': str(body.get('system', ''))[:512], 'm0': messages[0] if messages else None, 'bd': blob_dir}
    return hashlib.sha256(json.dumps(head, sort_keys=True, ensure_ascii=False).encode('utf-8', 'surrogatepass')).hexdigest()[:24]


def _msg_bytes(msg: Any) -> int:
    try:
        return len(json.dumps(msg, ensure_ascii=False, separators=(',', ':'), default=str).encode('utf-8', 'surrogatepass'))
    except Exception:
        return len(repr(msg))


def _measure_savings(
    messages: list[Any],
    st: dict[str, Any],
    upto: int,
    blob_dir: str,
    min_idx: int = 0,
    enable_prose: bool = False,
) -> None:
    """Measure exact per-message byte savings for Tier-1 and Tier-2 compaction.

    Dead-prefix boundary pruning: indices < min_idx (already archived below monotonic w2)
    are never indexed by boundary >= w2 slices. Seed seen1/seen2 with _sha(c) so duplicate
    detection for i >= min_idx stays 100% bit-exact while skipping dead _compress() work.
    """
    if bool(st.get('_sav_prose', False)) != bool(enable_prose):
        st['sav'].clear()
        st['seen1'].clear()
        st['sav2'].clear()
        st['seen2'].clear()
        st['_sav_prose'] = bool(enable_prose)
    for key, skey, tier in (("sav", "seen1", 1), ("sav2", "seen2", 2)):
        sav: list[int] = st[key]
        seen: set[str] = st[skey]
        dummy = {'compressed': 0, 'dups': 0}
        for i in range(len(sav), upto):
            d = 0
            if i < min_idx:
                for _, _, _, c in _iter_tool_text_slots(messages[i]):
                    if len(c) < MIN_CHARS or c.startswith(_INGRESS_HEADERS) or c.startswith(("[=", "[~")):
                        continue
                    seen.add(_sha(c))
                sav.append(0)
                continue
            for _, _, _, c in _iter_tool_text_slots(messages[i]):
                if len(c) < MIN_CHARS or c.startswith(_INGRESS_HEADERS) or c.startswith(("[=", "[~")):
                    continue
                rew = _shrink(c, seen, blob_dir, dummy, tier=tier)
                d += len(c.encode('utf-8', 'surrogatepass')) - len(rew.encode('utf-8', 'surrogatepass'))
            if enable_prose:
                d += _assistant_prose_savings_bytes(messages[i])
            sav.append(max(0, d))


def _drop_stale_pads(st: dict[str, Any]) -> None:
    """Drop stored alignment pads for free when cache expires (cold turn)."""
    pads = st.get("pad")
    if pads:
        for i in pads:
            pads[i] = None


def _wire_len(body_messages: list[Any]) -> int:
    return len(json.dumps(body_messages, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8", "surrogatepass"))


def _align_tail(
    out: list[Any],
    orig_messages: list[Any],
    st: dict[str, Any],
    c_w: float,
    c_r: float,
) -> tuple[list[Any], bool]:
    """Cost-gated 256-byte cache-block alignment on governed tail references (CoW)."""
    if os.environ.get("CQ_ACTIVE_ALIGN_TAIL", "1") == "0":
        return out, False
    pads: dict[int, tuple[int, str, str] | None] = st.setdefault("pad", {})
    n = len(out)
    cow: list[Any] | None = None
    changed = False
    for i in [k for k in pads if k >= n]:
        del pads[i]
    for i, rec in pads.items():
        if rec is None:
            continue
        bidx, before, after = rec
        cur = out if cow is None else cow
        content = cur[i].get("content") if isinstance(cur[i], dict) else None
        if isinstance(content, list) and bidx < len(content):
            blk = content[bidx]
            if isinstance(blk, dict) and blk.get("content") == before:
                cow = _cow_set_block(out, cow, i, bidx, after)
                changed = True
    cur = out if cow is None else cow
    last = n - 1
    if last in pads:
        return cur, changed
    pads[last] = None
    remaining = max(0, EXPECTED_REMAINING_TURNS)
    blocks = _tool_text_blocks(cur[last])
    if remaining < 1 or not blocks:
        return cur, changed
    bidx = blocks[-1][0] - 1
    blk = blocks[-1][1]
    orig = orig_messages[last]["content"][bidx].get("content")
    text = blk["content"]
    if text == orig or _BLOB_FIRST_RE.search(text) is None:
        return cur, changed
    for i in range(last):
        for j, prev in _tool_text_blocks(cur[i]):
            rec = pads.get(i)
            before = rec[1] if rec is not None and rec[0] == j - 1 else prev["content"]
            if before == text:
                if prev["content"] != text:
                    pads[last] = (bidx, text, prev["content"])
                    cow = _cow_set_block(out, cow, last, bidx, prev["content"])
                    changed = True
                return (out if cow is None else cow), changed
    if text.startswith("[="):
        return cur, changed
    size = _wire_len(cur)
    lost = (size - 1) % CACHE_BLOCK
    if lost == 0:
        return cur, changed
    p = (-(size - 1)) % CACHE_BLOCK
    if lost * (c_w - c_r) <= p * (c_w + c_r * remaining):
        return cur, changed
    after = text + " " * p
    pads[last] = (bidx, text, after)
    cow = _cow_set_block(out, cow, last, bidx, after)
    return cow, True


def _wire_cache_bytes(st: dict[str, Any]) -> int:
    """Estimate physical wire-cache bytes pinned inside a session state dict (deduplicating shared chunks)."""
    wrec = st.get('wire')
    if not isinstance(wrec, dict):
        return 0
    seen_ids: set[int] = set()
    total = 0

    def _add_buf(b: Any) -> None:
        nonlocal total
        if isinstance(b, bytes):
            bid = id(b)
            if bid not in seen_ids:
                seen_ids.add(bid)
                total += len(b)

    _add_buf(wrec.get('rew_prefix_bytes'))
    for key in ('tail_ckpt', 'safe_tail_ckpt'):
        tc = wrec.get(key)
        if isinstance(tc, dict):
            chunks = tc.get('rew_chunks')
            if isinstance(chunks, tuple):
                for ch in chunks:
                    _add_buf(ch)
            else:
                _add_buf(tc.get('rew_msgs_inner'))
    return total


def _append_rew_chunk(chunks: tuple[bytes, ...], delta_inner: bytes) -> tuple[bytes, ...]:
    nxt = chunks + (b',', delta_inner)
    if len(nxt) > 32:
        return (b''.join(nxt),)
    return nxt


def cache_stats() -> dict[str, Any]:
    """Return lightweight live memory and splice telemetry for /_cqshadow/health."""
    with _sessions_lock:
        snapshot = list(_sessions.values())
    wire_bytes = sum(_wire_cache_bytes(st) for st in snapshot)
    wire_count = sum(1 for st in snapshot if isinstance(st.get('wire'), dict))
    with _wire_lock:
        miss_snap = dict(_wire_miss_counts)
    return {
        'sessions_count': len(snapshot),
        'wire_sessions': wire_count,
        'wire_cache_bytes': wire_bytes,
        'wire_miss': miss_snap,
    }


def _evict_session_heavy_caches(now_s: float, keep_fp: str | None = None) -> None:
    """Reclaim heavy wire/rew_cache payloads from TTL-expired sessions and enforce MAX_SESSION_BYTES."""
    with _sessions_lock:
        snapshot = list(_sessions.items())
    live_bytes = 0
    live_wire_entries: list[tuple[str, dict[str, Any], int]] = []
    for fp_k, st_k in snapshot:
        if fp_k == keep_fp:
            live_bytes += _wire_cache_bytes(st_k)
            continue
        wrec = st_k.get('wire')
        if isinstance(wrec, dict):
            ttl_s = float(wrec.get('ttl_s', 300.0))
            if now_s - float(st_k.get('ts', 0.0)) > ttl_s:
                with st_k['_lock']:
                    w2 = st_k.get('wire')
                    if isinstance(w2, dict) and now_s - float(st_k.get('ts', 0.0)) > float(w2.get('ttl_s', 300.0)):
                        st_k.pop('wire', None)
                        st_k.pop('rew_cache', None)
                continue
            sz = _wire_cache_bytes(st_k)
            if sz > 0:
                live_bytes += sz
                live_wire_entries.append((fp_k, st_k, sz))
        elif 'rew_cache' in st_k and now_s - float(st_k.get('ts', 0.0)) > 3600.0:
            with st_k['_lock']:
                if now_s - float(st_k.get('ts', 0.0)) > 3600.0:
                    st_k.pop('rew_cache', None)
    if live_bytes > MAX_SESSION_BYTES:
        for _fp_k, st_k, sz in live_wire_entries:
            if live_bytes <= MAX_SESSION_BYTES:
                break
            with st_k['_lock']:
                st_k.pop('wire', None)
                st_k.pop('rew_cache', None)
            live_bytes -= sz


def _select_cache_aware_watermark(
    body: dict[str, Any],
    messages: list[Any],
    now_s: float,
    blob_dir: str,
    *,
    enable_prose: bool = False,
) -> tuple[int, int, str, dict[str, Any], float, float]:
    """Cold-TTL Free Rewrites + Exact 2-Tier Warm Payback Gate.

    Lock-striped per session: `_sessions_lock` is held only for O(1) session lookup/insert;
    all per-session state updates and `_measure_savings` run under per-session `st['_lock']`.
    """
    n = len(messages)
    ttl_s, c_w = _detect_ttl_and_cw(body)
    c_r = 0.10
    target = _keep_target(messages)
    fp = _session_fp(body, messages, blob_dir)

    created = False
    with _sessions_lock:
        st = _sessions.get(fp)
        if st is None:
            st = {
                '_lock': threading.RLock(),
                'w': target, 'w2': _tier2_target(target), 'n': n, 'ts': now_s, 'rent': {},
                'sav': [], 'seen1': set(), 'sav2': [], 'seen2': set(),
                'bytes': [], 'pad': {},
            }
            _sessions[fp] = st
            created = True
        _sessions.move_to_end(fp)
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)

    if created:
        _evict_session_heavy_caches(now_s, keep_fp=fp)
        return target, _tier2_target(target), 'cold_init', st, c_w, c_r

    with st['_lock']:
        if n < int(st.get('n', 0)):
            w = target
            w2 = _tier2_target(target)
            st['w'], st['w2'], st['n'], st['ts'] = w, w2, n, now_s
            st['rent'].clear()
            st['sav'].clear()
            st['seen1'].clear()
            st['sav2'].clear()
            st['seen2'].clear()
            st['bytes'].clear()
            st['pad'].clear()
            return w, w2, 'cold_init', st, c_w, c_r

        w = int(st['w'])
        w2 = int(st['w2'])
        prev_n = int(st['n'])
        idle_s = now_s - float(st['ts'])
        if idle_s > ttl_s:
            _drop_stale_pads(st)
            w = max(w, target)
            w2 = max(w2, _tier2_target(w))
            st['w'], st['w2'], st['n'], st['ts'] = w, w2, n, now_s
            st['rent'].clear()
            return w, w2, 'cold_free_rewrite', st, c_w, c_r

        mode = 'warm_hold'
        if target > w:
            _measure_savings(messages, st, target, blob_dir, min_idx=w2, enable_prose=enable_prose)
            s1: list[int] = st['sav']
            s2: list[int] = st['sav2']
            sizes: list[int] = st['bytes']
            for i in range(len(sizes), min(prev_n, n)):
                sizes.append(_msg_bytes(messages[i]))
            remaining = max(1, EXPECTED_REMAINING_TURNS)
            t2 = max(w2, _tier2_target(target))
            rent: dict[str, float] = st['rent']
            best_gain = 0.0
            best = (w, w2)
            best_plan = 'warm_hold'
            for name, archive in (("staged", t2), ("direct", target)):
                boundary = w2 if archive > w2 else w
                old_savings = sum(s1[boundary:w])
                new_savings = sum(s2[boundary:archive]) + sum(s1[max(boundary, archive):target])
                delta = new_savings - old_savings
                if delta <= 0:
                    continue
                old_tail = sum(sizes[boundary:min(prev_n, len(sizes))]) - old_savings
                break_cost = (c_w - c_r) * old_tail - c_w * delta
                per_turn = c_r * delta
                rent[name] = rent.get(name, 0.0) + per_turn
                gain = remaining * per_turn - break_cost
                if gain > best_gain and rent[name] >= break_cost:
                    best_gain = gain
                    best = (target, archive)
                    best_plan = f'warm_payback_{name}'
            if best != (w, w2):
                w, w2 = best
                st['w'], st['w2'] = w, w2
                rent.clear()
                mode = best_plan

        st['n'] = n
        st['ts'] = now_s
        return w, w2, mode, st, c_w, c_r


def _block_text_len(blk: dict[str, Any]) -> int:
    c = blk.get('content')
    if isinstance(c, str):
        return len(c)
    if isinstance(c, list):
        return sum(len(sub.get('text', '')) for sub in c if isinstance(sub, dict) and sub.get('type') == 'text' and isinstance(sub.get('text'), str))
    return 0


def _block_fp(blk: dict[str, Any]) -> bytes:
    """Fast 128-bit hardware SHA-NI fingerprint of a tool_result block's text content."""
    h = hashlib.sha256()
    c = blk.get('content')
    if isinstance(c, str):
        h.update(b's')
        h.update(c.encode('utf-8', 'surrogatepass'))
    elif isinstance(c, list):
        h.update(b'l')
        for sub in c:
            if isinstance(sub, dict) and sub.get('type') == 'text' and isinstance(sub.get('text'), str):
                h.update(b'\x00')
                h.update(sub['text'].encode('utf-8', 'surrogatepass'))
    return h.digest()[:16]


def _prefix_eligible_fps(messages: list[Any], w: int, enable_prose: bool = False) -> list[tuple[int, int, bytes]]:
    """Collect exact cryptographic fingerprints for all non-error tool_result (and opt-in assistant prose) blocks in [0, w)."""
    fps: list[tuple[int, int, bytes]] = []
    for i in range(w):
        m = messages[i]
        if not isinstance(m, dict):
            continue
        role = m.get('role')
        c = m.get('content')
        if role == 'user' and isinstance(c, list):
            for j, blk in enumerate(c):
                if isinstance(blk, dict) and blk.get('type') == 'tool_result' and not blk.get('is_error'):
                    fps.append((i, j, _block_fp(blk)))
        elif enable_prose and role == 'assistant':
            if isinstance(c, str) and len(c) >= PROSE_MIN_CHARS:
                fps.append((i, -1, hashlib.sha256(c.encode('utf-8', 'surrogatepass')).digest()[:16]))
            elif isinstance(c, list):
                for j, blk in enumerate(c):
                    if isinstance(blk, dict) and blk.get('type') == 'text' and isinstance(blk.get('text'), str) and len(blk['text']) >= PROSE_MIN_CHARS:
                        fps.append((i, j, hashlib.sha256(blk['text'].encode('utf-8', 'surrogatepass')).digest()[:16]))
    return fps


def _rewrite_messages_cached(
    messages: list[Any],
    blob_dir: str,
    sess_st: dict[str, Any] | None,
    w_override: int | None,
    w2_override: int,
    *,
    enable_prose: bool = False,
) -> tuple[list[Any], dict[str, int]]:
    """Prefix-cached wrapper around rewrite_messages() with exact SHA-256 prefix verification."""
    n = len(messages)
    w = watermark(n) if w_override is None else max(0, min(n, int(w_override)))
    w2 = max(0, min(w, int(w2_override)))
    if sess_st is None or w == 0:
        return rewrite_messages(messages, blob_dir, w_override=w_override, w2_override=w2_override, enable_prose=enable_prose)

    fps = _prefix_eligible_fps(messages, w, enable_prose=enable_prose)
    with sess_st['_lock']:
        rc = sess_st.get('rew_cache')
        if (
            rc is not None
            and rc['w'] == w
            and rc['w2'] == w2
            and rc['blob_dir'] == blob_dir
            and bool(rc.get('enable_prose', False)) == bool(enable_prose)
            and rc['fps'] == fps
            and (rc['sentinel'] is None or os.path.exists(rc['sentinel']))
        ):
            patches: list[tuple[int, Any]] = rc['patches']
            if not patches:
                out_cached = messages
            else:
                out_cached = list(messages)
                for msg_i, blk_patches in patches:
                    m = messages[msg_i]
                    if isinstance(blk_patches, str):
                        out_cached[msg_i] = dict(m, content=blk_patches)
                    else:
                        nc = list(m['content'])
                        for blk_j, rew_blk in blk_patches:
                            nc[blk_j] = rew_blk
                        out_cached[msg_i] = dict(m, content=nc)
            st_copy = dict(rc['st'])
            st_copy['n'] = n
            return out_cached, st_copy

    new_msgs, st = rewrite_messages(messages, blob_dir, w_override=w_override, w2_override=w2_override, enable_prose=enable_prose)
    patches_out: list[tuple[int, Any]] = []
    stub_bytes = 0
    sentinel: str | None = None
    for i in range(w):
        if new_msgs[i] is messages[i]:
            continue
        orig_c = messages[i].get('content')
        new_c = new_msgs[i].get('content')
        if isinstance(orig_c, str) and isinstance(new_c, str):
            patches_out.append((i, new_c))
            stub_bytes += len(new_c)
            continue
        if not isinstance(orig_c, list) or not isinstance(new_c, list):
            continue
        bpatches: list[tuple[int, dict[str, Any]]] = []
        for j, (ob, nb) in enumerate(zip(orig_c, new_c)):
            if nb is not ob:
                bpatches.append((j, nb))
                stub_bytes += _block_text_len(nb) if nb.get('type') == 'tool_result' else len(str(nb.get('text', '')))
                if sentinel is None and isinstance(nb.get('content'), str) and 'full original at ' in nb['content']:
                    sentinel = nb['content'].split('full original at ', 1)[1].split(']', 1)[0]
        if bpatches:
            patches_out.append((i, bpatches))

    if stub_bytes <= 512 * 1024:
        with sess_st['_lock']:
            sess_st['rew_cache'] = {
                'w': w, 'w2': w2, 'blob_dir': blob_dir, 'enable_prose': bool(enable_prose), 'fps': fps,
                'patches': patches_out, 'st': dict(st), 'sentinel': sentinel,
            }
    return new_msgs, st


def rewrite_messages(
    messages: list[Any],
    blob_dir: str,
    *,
    w_override: int | None = None,
    w2_override: int = 0,
    enable_prose: bool = False,
) -> tuple[list[Any], dict[str, int]]:
    n = len(messages)
    w = watermark(n) if w_override is None else max(0, min(n, int(w_override)))
    w2 = max(0, min(w, int(w2_override)))
    st = {'n': n, 'w': w, 'w2': w2, 'compressed': 0, 'dups': 0, 'chars_before': 0, 'chars_after': 0}
    seen: set[str] = set()
    out: list[Any] | None = None
    for i in range(w):
        m = messages[i]
        if not isinstance(m, dict) or m.get('role') != 'user' or not isinstance(m.get('content'), list):
            continue
        tier = 2 if i < w2 else 1
        new_content: list[Any] | None = None
        for j, blk in enumerate(m['content']):
            if not isinstance(blk, dict) or blk.get('type') != 'tool_result' or blk.get('is_error'):
                continue
            nb = _rewrite_block(blk, seen, blob_dir, st, tier=tier)
            if nb is not None:
                if new_content is None:
                    new_content = list(m['content'])
                new_content[j] = nb
                st['chars_before'] += _block_text_len(blk)
                st['chars_after'] += _block_text_len(nb)
        if new_content is not None:
            if out is None:
                out = list(messages)
            out[i] = dict(m, content=new_content)
    res = messages if out is None else out
    if enable_prose and w > 0:
        res, p_cnt, p_bef, p_aft = _rewrite_assistant_prose_prefix(res, w)
        if p_cnt > 0:
            st['prose_compressed'] = p_cnt
            st['chars_before'] += p_bef
            st['chars_after'] += p_aft
    return res, st


def _wire_flags(enable_prose: bool = False, enable_tools: bool = False) -> tuple[str, str, str, str, str]:
    return (
        os.environ.get('CQ_ACTIVE_REFS', '1'),
        os.environ.get('CQ_ACTIVE_CACHE_GOV', '1'),
        os.environ.get('CQ_ACTIVE_ALIGN_TAIL', '1'),
        '1' if enable_prose else '0',
        '1' if enable_tools else '0',
    )


def _bump_wire_miss(reason: str) -> None:
    with _wire_lock:
        _wire_miss_counts[reason] = _wire_miss_counts.get(reason, 0) + 1


def _try_wire_prefix_splice(
    raw: bytes,
    blob_dir: str,
    now_s: float,
    *,
    enable_prose: bool = False,
    enable_tools: bool = False,
) -> tuple[bytes, dict[str, Any]] | None:
    """Envelope-invariant zero-parse wire-prefix splice for warm multi-turn sessions.

    Locates `"messages":[` via GIL-free C99 json_find_messages_start() (~2 us), looks up
    candidates by messages[0] head bytes (immune to dynamic system/tools/metadata shifts),
    authenticates messages[0..w-1] (or messages[0..tail_n-1]) via SHA-256, and splices
    against the CURRENT request's exact leading and trailing envelope bytes.
    """
    if _FAST_SCAN_LIB is None or len(raw) < 512 or enable_tools:
        return None
    flags = _wire_flags(enable_prose=enable_prose, enable_tools=enable_tools)
    if flags[1] == '0':
        return None
    if not hasattr(_FAST_SCAN_LIB, 'json_find_messages_start'):
        return None
    cur_arr_start = int(_FAST_SCAN_LIB.json_find_messages_start(raw, len(raw)))
    if cur_arr_start <= 0 or cur_arr_start >= len(raw) - 2:
        return None
    head_key = (blob_dir, raw[cur_arr_start:cur_arr_start + 256])
    with _wire_lock:
        bucket = _wire_index.get(head_key)
        if bucket is not None:
            _wire_index.move_to_end(head_key)
            candidates = list(bucket)
        else:
            candidates = None
    if not candidates:
        return None
    mv = memoryview(raw)
    last_reason = 'no_match'
    for idx_c, (fp, st) in enumerate(candidates):
        res, reason = _try_wire_prefix_splice_candidate(raw, mv, cur_arr_start, blob_dir, now_s, flags, fp, st)
        if res is not None:
            if idx_c > 0:
                with _wire_lock:
                    cur = _wire_index.get(head_key)
                    if cur is not None:
                        _wire_index[head_key] = [(fp, st)] + [(k, v) for k, v in cur if k != fp][:MAX_WIRE_BUCKET - 1]
            return res
        if reason:
            last_reason = reason
    _bump_wire_miss(last_reason)
    return None


def _try_wire_prefix_splice_candidate(
    raw: bytes,
    mv: memoryview,
    cur_arr_start: int,
    blob_dir: str,
    now_s: float,
    flags: tuple[str, ...],
    fp: str,
    st: dict[str, Any],
) -> tuple[tuple[bytes, dict[str, Any]] | None, str]:
    with _sessions_lock:
        if _sessions.get(fp) is not st:
            return None, 'evicted'

    with st['_lock']:
        wire = st.get('wire')
        if wire is None or wire['flags'] != flags or wire['blob_dir'] != blob_dir:
            return None, 'flags'
        pref_len: int = wire['pref_len']
        cur_pref_end = cur_arr_start + pref_len
        w: int = wire['w']
        w2: int = wire['w2']
        if w <= 0 or len(raw) <= cur_pref_end + 2 or raw[cur_pref_end] != 44:  # ','
            return None, 'pref_sep'
        if now_s - float(st['ts']) > float(wire['ttl_s']):
            return None, 'ttl'
        sentinel = wire['sentinel']
        if sentinel is not None and not os.path.exists(sentinel):
            return None, 'sentinel'

        # Stage-2 O(delta_msgs) envelope-invariant incremental tail-splice (with rolling cache_control safe fallback)
        cand_ckpts: list[dict[str, Any]] = []
        _tc_primary = wire.get('tail_ckpt')
        if _tc_primary is not None:
            cand_ckpts.append(_tc_primary)
        _tc_safe = wire.get('safe_tail_ckpt')
        if _tc_safe is not None:
            cand_ckpts.append(_tc_safe)
        for tail_ckpt in cand_ckpts:
            t_len: int = tail_ckpt['tail_len']
            cur_t_end = cur_arr_start + t_len
            t_n: int = tail_ckpt['tail_n']
            t_sig: bytes | None = tail_ckpt.get('tail_end_sig')
            if (
                len(raw) > cur_t_end + 2
                and raw[cur_t_end] == 44  # ','
                and (t_sig is None or mv[cur_t_end - len(t_sig):cur_t_end] == t_sig)
            ):
                h_full = hashlib.sha256(mv[cur_arr_start:cur_t_end])
                if h_full.digest() == tail_ckpt['orig_full_fp']:
                    delta_slice = raw[cur_t_end + 1:]
                    d_rel_end = _FAST_SCAN_LIB.json_find_array_end(delta_slice, len(delta_slice))
                    if d_rel_end > 0:
                        d_arr_end = cur_t_end + 1 + int(d_rel_end)
                        has_1h = (raw.find(b'"1h"', 0, cur_arr_start) != -1) or (raw.find(b'"1h"', d_arr_end) != -1)
                        if has_1h == wire['has_1h']:
                            delta_msgs = json.loads(b'[' + delta_slice[:int(d_rel_end)] + b']')
                            if isinstance(delta_msgs, list) and delta_msgs:
                                dn = t_n + len(delta_msgs)
                                prev_n = int(st['n'])
                                if dn >= prev_n:
                                    store = DiskBlobStore(blob_dir)
                                    refs_delta = 0
                                    work_delta = delta_msgs
                                    d_end_snap: list[Any] = []
                                    safe_rel = len(delta_msgs) - 4 if len(delta_msgs) >= 5 else 0
                                    d_safe_snap: list[Any] = []
                                    if flags[0] != '0':
                                        work_delta, refs_delta = _reference_repeated_views(
                                            delta_msgs,
                                            store,
                                            start_msg_number=t_n + 1,
                                            seed_state=tail_ckpt['tail_ref_seed'],
                                            snapshot_at=(safe_rel if safe_rel > 0 else None),
                                            snapshot_out=(d_safe_snap if safe_rel > 0 else None),
                                            end_snapshot_out=d_end_snap,
                                        )
                                    else:
                                        d_end_snap.append(({}, {}, {}, {}, 0))
                                        if safe_rel > 0:
                                            d_safe_snap.append(({}, {}, {}, {}, 0))
                                    prev_elig: list[int] = tail_ckpt['tail_elig']
                                    new_elig = [_eligible_chars(m) for m in work_delta]
                                    n_prev_elig = len(prev_elig)
                                    total_elig = n_prev_elig + len(new_elig)
                                    kept = 0
                                    kept_bytes = 0
                                    tail_target_rel = 0
                                    reached_cap = False
                                    for rel_i in range(total_elig - 1, -1, -1):
                                        eb = prev_elig[rel_i] if rel_i < n_prev_elig else new_elig[rel_i - n_prev_elig]
                                        if kept >= KEEP_MIN and kept_bytes + eb > KEEP_BYTES:
                                            tail_target_rel = rel_i + 1
                                            reached_cap = True
                                            break
                                        kept += 1
                                        kept_bytes += eb
                                        if kept >= KEEP:
                                            tail_target_rel = rel_i
                                            reached_cap = True
                                            break
                                    target = (w + tail_target_rel) if reached_cap else w

                                    # Measure ONLY newly crossed indices [len(sav)..target) from cached tail_work_msgs
                                    prev_work_tail: list[Any] = tail_ckpt['tail_work_msgs']
                                    n_prev_work = len(prev_work_tail)
                                    can_fast_payback = True
                                    if target > w:
                                        s1: list[int] = st['sav']
                                        s2: list[int] = st['sav2']
                                        sizes: list[int] = st['bytes']
                                        if len(s1) < w or len(s2) < w or len(sizes) < w:
                                            can_fast_payback = False
                                        else:
                                            for key, skey, tier in (("sav", "seen1", 1), ("sav2", "seen2", 2)):
                                                sav_list: list[int] = st[key]
                                                seen_set: set[str] = st[skey]
                                                dummy = {'compressed': 0, 'dups': 0}
                                                for gi in range(len(sav_list), target):
                                                    idx_t = gi - w
                                                    m = prev_work_tail[idx_t] if idx_t < n_prev_work else work_delta[idx_t - n_prev_work]
                                                    d = 0
                                                    for _, _, _, c in _iter_tool_text_slots(m):
                                                        if len(c) < MIN_CHARS or c.startswith(_INGRESS_HEADERS) or c.startswith(("[=", "[~")):
                                                            continue
                                                        rew = _shrink(c, seen_set, blob_dir, dummy, tier=tier)
                                                        d += len(c.encode('utf-8', 'surrogatepass')) - len(rew.encode('utf-8', 'surrogatepass'))
                                                    if flags[3] == '1':
                                                        d += _assistant_prose_savings_bytes(m)
                                                    sav_list.append(max(0, d))
                                            for gi in range(len(sizes), min(prev_n, dn)):
                                                idx_t = gi - w
                                                m = prev_work_tail[idx_t] if idx_t < n_prev_work else work_delta[idx_t - n_prev_work]
                                                sizes.append(_msg_bytes(m))
                                            remaining = max(1, EXPECTED_REMAINING_TURNS)
                                            t2 = max(w2, _tier2_target(target))
                                            rent: dict[str, float] = st['rent']
                                            pending_rent: dict[str, float] = {}
                                            c_w = float(wire['c_w'])
                                            c_r = float(wire['c_r'])
                                            best_gain = 0.0
                                            will_advance = False
                                            for name, archive in (("staged", t2), ("direct", target)):
                                                boundary = w2 if archive > w2 else w
                                                old_savings = sum(s1[boundary:w])
                                                new_savings = sum(s2[boundary:archive]) + sum(s1[max(boundary, archive):target])
                                                delta_sav = new_savings - old_savings
                                                if delta_sav <= 0:
                                                    continue
                                                old_tail = sum(sizes[boundary:min(prev_n, len(sizes))]) - old_savings
                                                break_cost = (c_w - c_r) * old_tail - c_w * delta_sav
                                                per_turn = c_r * delta_sav
                                                nr = rent.get(name, 0.0) + per_turn
                                                pending_rent[name] = nr
                                                gain = remaining * per_turn - break_cost
                                                if gain > best_gain and nr >= break_cost:
                                                    best_gain = gain
                                                    will_advance = True
                                            if will_advance:
                                                return None, 'payback'
                                            rent.update(pending_rent)

                                    if can_fast_payback:
                                        pads: dict[int, tuple[int, str, str] | None] = st.setdefault('pad', {})
                                        for pk in [k for k in pads if k >= dn]:
                                            del pads[pk]
                                        padded = bool(tail_ckpt['tail_padded'])
                                        out_delta = work_delta
                                        if flags[2] != '0':
                                            for gi, rec in pads.items():
                                                if rec is None or gi < t_n:
                                                    continue
                                                rel_i = gi - t_n
                                                bidx, before, after = rec
                                                content = out_delta[rel_i].get('content') if isinstance(out_delta[rel_i], dict) else None
                                                if isinstance(content, list) and bidx < len(content):
                                                    blk = content[bidx]
                                                    if isinstance(blk, dict) and blk.get('content') == before:
                                                        out_delta = _cow_set_block(work_delta, None if out_delta is work_delta else out_delta, rel_i, bidx, after)
                                                        padded = True

                                        # Build safe rolling checkpoint at dn - 4 (immune to Claude Code moving cache_control on last 1-3 msgs)
                                        prev_chunks: tuple[bytes, ...] = tail_ckpt['rew_chunks']
                                        prev_rew_len: int = tail_ckpt['rew_bytes_len']
                                        new_safe_ckpt: dict[str, Any] | None = None
                                        if safe_rel > 0 and d_safe_snap and prev_rew_len <= 2 * 1024 * 1024:
                                            wrap_d = b'{"messages":[' + delta_slice[:int(d_rel_end)] + b']}'
                                            sa_s = ctypes.c_size_t(0)
                                            sa_e = ctypes.c_size_t(0)
                                            sp_e = ctypes.c_size_t(0)
                                            sn_m = ctypes.c_size_t(0)
                                            if _FAST_SCAN_LIB.json_locate_messages(
                                                wrap_d, len(wrap_d), safe_rel,
                                                ctypes.byref(sa_s), ctypes.byref(sa_e),
                                                ctypes.byref(sp_e), ctypes.byref(sn_m),
                                            ) and sp_e.value > sa_s.value and sn_m.value == len(delta_msgs):
                                                safe_raw_end = cur_t_end + 1 + (sp_e.value - sa_s.value)
                                                h_safe = h_full.copy()
                                                h_safe.update(mv[cur_t_end:safe_raw_end])
                                                if wire.get('noop') and refs_delta == 0 and not padded:
                                                    safe_chunks = (raw[cur_arr_start:safe_raw_end],)
                                                    safe_rew_len = safe_raw_end - cur_arr_start
                                                    safe_inner_len = safe_raw_end - cur_pref_end - 1
                                                    safe_blobs = tail_ckpt['tail_blob_texts']
                                                    safe_padded = False
                                                else:
                                                    sd_bytes = json.dumps(out_delta[:safe_rel], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
                                                    sd_inner = sd_bytes[1:-1]
                                                    safe_chunks = _append_rew_chunk(prev_chunks, sd_inner)
                                                    safe_rew_len = prev_rew_len + 1 + len(sd_inner)
                                                    safe_inner_len = tail_ckpt['tail_inner_len'] + 1 + len(sd_inner)
                                                    s_prev_blobs = tail_ckpt['tail_blob_texts']
                                                    s_added = [
                                                        blk['content']
                                                        for m in out_delta[:safe_rel]
                                                        for _, blk in _tool_text_blocks(m)
                                                        if 'blob:' in blk['content'] and blk['content'] not in s_prev_blobs
                                                    ]
                                                    safe_blobs = s_prev_blobs | frozenset(s_added) if s_added else s_prev_blobs
                                                    safe_padded = bool(tail_ckpt['tail_padded']) or any(
                                                        t_n <= gi < t_n + safe_rel and rec is not None for gi, rec in pads.items()
                                                    )
                                                sfs, sfam, sfld, srf, srefs = d_safe_snap[0]
                                                new_safe_ckpt = {
                                                    'tail_len': safe_raw_end - cur_arr_start,
                                                    'tail_end_sig': raw[max(cur_arr_start, safe_raw_end - 64):safe_raw_end],
                                                    'tail_n': t_n + safe_rel,
                                                    'orig_full_fp': h_safe.digest(),
                                                    'rew_chunks': safe_chunks,
                                                    'rew_bytes_len': safe_rew_len,
                                                    'tail_inner_len': safe_inner_len,
                                                    'tail_ref_seed': (sfs, sfam, sfld, srf),
                                                    'tail_refs_total': tail_ckpt['tail_refs_total'] + srefs,
                                                    'tail_elig': list(prev_elig) + new_elig[:safe_rel],
                                                    'tail_work_msgs': list(prev_work_tail) + list(work_delta[:safe_rel]),
                                                    'tail_blob_texts': safe_blobs,
                                                    'tail_padded': safe_padded,
                                                }
                                        elif tail_ckpt is _tc_primary and prev_rew_len <= 2 * 1024 * 1024:
                                            # Retain verified immutable prior primary checkpoint as safe fallback (zero byte copy!)
                                            new_safe_ckpt = dict(tail_ckpt)
                                            new_safe_ckpt['tail_elig'] = list(prev_elig)
                                            new_safe_ckpt['tail_work_msgs'] = list(prev_work_tail)

                                        if wire.get('noop') and refs_delta == 0 and not padded:
                                            # Zero-serialization fast path for unchanged warm_hold sessions
                                            h_full.update(mv[cur_t_end:d_arr_end])
                                            next_elig = list(prev_elig) + new_elig
                                            next_work_tail = list(prev_work_tail) + list(work_delta)
                                            fs_d, fam_d, fld_d, rf_d, _ = d_end_snap[0]
                                            noop_delta_slice = raw[cur_t_end + 1:d_arr_end]
                                            next_noop_chunks = _append_rew_chunk(prev_chunks, noop_delta_slice)
                                            wire['tail_ckpt'] = {
                                                'tail_len': d_arr_end - cur_arr_start,
                                                'tail_end_sig': raw[max(cur_arr_start, d_arr_end - 64):d_arr_end],
                                                'tail_n': dn,
                                                'orig_full_fp': h_full.digest(),
                                                'rew_chunks': next_noop_chunks,
                                                'rew_bytes_len': d_arr_end - cur_arr_start,
                                                'tail_inner_len': d_arr_end - cur_pref_end - 1,
                                                'tail_ref_seed': (fs_d, fam_d, fld_d, rf_d),
                                                'tail_refs_total': 0,
                                                'tail_elig': next_elig,
                                                'tail_work_msgs': next_work_tail,
                                                'tail_blob_texts': tail_ckpt['tail_blob_texts'],
                                                'tail_padded': False,
                                            }
                                            if new_safe_ckpt is not None:
                                                wire['safe_tail_ckpt'] = new_safe_ckpt
                                            st['n'] = dn
                                            st['ts'] = now_s
                                            st_out = dict(wire['st_base'])
                                            st_out['n'] = dn
                                            st_out['refs'] = 0
                                            st_out['padded'] = 0
                                            st_out['gov_mode'] = 'warm_hold'
                                            st_out['wire_splice'] = 1
                                            st_out['delta_tail_splice'] = 1
                                            return (raw, st_out), ''

                                        delta_bytes = json.dumps(out_delta, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
                                        prev_tail_len: int = tail_ckpt['tail_inner_len']
                                        if flags[2] != '0':
                                            last = dn - 1
                                            if last not in pads:
                                                pads[last] = None
                                                remaining = max(0, EXPECTED_REMAINING_TURNS)
                                                last_blocks = _tool_text_blocks(out_delta[-1])
                                                if remaining >= 1 and last_blocks:
                                                    bidx = last_blocks[-1][0] - 1
                                                    text = last_blocks[-1][1]['content']
                                                    orig_text = delta_msgs[-1]['content'][bidx].get('content')
                                                    if text != orig_text and _BLOB_FIRST_RE.search(text) is not None:
                                                        matched_prior = False
                                                        for gi, rec in pads.items():
                                                            if gi < last and rec is not None and rec[1] == text:
                                                                pads[last] = (bidx, text, rec[2])
                                                                out_delta = _cow_set_block(work_delta, None if out_delta is work_delta else out_delta, len(out_delta) - 1, bidx, rec[2])
                                                                delta_bytes = json.dumps(out_delta, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
                                                                padded = True
                                                                matched_prior = True
                                                                break
                                                        if not matched_prior and text in tail_ckpt['tail_blob_texts']:
                                                            matched_prior = True
                                                        if not matched_prior:
                                                            for rel_i in range(len(out_delta) - 1):
                                                                for _, prev_blk in _tool_text_blocks(out_delta[rel_i]):
                                                                    if prev_blk['content'] == text:
                                                                        matched_prior = True
                                                                        break
                                                                if matched_prior:
                                                                    break
                                                        if not matched_prior and not text.startswith('[='):
                                                            size = len(wire['rew_prefix_bytes']) + prev_tail_len + len(delta_bytes) + 2
                                                            lost = (size - 1) % CACHE_BLOCK
                                                            if lost > 0:
                                                                p = (-(size - 1)) % CACHE_BLOCK
                                                                c_w = float(wire['c_w'])
                                                                c_r = float(wire['c_r'])
                                                                if lost * (c_w - c_r) > p * (c_w + c_r * remaining):
                                                                    after = text + ' ' * p
                                                                    pads[last] = (bidx, text, after)
                                                                    out_delta = _cow_set_block(work_delta, None if out_delta is work_delta else out_delta, len(out_delta) - 1, bidx, after)
                                                                    delta_bytes = json.dumps(out_delta, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
                                                                    padded = True

                                        delta_inner = delta_bytes[1:-1]
                                        next_chunks = _append_rew_chunk(prev_chunks, delta_inner)
                                        next_rew_len = prev_rew_len + 1 + len(delta_inner)
                                        # Streaming O(delta_bytes) SHA-NI hash advance: reuses h_full already at cur_t_end!
                                        h_full.update(mv[cur_t_end:d_arr_end])
                                        prev_blobs: frozenset[str] = tail_ckpt['tail_blob_texts']
                                        added_blobs = [
                                            blk['content']
                                            for m in out_delta
                                            for _, blk in _tool_text_blocks(m)
                                            if 'blob:' in blk['content'] and blk['content'] not in prev_blobs
                                        ]
                                        next_blobs = prev_blobs | frozenset(added_blobs) if added_blobs else prev_blobs
                                        next_elig = list(prev_elig) + new_elig
                                        next_work_tail = list(prev_work_tail) + list(work_delta)
                                        fs_d, fam_d, fld_d, rf_d, _ = d_end_snap[0]
                                        total_refs = tail_ckpt['tail_refs_total'] + refs_delta
                                        wire['tail_ckpt'] = {
                                            'tail_len': d_arr_end - cur_arr_start,
                                            'tail_end_sig': raw[max(cur_arr_start, d_arr_end - 64):d_arr_end],
                                            'tail_n': dn,
                                            'orig_full_fp': h_full.digest(),
                                            'rew_chunks': next_chunks,
                                            'rew_bytes_len': next_rew_len,
                                            'tail_inner_len': prev_tail_len + 1 + len(delta_inner),
                                            'tail_ref_seed': (fs_d, fam_d, fld_d, rf_d),
                                            'tail_refs_total': total_refs,
                                            'tail_elig': next_elig,
                                            'tail_work_msgs': next_work_tail,
                                            'tail_blob_texts': next_blobs,
                                            'tail_padded': padded,
                                        }
                                        if new_safe_ckpt is not None:
                                            wire['safe_tail_ckpt'] = new_safe_ckpt
                                        st['n'] = dn
                                        st['ts'] = now_s
                                        spliced = b''.join((mv[:cur_arr_start], *next_chunks, mv[d_arr_end:]))
                                        st_out = dict(wire['st_base'])
                                        st_out['n'] = dn
                                        st_out['refs'] = total_refs
                                        st_out['padded'] = int(padded)
                                        st_out['gov_mode'] = 'warm_hold'
                                        st_out['wire_splice'] = 1
                                        st_out['delta_tail_splice'] = 1
                                        return (spliced, st_out), ''

        # Stage-1 fallback: O(1) 64-byte slice prefilter, then hardware SHA-NI SHA-256 auth on messages[0..w-1]
        p_sig: bytes | None = wire.get('prefix_end_sig')
        if p_sig is not None and mv[cur_pref_end - len(p_sig):cur_pref_end] != p_sig:
            return None, 'pref_sig'
        h_pref = hashlib.sha256(mv[cur_arr_start:cur_pref_end])
        if h_pref.digest() != wire['orig_fp']:
            return None, 'orig_fp'

        # Stage-1 fallback: Locate closing ']' of messages array by scanning tail [w..n-1] in C99 (GIL-free)
        tail_slice = raw[cur_pref_end + 1:]
        rel_end = _FAST_SCAN_LIB.json_find_array_end(tail_slice, len(tail_slice))
        if rel_end <= 0:
            return None, 'arr_end'
        arr_end = cur_pref_end + 1 + int(rel_end)
        has_1h_s1 = (raw.find(b'"1h"', 0, cur_arr_start) != -1) or (raw.find(b'"1h"', arr_end) != -1)
        if has_1h_s1 != wire['has_1h']:
            return None, 'ttl_1h'

        tail_msgs = json.loads(b'[' + tail_slice[:int(rel_end)] + b']')
        if not isinstance(tail_msgs, list) or not tail_msgs:
            return None, 'tail_json'
        n = w + len(tail_msgs)
        prev_n = int(st['n'])
        if n < prev_n:
            return None, 'shrink'

        # Incremental referencing ONLY on tail_msgs seeded from prefix state
        store = DiskBlobStore(blob_dir)
        refs_tail = 0
        work_tail = tail_msgs
        s1_end_snap: list[Any] = []
        s1_safe_rel = len(tail_msgs) - 4 if len(tail_msgs) >= 6 else 0
        s1_safe_snap: list[Any] = []
        if flags[0] != '0':
            work_tail, refs_tail = _reference_repeated_views(
                tail_msgs,
                store,
                start_msg_number=w + 1,
                seed_state=wire['ref_seed'],
                snapshot_at=(s1_safe_rel if s1_safe_rel > 0 else None),
                snapshot_out=(s1_safe_snap if s1_safe_rel > 0 else None),
                end_snapshot_out=s1_end_snap,
            )
        else:
            s1_end_snap.append(({}, {}, {}, {}, 0))
            if s1_safe_rel > 0:
                s1_safe_snap.append(({}, {}, {}, {}, 0))

        # Compute exact _keep_target from tail_msgs (safe when tail covers >= KEEP or exceeds KEEP_BYTES)
        kept = 0
        kept_bytes = 0
        tail_target_rel = 0
        reached_cap = False
        for rel_i in range(len(work_tail) - 1, -1, -1):
            eb = _eligible_chars(work_tail[rel_i])
            if kept >= KEEP_MIN and kept_bytes + eb > KEEP_BYTES:
                tail_target_rel = rel_i + 1
                reached_cap = True
                break
            kept += 1
            kept_bytes += eb
            if kept >= KEEP:
                tail_target_rel = rel_i
                reached_cap = True
                break
        if reached_cap:
            target = w + tail_target_rel
        else:
            # Tail alone has < KEEP messages and <= KEEP_BYTES -> target <= w (no advance possible)
            target = w

        # Check warm payback gate using ONLY pre-populated [0..w) + newly measured tail [w..target)
        mode = 'warm_hold'
        if target > w:
            s1: list[int] = st['sav']
            s2: list[int] = st['sav2']
            sizes: list[int] = st['bytes']
            if len(s1) < w or len(s2) < w or len(sizes) < w:
                return None, 'sav_short'  # fallback to full path to populate prefix vectors
            # Measure only new tail indices [len(s1)..target)
            for key, skey, tier in (("sav", "seen1", 1), ("sav2", "seen2", 2)):
                sav_list: list[int] = st[key]
                seen_set: set[str] = st[skey]
                dummy = {'compressed': 0, 'dups': 0}
                for gi in range(len(sav_list), target):
                    m = work_tail[gi - w]
                    d = 0
                    for _, _, _, c in _iter_tool_text_slots(m):
                        if len(c) < MIN_CHARS or c.startswith(_INGRESS_HEADERS) or c.startswith(("[=", "[~")):
                            continue
                        rew = _shrink(c, seen_set, blob_dir, dummy, tier=tier)
                        d += len(c.encode('utf-8', 'surrogatepass')) - len(rew.encode('utf-8', 'surrogatepass'))
                    if flags[3] == '1':
                        d += _assistant_prose_savings_bytes(m)
                    sav_list.append(max(0, d))
            for gi in range(len(sizes), min(prev_n, n)):
                sizes.append(_msg_bytes(work_tail[gi - w]))
            remaining = max(1, EXPECTED_REMAINING_TURNS)
            t2 = max(w2, _tier2_target(target))
            rent: dict[str, float] = st['rent']
            pending_rent: dict[str, float] = {}
            c_w = float(wire['c_w'])
            c_r = float(wire['c_r'])
            best_gain = 0.0
            will_advance = False
            for name, archive in (("staged", t2), ("direct", target)):
                boundary = w2 if archive > w2 else w
                old_savings = sum(s1[boundary:w])
                new_savings = sum(s2[boundary:archive]) + sum(s1[max(boundary, archive):target])
                delta = new_savings - old_savings
                if delta <= 0:
                    continue
                old_tail = sum(sizes[boundary:min(prev_n, len(sizes))]) - old_savings
                break_cost = (c_w - c_r) * old_tail - c_w * delta
                per_turn = c_r * delta
                nr = rent.get(name, 0.0) + per_turn
                pending_rent[name] = nr
                gain = remaining * per_turn - break_cost
                if gain > best_gain and nr >= break_cost:
                    best_gain = gain
                    will_advance = True
            if will_advance:
                return None, 'payback'
            rent.update(pending_rent)

        # Full in-splice O(1) tail alignment (zero abort & zero 1MB json.dumps!)
        pads: dict[int, tuple[int, str, str] | None] = st.setdefault('pad', {})
        for k in [pk for pk in pads if pk >= n]:
            del pads[k]
        padded = bool(wire['prefix_padded'])
        out_tail = work_tail
        if flags[2] != '0':
            for gi, rec in pads.items():
                if rec is None or gi < w:
                    continue
                rel_i = gi - w
                bidx, before, after = rec
                content = out_tail[rel_i].get('content') if isinstance(out_tail[rel_i], dict) else None
                if isinstance(content, list) and bidx < len(content):
                    blk = content[bidx]
                    if isinstance(blk, dict) and blk.get('content') == before:
                        out_tail = _cow_set_block(work_tail, None if out_tail is work_tail else out_tail, rel_i, bidx, after)
                        padded = True

        tail_bytes = json.dumps(out_tail, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        if flags[2] != '0':
            last = n - 1
            if last not in pads:
                pads[last] = None
                remaining = max(0, EXPECTED_REMAINING_TURNS)
                last_blocks = _tool_text_blocks(out_tail[-1])
                if remaining >= 1 and last_blocks:
                    bidx = last_blocks[-1][0] - 1
                    text = last_blocks[-1][1]['content']
                    orig_text = tail_msgs[-1]['content'][bidx].get('content')
                    if text != orig_text and _BLOB_FIRST_RE.search(text) is not None:
                        matched_prior = False
                        # Check prior padded records first (exact parity with _align_tail)
                        for gi, rec in pads.items():
                            if gi < last and rec is not None and rec[1] == text:
                                pads[last] = (bidx, text, rec[2])
                                out_tail = _cow_set_block(work_tail, None if out_tail is work_tail else out_tail, len(out_tail) - 1, bidx, rec[2])
                                tail_bytes = json.dumps(out_tail, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
                                padded = True
                                matched_prior = True
                                break
                        if not matched_prior and text in wire['prefix_blob_texts']:
                            matched_prior = True
                        if not matched_prior:
                            for rel_i in range(len(out_tail) - 1):
                                for _, prev_blk in _tool_text_blocks(out_tail[rel_i]):
                                    if prev_blk['content'] == text:
                                        matched_prior = True
                                        break
                                if matched_prior:
                                    break
                        if not matched_prior and not text.startswith('[='):
                            # Exact _wire_len(new[:w] + out_tail) in O(1) integer addition
                            size = len(wire['rew_prefix_bytes']) + len(tail_bytes) + 1
                            lost = (size - 1) % CACHE_BLOCK
                            if lost > 0:
                                p = (-(size - 1)) % CACHE_BLOCK
                                c_w = float(wire['c_w'])
                                c_r = float(wire['c_r'])
                                if lost * (c_w - c_r) > p * (c_w + c_r * remaining):
                                    after = text + ' ' * p
                                    pads[last] = (bidx, text, after)
                                    out_tail = _cow_set_block(work_tail, None if out_tail is work_tail else out_tail, len(out_tail) - 1, bidx, after)
                                    tail_bytes = json.dumps(out_tail, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
                                    padded = True

        st['n'] = n
        st['ts'] = now_s
        tail_inner = tail_bytes[1:-1]
        rew_pref_b = wire['rew_prefix_bytes']
        s1_chunks: tuple[bytes, ...] = (rew_pref_b, b',', tail_inner)
        s1_rew_len = len(rew_pref_b) + 1 + len(tail_inner)
        # Build safe Stage-2 checkpoint at n - 4 so rolling cache_control moves hit Stage-2 on next turn
        s1_safe_ckpt: dict[str, Any] | None = None
        if s1_safe_rel > 0 and s1_safe_snap and s1_rew_len <= 2 * 1024 * 1024:
            sa_s1 = ctypes.c_size_t(0)
            sa_e1 = ctypes.c_size_t(0)
            sp_e1 = ctypes.c_size_t(0)
            sn_m1 = ctypes.c_size_t(0)
            if _FAST_SCAN_LIB.json_locate_messages(
                raw, len(raw), w + s1_safe_rel,
                ctypes.byref(sa_s1), ctypes.byref(sa_e1),
                ctypes.byref(sp_e1), ctypes.byref(sn_m1),
            ) and sp_e1.value > cur_pref_end and sn_m1.value == n:
                safe_end1 = sp_e1.value
                h_s1_safe = h_pref.copy()
                h_s1_safe.update(mv[cur_pref_end:safe_end1])
                h_pref = h_s1_safe.copy()
                h_pref.update(mv[safe_end1:arr_end])
                safe_t_bytes = json.dumps(out_tail[:s1_safe_rel], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
                safe_t_inner = safe_t_bytes[1:-1]
                s1_safe_blobs = set(wire['prefix_blob_texts'])
                for m in out_tail[:s1_safe_rel]:
                    for _, blk in _tool_text_blocks(m):
                        if 'blob:' in blk['content']:
                            s1_safe_blobs.add(blk['content'])
                sfs1, sfam1, sfld1, srf1, srefs1 = s1_safe_snap[0]
                s1_safe_ckpt = {
                    'tail_len': safe_end1 - cur_arr_start,
                    'tail_end_sig': raw[max(cur_arr_start, safe_end1 - 64):safe_end1],
                    'tail_n': w + s1_safe_rel,
                    'orig_full_fp': h_s1_safe.digest(),
                    'rew_chunks': (rew_pref_b, b',', safe_t_inner),
                    'rew_bytes_len': len(rew_pref_b) + 1 + len(safe_t_inner),
                    'tail_inner_len': len(safe_t_inner),
                    'tail_ref_seed': (sfs1, sfam1, sfld1, srf1),
                    'tail_refs_total': wire['refs_prefix'] + srefs1,
                    'tail_elig': [_eligible_chars(m) for m in work_tail[:s1_safe_rel]],
                    'tail_work_msgs': list(work_tail[:s1_safe_rel]),
                    'tail_blob_texts': frozenset(s1_safe_blobs),
                    'tail_padded': bool(wire['prefix_padded']) or any(
                        w <= gi < w + s1_safe_rel and rec is not None for gi, rec in pads.items()
                    ),
                }
            else:
                h_pref.update(mv[cur_pref_end:arr_end])
        else:
            h_pref.update(mv[cur_pref_end:arr_end])
        s1_blob_texts = set(wire['prefix_blob_texts'])
        for m in out_tail:
            for _, blk in _tool_text_blocks(m):
                if 'blob:' in blk['content']:
                    s1_blob_texts.add(blk['content'])
        fs1, fam1, fld1, rf1, _ = s1_end_snap[0]
        wire['tail_ckpt'] = {
            'tail_len': arr_end - cur_arr_start,
            'tail_end_sig': raw[max(cur_arr_start, arr_end - 64):arr_end],
            'tail_n': n,
            'orig_full_fp': h_pref.digest(),
            'rew_chunks': s1_chunks,
            'rew_bytes_len': s1_rew_len,
            'tail_inner_len': len(tail_inner),
            'tail_ref_seed': (fs1, fam1, fld1, rf1),
            'tail_refs_total': wire['refs_prefix'] + refs_tail,
            'tail_elig': [_eligible_chars(m) for m in work_tail],
            'tail_work_msgs': work_tail,
            'tail_blob_texts': frozenset(s1_blob_texts),
            'tail_padded': padded,
        }
        if s1_safe_ckpt is not None:
            wire['safe_tail_ckpt'] = s1_safe_ckpt
        spliced = b''.join((mv[:cur_arr_start], *s1_chunks, mv[arr_end:]))
        st_out = dict(wire['st_base'])
        st_out['n'] = n
        st_out['refs'] = wire['refs_prefix'] + refs_tail
        st_out['padded'] = int(padded)
        st_out['gov_mode'] = mode
        st_out['wire_splice'] = 1
        return (spliced, st_out), ''


def _record_wire_prefix(
    raw: bytes,
    blob_dir: str,
    body: dict[str, Any],
    work_msgs: list[Any],
    new_msgs: list[Any],
    st_rew: dict[str, int],
    sess_st: dict[str, Any],
    w: int,
    w2: int,
    c_w: float,
    c_r: float,
    padded: bool,
    ref_snapshot: list[Any],
    end_ref_snapshot: list[Any] | None = None,
    *,
    noop_raw: bool = False,
    orig_msgs: list[Any] | None = None,
    enable_prose: bool = False,
    enable_tools: bool = False,
) -> bytes | None:
    """Record pre-serialized rewritten prefix bytes & BLAKE2b-192 wire fingerprint; return spliced body bytes."""
    if _FAST_SCAN_LIB is None or w <= 0 or w >= len(new_msgs) or len(raw) < 512:
        return None
    if not ref_snapshot:
        return None
    arr_start = ctypes.c_size_t(0)
    arr_end = ctypes.c_size_t(0)
    prefix_end = ctypes.c_size_t(0)
    n_msgs = ctypes.c_size_t(0)
    ok = _FAST_SCAN_LIB.json_locate_messages(
        raw, len(raw), w,
        ctypes.byref(arr_start), ctypes.byref(arr_end),
        ctypes.byref(prefix_end), ctypes.byref(n_msgs),
    )
    if not ok or prefix_end.value == 0 or n_msgs.value != len(new_msgs):
        return None
    if noop_raw:
        rew_prefix_inner = raw[arr_start.value:prefix_end.value]
        if len(rew_prefix_inner) > MAX_WIRE_PREFIX_BYTES:
            return None
    else:
        rew_prefix_full = json.dumps(new_msgs[:w], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        if len(rew_prefix_full) > MAX_WIRE_PREFIX_BYTES:
            return None
        rew_prefix_inner = rew_prefix_full[1:-1]
    ttl_s, _ = _detect_ttl_and_cw(body)
    sentinel: str | None = None
    prefix_blob_texts: set[str] = set()
    pads_snap = sess_st.get('pad', {})
    for i in range(w):
        m = new_msgs[i]
        if isinstance(m, dict) and isinstance(m.get('content'), list):
            rec_i = pads_snap.get(i)
            for j, blk in enumerate(m['content']):
                if isinstance(blk, dict) and isinstance(blk.get('content'), str):
                    txt = blk['content']
                    if sentinel is None and 'full original at ' in txt:
                        sentinel = txt.split('full original at ', 1)[1].split(']', 1)[0]
                    if 'blob:' in txt and (rec_i is None or rec_i[0] != j):
                        prefix_blob_texts.add(txt)
    first_s, family_s, folded_s, raw_family_s, refs_prefix = ref_snapshot[0]
    fp = _session_fp(body, work_msgs, blob_dir)
    mv_rec = memoryview(raw)
    a_start = arr_start.value
    p_end = prefix_end.value
    a_end = arr_end.value
    h_rec_pref = hashlib.sha256(mv_rec[a_start:p_end])
    has_1h = (raw.find(b'"1h"', 0, a_start) != -1) or (raw.find(b'"1h"', a_end) != -1)
    with sess_st['_lock']:
        # Pre-populate [0..w) savings & sizes so warm splice has full prefix vectors without re-parsing
        _measure_savings(work_msgs, sess_st, w, blob_dir, min_idx=w2, enable_prose=enable_prose)
        sizes: list[int] = sess_st['bytes']
        for i in range(len(sizes), w):
            sizes.append(0 if i < w2 else _msg_bytes(work_msgs[i]))
        pads = sess_st.get('pad', {})
        prefix_padded = any(k < w and v is not None for k, v in pads.items())
        sess_st['wire'] = {
            'w': w,
            'w2': w2,
            'blob_dir': blob_dir,
            'flags': _wire_flags(enable_prose=enable_prose, enable_tools=enable_tools),
            'pref_len': p_end - a_start,
            'prefix_end_sig': raw[max(a_start, p_end - 64):p_end],
            'orig_fp': h_rec_pref.digest(),
            'has_1h': has_1h,
            'rew_prefix_bytes': rew_prefix_inner,
            'ttl_s': ttl_s,
            'c_w': c_w,
            'c_r': c_r,
            'sentinel': sentinel,
            'prefix_blob_texts': frozenset(prefix_blob_texts),
            'ref_seed': (first_s, family_s, folded_s, raw_family_s),
            'refs_prefix': refs_prefix,
            'prefix_padded': prefix_padded,
            'noop': noop_raw,
            'st_base': dict(st_rew),
        }
    head_key = (blob_dir, raw[a_start:a_start + 256])
    with _wire_lock:
        prev_bucket = _wire_index.get(head_key) or []
        new_bucket = [(fp, sess_st)] + [(k, v) for k, v in prev_bucket if k != fp][:MAX_WIRE_BUCKET - 1]
        _wire_index[head_key] = new_bucket
        _wire_index.move_to_end(head_key)
        while len(_wire_index) > MAX_SESSIONS:
            _wire_index.popitem(last=False)
    safe_n = len(new_msgs) - 4
    s_tail_inner: bytes | None = None
    if noop_raw:
        tail_inner_len = a_end - p_end - 1
        rec_chunks: tuple[bytes, ...] = (rew_prefix_inner, b',', raw[p_end + 1:a_end])
        rec_rew_len = a_end - a_start
    elif end_ref_snapshot and orig_msgs is not None and safe_n > w + 1:
        # Single-pass split serialization: zero duplicate serialization AND shared chunks!
        s_tail_full = json.dumps(new_msgs[w:safe_n], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        s_tail_inner = s_tail_full[1:-1]
        r_tail_full = json.dumps(new_msgs[safe_n:], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        r_tail_inner = r_tail_full[1:-1]
        tail_inner_len = len(s_tail_inner) + 1 + len(r_tail_inner)
        rec_chunks = (rew_prefix_inner, b',', s_tail_inner, b',', r_tail_inner)
        rec_rew_len = len(rew_prefix_inner) + 1 + tail_inner_len
    else:
        tail_full = json.dumps(new_msgs[w:], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        tail_inner = tail_full[1:-1]
        tail_inner_len = len(tail_inner)
        rec_chunks = (rew_prefix_inner, b',', tail_inner)
        rec_rew_len = len(rew_prefix_inner) + 1 + tail_inner_len
    tail_ckpt: dict[str, Any] | None = None
    safe_tail_ckpt: dict[str, Any] | None = None
    if end_ref_snapshot:
        efs, efam, efld, erf, erefs = end_ref_snapshot[0]
        t_blobs = set(prefix_blob_texts)
        for m in new_msgs[w:]:
            for _, blk in _tool_text_blocks(m):
                if 'blob:' in blk['content']:
                    t_blobs.add(blk['content'])
        if orig_msgs is not None and safe_n > w + 1 and rec_rew_len <= 2 * 1024 * 1024:
            sa_s = ctypes.c_size_t(0)
            sa_e = ctypes.c_size_t(0)
            sp_e = ctypes.c_size_t(0)
            sn_m = ctypes.c_size_t(0)
            if _FAST_SCAN_LIB.json_locate_messages(
                raw, len(raw), safe_n,
                ctypes.byref(sa_s), ctypes.byref(sa_e),
                ctypes.byref(sp_e), ctypes.byref(sn_m),
            ) and sp_e.value > p_end and sn_m.value == len(new_msgs):
                safe_snap: list[Any] = []
                if os.environ.get('CQ_ACTIVE_REFS', '1') != '0':
                    _reference_repeated_views(
                        orig_msgs[w:safe_n],
                        DiskBlobStore(blob_dir),
                        start_msg_number=w + 1,
                        seed_state=(first_s, family_s, folded_s, raw_family_s),
                        end_snapshot_out=safe_snap,
                    )
                else:
                    safe_snap.append(({}, {}, {}, {}, 0))
                if safe_snap:
                    s_end = sp_e.value
                    h_safe = h_rec_pref.copy()
                    h_safe.update(mv_rec[p_end:s_end])
                    h_rec_pref = h_safe.copy()
                    h_rec_pref.update(mv_rec[s_end:a_end])
                    if noop_raw:
                        s_chunks: tuple[bytes, ...] = (rew_prefix_inner, b',', raw[p_end + 1:s_end])
                        s_rew_len = s_end - a_start
                        s_inner_len = s_end - p_end - 1
                    else:
                        if s_tail_inner is None:
                            s_tail_inner = json.dumps(new_msgs[w:safe_n], ensure_ascii=False, separators=(',', ':')).encode('utf-8')[1:-1]
                        s_inner_len = len(s_tail_inner)
                        s_chunks = (rew_prefix_inner, b',', s_tail_inner)
                        s_rew_len = len(rew_prefix_inner) + 1 + s_inner_len
                    s_blobs = set(prefix_blob_texts)
                    for m in new_msgs[w:safe_n]:
                        for _, blk in _tool_text_blocks(m):
                            if 'blob:' in blk['content']:
                                s_blobs.add(blk['content'])
                    sfs, sfam, sfld, srf, srefs = safe_snap[0]
                    safe_tail_ckpt = {
                        'tail_len': s_end - a_start,
                        'tail_end_sig': raw[max(a_start, s_end - 64):s_end],
                        'tail_n': safe_n,
                        'orig_full_fp': h_safe.digest(),
                        'rew_chunks': s_chunks,
                        'rew_bytes_len': s_rew_len,
                        'tail_inner_len': s_inner_len,
                        'tail_ref_seed': (sfs, sfam, sfld, srf),
                        'tail_refs_total': refs_prefix + srefs,
                        'tail_elig': [_eligible_chars(m) for m in work_msgs[w:safe_n]],
                        'tail_work_msgs': list(work_msgs[w:safe_n]),
                        'tail_blob_texts': frozenset(s_blobs),
                        'tail_padded': prefix_padded or any(
                            w <= gi < safe_n and rec is not None for gi, rec in pads_snap.items()
                        ),
                    }
        if safe_tail_ckpt is None:
            h_rec_pref.update(mv_rec[p_end:a_end])
        tail_ckpt = {
            'tail_len': a_end - a_start,
            'tail_end_sig': raw[max(a_start, a_end - 64):a_end],
            'tail_n': len(new_msgs),
            'orig_full_fp': h_rec_pref.digest(),
            'rew_chunks': rec_chunks,
            'rew_bytes_len': rec_rew_len,
            'tail_inner_len': tail_inner_len,
            'tail_ref_seed': (efs, efam, efld, erf),
            'tail_refs_total': erefs,
            'tail_elig': [_eligible_chars(m) for m in work_msgs[w:]],
            'tail_work_msgs': list(work_msgs[w:]),
            'tail_blob_texts': frozenset(t_blobs),
            'tail_padded': padded,
        }
    with sess_st['_lock']:
        sess_st['wire']['tail_ckpt'] = tail_ckpt
        if safe_tail_ckpt is not None:
            sess_st['wire']['safe_tail_ckpt'] = safe_tail_ckpt
    _evict_session_heavy_caches(float(sess_st.get('ts', time.time())), keep_fp=fp)
    return b''.join((mv_rec[:a_start], *rec_chunks, mv_rec[a_end:]))


def rewrite_body(
    raw: bytes,
    blob_dir: str,
    *,
    now_s: float | None = None,
    enable_prose: bool | None = None,
    enable_tools: bool | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Return the bytes to forward and stats. Raises on any problem; the caller then forwards raw."""
    ts = time.time() if now_s is None else float(now_s)
    prose_on = (os.environ.get('CQ_ACTIVE_PROSE', '0') == '1') if enable_prose is None else bool(enable_prose)
    tools_on = (os.environ.get('CQ_ACTIVE_TOOLS', '0') == '1') if enable_tools is None else bool(enable_tools)
    spliced = _try_wire_prefix_splice(raw, blob_dir, ts, enable_prose=prose_on, enable_tools=tools_on)
    if spliced is not None:
        return spliced

    # Sound GIL-free C99 zero-parse short-unique fast path (0 bytes JSON parse allocation!)
    if not tools_on and _FAST_SCAN_LIB is not None and _FAST_SCAN_LIB.json_short_skip_check(raw, len(raw), KEEP) == 1:
        return raw, {'skipped': 'short'}

    body = json.loads(raw)
    msgs = body.get('messages') if isinstance(body, dict) else None
    if not isinstance(msgs, list) or not msgs:
        return raw, {'skipped': 'short'}

    pruned_tools: list[dict[str, Any]] | None = None
    tools_meta: dict[str, Any] = {}
    if tools_on:
        pruned_tools, tools_meta = _prune_tools_monotonic(body, msgs, ts, blob_dir)

    # Zero-copy CoW prefix-stable backward references + single-pass ref_snap hint
    store = DiskBlobStore(blob_dir)
    work_msgs = msgs
    refs = 0
    hint_w = _keep_target(msgs)
    hint_snap: list[Any] = []
    end_snap: list[Any] = []
    if os.environ.get('CQ_ACTIVE_REFS', '1') != '0':
        work_msgs, refs = _reference_repeated_views(
            msgs, store, snapshot_at=(hint_w if hint_w > 0 else None), snapshot_out=hint_snap, end_snapshot_out=end_snap,
        )
    else:
        end_snap.append(({}, {}, {}, {}, 0))

    if len(work_msgs) <= KEEP and refs == 0:
        if pruned_tools is not None:
            body['tools'] = pruned_tools
            st_short: dict[str, Any] = {'n': len(work_msgs), 'w': 0, 'w2': 0, 'compressed': 0, 'dups': 0, 'refs': 0, 'padded': 0, 'gov_mode': 'short_tools'}
            st_short.update(tools_meta)
            return json.dumps(body, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), st_short
        return raw, {'skipped': 'short'}

    w_override: int | None = None
    w2_override = 0
    gov_mode = 'stateless'
    sess_st: dict[str, Any] | None = None
    c_w, c_r = 1.25, 0.10
    if os.environ.get('CQ_ACTIVE_CACHE_GOV', '1') != '0':
        w_override, w2_override, gov_mode, sess_st, c_w, c_r = _select_cache_aware_watermark(
            body, work_msgs, ts, blob_dir, enable_prose=prose_on,
        )

    new, st = _rewrite_messages_cached(
        work_msgs, blob_dir, sess_st, w_override, w2_override, enable_prose=prose_on,
    )
    padded = False
    if sess_st is not None:
        with sess_st['_lock']:
            new, padded = _align_tail(new, msgs, sess_st, c_w, c_r)

    st['refs'] = refs
    st['padded'] = int(padded)
    st['gov_mode'] = gov_mode
    if tools_meta:
        st.update(tools_meta)
    prose_changed = int(st.get('prose_compressed', 0)) > 0
    if st['compressed'] == 0 and st['dups'] == 0 and refs == 0 and not padded and not prose_changed and pruned_tools is None:
        if not tools_on and sess_st is not None and st['w'] > 0 and st['w'] < len(new):
            ref_snap_n: list[Any] = []
            if os.environ.get('CQ_ACTIVE_REFS', '1') != '0':
                if st['w'] == hint_w and hint_snap:
                    ref_snap_n = hint_snap
                else:
                    _reference_repeated_views(msgs[:st['w']], store, snapshot_at=st['w'], snapshot_out=ref_snap_n)
            else:
                ref_snap_n.append(({}, {}, {}, {}, 0))
            _record_wire_prefix(
                raw, blob_dir, body, work_msgs, new, st, sess_st,
                st['w'], st['w2'], c_w, c_r, False, ref_snap_n, end_snap,
                noop_raw=True, orig_msgs=msgs, enable_prose=prose_on, enable_tools=tools_on,
            )
        return raw, st

    # Populate wire-prefix splice cache & emit already-spliced bytes (zero duplicate prefix serialization!)
    if not tools_on and sess_st is not None and st['w'] > 0 and st['w'] < len(new):
        ref_snap: list[Any] = []
        if os.environ.get('CQ_ACTIVE_REFS', '1') != '0':
            if st['w'] == hint_w and hint_snap:
                ref_snap = hint_snap
            else:
                _reference_repeated_views(msgs[:st['w']], store, snapshot_at=st['w'], snapshot_out=ref_snap)
        else:
            ref_snap.append(({}, {}, {}, {}, 0))
        recorded = _record_wire_prefix(
            raw, blob_dir, body, work_msgs, new, st, sess_st,
            st['w'], st['w2'], c_w, c_r, padded, ref_snap, end_snap,
            orig_msgs=msgs, enable_prose=prose_on, enable_tools=tools_on,
        )
        if recorded is not None:
            return recorded, st

    body['messages'] = new
    if pruned_tools is not None:
        body['tools'] = pruned_tools
    return json.dumps(body, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), st
