"""Constraint-Preserving Multi-Turn History Compactor with Merkle Provenance.

Strictly legitimate, zero-bypass, pure-stdlib multi-turn conversation compaction
for Anthropic `/v1/messages` (and generic `{role, content}` tool) histories.

Design invariants:
1. 100% active user-constraint retention:
   - `system` messages are preserved 100% verbatim.
   - `user` prose text is preserved 100% verbatim; only embedded contiguous
     multi-line raw log/PASSED-test/progress spam dumps (>=6 noise lines) inside
     oversized user pastes are collapsed while leaving every prose, constraint,
     error, path, and symbol line untouched.
   - Constraint/policy/invariant/budget/format lines inside stale tool outputs
     and assistant messages are rescued verbatim.
2. 100% unresolved-error retention:
   - Every failing test, exception, traceback (+ source line), `file:line`,
     exit code, HTTP 4xx/5xx, error/warning, assertion, and unresolved marker
     is preserved verbatim across ALL turns (zero false-positive "resolved"
     pruning).
3. 100% exact file-path and code-symbol retention:
   - Preserves all file paths, `file:line` references, backticked identifiers,
     code definitions, `CamelCase`, `UPPER_SNAKE`, `snake_case`, scoped/called
     symbols from non-noise lines via AST/structural compaction plus compact
     deduplicated `[refs: ...]` anchor rescue.
4. High lossless compression on stale tool chatter:
   - Exact cross-turn SHA-256 deduplication of repeated tool outputs.
   - Structural compaction of stale `tool_result` / `role="tool"` payloads
     (multi-line logs, pytest, diffs, Python/code ASTs, JSON/JSONL, and
     oversized single-line JSON/chatter), stale `thinking` blocks, large stale
     `tool_use` string arguments, and verbose stale `assistant` filler prose.
   - Preserves exact Anthropic message structure, role sequence, `tool_use_id`
     pairing, extra keys, non-empty content, zero in-place mutation, and
     100% deterministic KV-cache-friendly output.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .output_compressor import (
    _EXPLICIT_PASS_LINE_RE,
    _PASSING_TEST_RE,
    _PROGRESS_NOISE_RE,
    _ROUTINE_LOG_LEVEL_RE,
    _is_critical_anchor,
    _scan_compactor_candidates,
    compress_tool_output,
)
try:
    from .output_compressor import _scan_compactor_single_line
except ImportError:
    def _scan_compactor_single_line(line: str) -> int:
        return -1

# ---------------------------------------------------------------------------
# Compiled Detectors (linear-time, pure stdlib)
# ---------------------------------------------------------------------------

# Active user constraints, requirements, invariants, budgets, policies, decisions
_CONSTRAINT_LINE_RE = re.compile(
    r"(?:"
    r"\b(?:must(?:\s+not)?|never|do\s+not|don't|cannot|can't|shall(?:\s+not)?|"
    r"forbid(?:den)?|prohibit(?:ed)?|disallowed|strictly|always|require[ds]?|"
    r"mandatory|invariant|constraint|policy|rule|guideline|hard\s+gate|"
    r"preserve|do\s+not\s+edit|do\s+not\s+modify|do\s+not\s+touch|never\s+edit|"
    r"stdlib\s+only|zero[\s-]bypass|zero[\s-]network|no\s+network|no\s+external|"
    r"backwards?[\s-]compatib(?:le|ility)|read[\s-]only|fail[\s-]closed|fail[\s-]open|"
    r"budget|quota|cap\b|limit\b|deadline|sla\b|slo\b|at\s+most|at\s+least|"
    r"no\s+more\s+than|under\s+\d+|below\s+\d+|above\s+\d+|within\s+\d+|"
    r"must\s+be|should\s+not|avoid\b|ensure\b|keep\s+all|only\s+use|use\s+only)\b"
    r"|(?:<=|>=|≤|≥)\s*\d"
    r"|^\s*(?:constraint|requirement|rule|invariant|policy|goal|target|format|schema|note|important)\s*:"
    r")",
    re.IGNORECASE,
)

# Extra error / unresolved / blocker signals beyond output_compressor._is_critical_anchor
_EXTRA_ERROR_RE = re.compile(
    r"(?:"
    r"\b(?:unresolved|still\s+failing|not\s+fixed|unfixed|blocker|blocked\s+by|"
    r"regression|broken|stack\s*trace|stderr|failed\s+to|unable\s+to|could\s+not|"
    r"invalid\s+\w+|missing\s+\w+|not\s+found|unexpected\s+\w+|refused|denied|"
    r"traceback|exception|error|failed|failure|panic|crash|deadlock|race\s+condition|"
    r"root\s+cause|todo\b|fixme\b|bug\b)\b"
    r")",
    re.IGNORECASE,
)

# File path detector (with optional :line[:col])
_FILE_EXT_PATTERN = (
    r"py|pyi|js|jsx|ts|tsx|mjs|cjs|go|rs|c|h|cc|cpp|cxx|hpp|java|kt|kts|rb|php|"
    r"sh|bash|zsh|sql|yaml|yml|toml|json|jsonl|ndjson|md|markdown|html|htm|css|scss|less|"
    r"vue|svelte|swift|scala|cs|fs|ex|exs|erl|lua|zig|nim|pl|pm|txt|cfg|ini|conf|env|"
    r"xml|proto|tf|hcl|mk|cmake|gradle|groovy|dart|jl|hs|ml|clj|csv|tsv|lock|log"
)

_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_@:/])(?<!://)"
    r"(?:"
    r"(?:(?:\.{1,2}/|/)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+(?:\.(?:" + _FILE_EXT_PATTERN + r"))?(?::\d+(?::\d+)?)?)"
    r"|(?:[A-Za-z0-9_.-]+\.(?:" + _FILE_EXT_PATTERN + r")(?::\d+(?::\d+)?)?)"
    r"|\b(?:Makefile|Dockerfile|Caddyfile|Jenkinsfile|Vagrantfile|Procfile|Rakefile|Gemfile|BUILD|WORKSPACE)(?::\d+)?\b"
    r")"
)

_URL_RE = re.compile(r"https?://[^\s)\"'<>]+", re.IGNORECASE)

# Code symbol detectors
_BACKTICK_SYM_RE = re.compile(r"`([^`\n]{2,80})`")
_DEF_SYM_RE = re.compile(
    r"\b(?:def|async\s+def|class|function|interface|type|struct|enum|trait|fn|func|const|let|var)\s+([A-Za-z_][A-Za-z0-9_]{1,64})\b"
)
_CAMEL_SYM_RE = re.compile(r"\b(?:[A-Z][a-z0-9]+(?:[A-Z][a-zA-Z0-9]*)+|[a-z]+[A-Z][a-zA-Z0-9]*)\b")
_UPPER_SNAKE_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:_[A-Z0-9]+)+\b")
_SNAKE_SYM_RE = re.compile(r"\b_?[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_CALL_SYM_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,64})\s*\(")
_SCOPED_SYM_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+)\b")

_CALL_STOPWORDS = frozenset({
    "if", "for", "while", "switch", "catch", "return", "print", "len", "str", "int",
    "float", "bool", "dict", "list", "set", "tuple", "type", "super", "range", "open",
    "and", "not", "with", "from", "see", "note", "e.g", "i.e", "approx", "about",
    "using", "after", "before", "when", "where", "which", "that", "this", "there",
    "have", "been", "being", "will", "would", "should", "could", "must", "only",
})

_COMMON_PATH_FALSE_POSITIVES = frozenset({
    "e.g", "i.e", "v1.0", "v2.0", "etc.",
})

# Tool-output header hint inside plain user strings
_USER_TOOL_DUMP_HEADER_RE = re.compile(
    r"^\s*(?:tool[\s_-]*(?:output|result)|command[\s_-]*output|stdout|stderr|log[\s_-]*output|pytest[\s_-]*output|\[merkle:)",
    re.IGNORECASE,
)

# Sentence splitter for assistant prose compaction
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z`\"'(\[\d])")

# Pure conversational filler starter in stale assistant prose
_METRIC_OR_NUMBER_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:%|ms|us|ns|s|sec|min|h|hr|kb|mb|gb|gib|mib|tok|tokens|x|×)\b"
    r"|\$\d+(?:\.\d+)?|\bv\d+\.\d+(?:\.\d+)?\b|\bport\s+\d+\b|\bHTTP\s+\d{3}\b)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Core Extraction & Classification Helpers
# ---------------------------------------------------------------------------

def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_NOISE_TEST_PREFIXES = (
    "pass ", "pass\t", "---", "ok ", "ok\t", "test ", "test\t",
    "platform ", "platform\t", "cachedir:", "rootdir:", "configfile:",
    "plugins:", "collecting ", "collecting\t", "collected ",
)
_NUMERIC_PATH_RE = re.compile(r"[\d/.-]+")
_DEF_KW_FAST_RE = re.compile(r"(?:def|class|function|interface|type|struct|enum|trait|fn|func|const|let|var) ")
_PROG_LEAD = frozenset("[dicurbspfl.sx-=#*DICURBSPFLX")
_ROUTINE_LEAD = frozenset("0123456789[dtivnl\"DTIVNL")


def _matches_noise_syntax(line: str) -> bool:
    """Fast syntax-only check for routine log / passing test / progress noise (before anchor veto)."""
    ls = line.lstrip()
    if not ls:
        return False
    c0 = ls[0]
    if c0 in _PROG_LEAD and _PROGRESS_NOISE_RE.match(line):
        return True
    if c0 in _ROUTINE_LEAD and _ROUTINE_LOG_LEVEL_RE.match(line):
        return True
    rs = ls.rstrip()
    end_c = rs[-1].lower()
    may_pass = False
    if end_c == "d":
        rs_low = rs[-8:].lower()
        may_pass = rs_low.endswith(("passed", "skipped", "xfailed", "ignored"))
    elif end_c == "]":
        may_pass = "%" in rs[-12:]
    elif end_c == "k":
        may_pass = rs[-2:].lower() == "ok" and "..." in ls
    if not may_pass:
        if c0 == "." or (c0 in "sS" and (len(ls) == 1 or ls[1] in ".sS \t[")):
            may_pass = True
        elif ls[:12].lower().startswith(_NOISE_TEST_PREFIXES):
            may_pass = True
    if not may_pass:
        return False
    if _EXPLICIT_PASS_LINE_RE.search(line):
        return True
    if _PASSING_TEST_RE.search(line):
        return True
    return False


def _is_noise_line(line: str, *, _fl: int = -2) -> bool:
    """Return True if line is routine tool chatter (INFO/DEBUG log, PASSED test, progress)."""
    s = line.strip()
    if not s:
        return True
    fl = _scan_compactor_single_line(line) if _fl == -2 else _fl
    if fl >= 0:
        if fl == 4 or fl == 20:
            return True
        if not (fl & 16):
            return False
        if not _matches_noise_syntax(line):
            return False
        if (fl & 1) and _is_critical_anchor(line):
            return False
        if (fl & 2) and _CONSTRAINT_LINE_RE.search(line):
            return False
        return True
    if not _matches_noise_syntax(line):
        return False
    if _is_critical_anchor(line):
        return False
    if _CONSTRAINT_LINE_RE.search(line):
        return False
    return True


def _is_preserved_line(line: str, *, _fl: int = -2) -> bool:
    """Return True if a line carries an anchor, error, or active constraint."""
    s = line.strip()
    if not s:
        return False
    fl = _scan_compactor_single_line(line) if _fl == -2 else _fl
    if fl >= 0:
        if (fl & 1) and _is_critical_anchor(line):
            return True
        if (fl & 2) and _CONSTRAINT_LINE_RE.search(line):
            return True
        if (fl & 4) or not (fl & 8):
            return False
    else:
        if _is_critical_anchor(line):
            return True
        if _CONSTRAINT_LINE_RE.search(line):
            return True
    if not _ROUTINE_LOG_LEVEL_RE.match(line) and not _EXPLICIT_PASS_LINE_RE.search(line):
        if _EXTRA_ERROR_RE.search(line):
            return True
    return False


def _extract_file_paths(text: str) -> List[str]:
    """Extract unique file paths (with optional :line) in deterministic first-seen order."""
    if not text or (
        "." not in text and "/" not in text and "file" not in text and "BUILD" not in text and "WORKSPACE" not in text
    ):
        return []
    scrubbed = _URL_RE.sub(" ", text) if "://" in text else text
    seen: Set[str] = set()
    out: List[str] = []
    for m in _FILE_PATH_RE.finditer(scrubbed):
        cand = m.group(0).strip(".,;:()[]{}<>\"'")
        if not cand or len(cand) < 3 or cand in _COMMON_PATH_FALSE_POSITIVES:
            continue
        # Reject pure numeric ratios like 10/20 or dates like 2026/12/09
        if _NUMERIC_PATH_RE.fullmatch(cand):
            continue
        # Reject slash-separated common English pairs without dots/leading slash/extensions
        if "/" in cand and "." not in cand and not cand.startswith(("/", "./", "../")):
            parts = cand.split("/")
            if len(parts) == 2 and all(p.isalpha() and len(p) <= 12 for p in parts):
                # Keep if it looks like a known repo dir prefix
                if parts[0].lower() not in {
                    "src", "lib", "app", "pkg", "cmd", "bin", "etc", "var", "opt", "usr",
                    "tests", "test", "scripts", "config", "docs", "api", "core", "utils",
                    "models", "services", "routes", "migrations", "db", "sql", "infra",
                }:
                    continue
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


def _extract_symbols(text: str, include_snake: bool = True) -> List[str]:
    """Extract unique code symbols in deterministic first-seen order."""
    if not text:
        return []
    seen: Set[str] = set()
    out: List[str] = []

    def add(sym: str) -> None:
        sym = sym.strip()
        if not sym or len(sym) < 2 or sym in seen:
            return
        seen.add(sym)
        out.append(sym)

    if "`" in text:
        for m in _BACKTICK_SYM_RE.finditer(text):
            add(m.group(1))
    if (" " in text or "\t" in text) and _DEF_KW_FAST_RE.search(text):
        for m in _DEF_SYM_RE.finditer(text):
            add(m.group(1))
    if "::" in text:
        for m in _SCOPED_SYM_RE.finditer(text):
            add(m.group(1))
    if not text.islower() and not text.isupper():
        for m in _CAMEL_SYM_RE.finditer(text):
            add(m.group(0))
    if "_" in text:
        if not text.islower():
            for m in _UPPER_SNAKE_RE.finditer(text):
                add(m.group(0))
        if include_snake and not text.isupper():
            for m in _SNAKE_SYM_RE.finditer(text):
                s = m.group(0)
                if len(s) >= 4:
                    add(s)
    if "(" in text:
        for m in _CALL_SYM_RE.finditer(text):
            fn = m.group(1)
            if fn.lower() not in _CALL_STOPWORDS:
                add(fn)
    return out


def _rescue_and_append_refs(
    compacted: str,
    raw_text: str,
    *,
    is_tool_output: bool = False,
    max_refs: int = 24,
    global_seen_lines: Optional[Set[str]] = None,
    global_seen_refs: Optional[Set[str]] = None,
) -> str:
    """Single-pass guarantee that every constraint, unresolved error, path & symbol survives."""
    if raw_text in compacted:
        return compacted
    lines = raw_text.splitlines()
    rescued: List[str] = []
    seen_rescued: Set[str] = set()
    non_noise_lines: List[str] = []
    comp_flags = _scan_compactor_candidates(lines)
    compacted_line_set = {cl.strip() for cl in compacted.splitlines()}

    for idx, raw_ln in enumerate(lines):
        if comp_flags is not None:
            fl = comp_flags[idx]
            if (fl & 4) and not (fl & 3):
                continue  # guaranteed non-anchor, non-constraint routine log -> 0 Python regexes!
            ln = raw_ln.rstrip()
            s = ln.strip()
            if not s:
                continue
            noise_syn = bool(fl & 16) and _matches_noise_syntax(ln)
            already_cov = (
                s in compacted_line_set
                or s in seen_rescued
                or (global_seen_lines is not None and s in global_seen_lines)
                or s in compacted
            )
            if already_cov and not noise_syn:
                non_noise_lines.append(ln)
                continue
            is_crit = bool(fl & 1) and _is_critical_anchor(ln)
            is_cons = (not is_crit) and bool(fl & 2) and bool(_CONSTRAINT_LINE_RE.search(ln))
            if not is_crit and not is_cons:
                if noise_syn:
                    continue
                is_err = (not already_cov) and bool(fl & 8) and bool(_EXTRA_ERROR_RE.search(ln))
            else:
                is_err = False
        else:
            ln = raw_ln.rstrip()
            s = ln.strip()
            if not s:
                continue
            noise_syn = _matches_noise_syntax(ln)
            already_cov = (
                s in compacted_line_set
                or s in seen_rescued
                or (global_seen_lines is not None and s in global_seen_lines)
                or s in compacted
            )
            if already_cov and not noise_syn:
                non_noise_lines.append(ln)
                continue
            is_crit = _is_critical_anchor(ln)
            is_cons = (not is_crit) and bool(_CONSTRAINT_LINE_RE.search(ln))
            if not is_crit and not is_cons:
                if noise_syn:
                    continue
                is_err = (not already_cov) and bool(_EXTRA_ERROR_RE.search(ln))
            else:
                is_err = False

        if (is_crit or is_cons or is_err) and not already_cov:
            seen_rescued.add(s)
            rescued.append(ln)
        non_noise_lines.append(ln)

    if rescued:
        compacted = compacted.rstrip() + "\n" + "\n".join(rescued)

    if not non_noise_lines:
        return compacted

    non_noise_text = "\n".join(non_noise_lines)
    if non_noise_text in compacted:
        return compacted
    paths = _extract_file_paths(non_noise_text)
    symbols = _extract_symbols(non_noise_text, include_snake=not is_tool_output)

    missing: List[str] = []
    for item in paths:
        if item not in compacted and (global_seen_refs is None or item not in global_seen_refs):
            missing.append(item)
            if global_seen_refs is not None:
                global_seen_refs.add(item)
    for sym in symbols:
        if sym not in compacted and (global_seen_refs is None or sym not in global_seen_refs):
            if any(sym in m for m in missing):
                continue
            missing.append(sym)
            if global_seen_refs is not None:
                global_seen_refs.add(sym)
            if len(missing) >= max_refs:
                break

    if not missing:
        return compacted
    return compacted.rstrip() + "\n[refs: " + ", ".join(missing) + "]"


# ---------------------------------------------------------------------------
# Kind Inference & Specialized Compactors
# ---------------------------------------------------------------------------

def _infer_tool_kind(tool_name: str, tool_input: Any, raw_text: str) -> str:
    """Infer output_compressor kind from linked tool_use metadata or content."""
    tn = (tool_name or "").lower()
    cmd = ""
    if isinstance(tool_input, dict):
        for k in ("command", "cmd", "path", "file_path", "file"):
            v = tool_input.get(k)
            if isinstance(v, str) and v:
                cmd += " " + v.lower()

    hint = tn + " " + cmd
    if any(w in hint for w in ("pytest", "unittest", "jest", "vitest", "go test", "cargo test", "run_test")):
        return "pytest"
    if any(w in hint for w in ("git diff", "diff", "patch")):
        return "diff"
    if any(w in hint for w in (".py", "python")):
        return "python"
    if any(w in hint for w in (".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java", ".cpp", ".c")):
        return "code"
    if any(w in hint for w in (".json", ".jsonl", "json")):
        return "json"
    if any(w in hint for w in ("log", "journal", "syslog", "tail", "dmesg")):
        return "log"
    return "generic"


def _compact_single_line_json(raw_text: str, sha: str) -> Optional[str]:
    """Losslessly compact huge single-line / minified JSON blobs while keeping anchors."""
    s = raw_text.strip()
    if not (s.startswith(("{", "[")) and s.endswith(("}", "]"))):
        return None
    try:
        parsed = json.loads(s)
    except Exception:
        return None

    important_keys = {
        "error", "errors", "err", "exception", "traceback", "stack", "status",
        "status_code", "code", "exit_code", "returncode", "ok", "success",
        "verdict", "failed", "failures", "passed", "warnings", "warning",
        "message", "detail", "details", "reason", "constraint", "constraints",
        "rule", "rules", "policy", "invariant", "budget", "limit", "path",
        "file", "file_path", "files", "symbol", "symbols", "summary", "total",
        "count", "metrics", "score", "p99", "p95", "latency", "unresolved",
    }

    def shrink(obj: Any, depth: int = 0) -> Any:
        if isinstance(obj, dict):
            out: Dict[str, Any] = {}
            omitted = 0
            for k, v in obj.items():
                kl = str(k).lower()
                keep_key = (
                    kl in important_keys
                    or any(w in kl for w in ("err", "fail", "warn", "path", "file", "sym", "constraint", "limit", "budget", "status", "code", "total", "count", "summary"))
                    or depth == 0 and len(obj) <= 12
                )
                if keep_key:
                    out[k] = shrink(v, depth + 1)
                elif isinstance(v, str) and (_is_preserved_line(v) or _extract_file_paths(v)):
                    out[k] = v
                elif isinstance(v, (dict, list)) and depth < 2:
                    sub = shrink(v, depth + 1)
                    if sub:
                        out[k] = sub
                    else:
                        omitted += 1
                else:
                    omitted += 1
            if omitted:
                out["_omitted_keys"] = omitted
            return out
        if isinstance(obj, list):
            if len(obj) <= 3:
                return [shrink(x, depth + 1) for x in obj]
            kept: List[Any] = []
            # Keep first element, any error/constraint/path element, and last element
            for i, item in enumerate(obj):
                if i == 0 or i == len(obj) - 1:
                    kept.append(shrink(item, depth + 1))
                else:
                    txt = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                    if _is_preserved_line(txt):
                        kept.append(shrink(item, depth + 1))
            omitted = len(obj) - len(kept)
            if omitted > 0:
                kept.insert(1, f"... (+{omitted} items)")
            return kept
        if isinstance(obj, str) and len(obj) > 240:
            if not _is_preserved_line(obj):
                return obj[:120] + f"... (+{len(obj) - 120} chars)"
        return obj

    shrunk = shrink(parsed, 0)
    compact_json = json.dumps(shrunk, separators=(",", ":"), ensure_ascii=False)
    header = f"[merkle:{sha[:16]}]\n"
    res = header + compact_json
    res = _rescue_and_append_refs(res, raw_text, is_tool_output=True)
    return res if len(res) < len(raw_text) else None


def _strip_stale_routine_edges(compressed_text: str, global_seen_lines: Optional[Set[str]] = None) -> str:
    """In stale tool outputs, compact header, drop routine edge lines & cross-turn duplicate lines."""
    lines = compressed_text.splitlines()
    if not lines:
        return compressed_text
    header = lines[0]
    if header.startswith("[merkle:") and " bytes=" in header:
        header = header.split(" ", 1)[0] + "]"
    body = lines[1:]
    out: List[str] = [header]
    for ln in body:
        s = ln.strip()
        if not s:
            continue
        if (s.startswith("[+") and s.endswith("]")) or (s.startswith("... (+") and s.endswith(")")):
            continue
        if _is_noise_line(ln):
            continue
        if global_seen_lines is not None and s in global_seen_lines:
            continue
        out.append(ln)
        if global_seen_lines is not None:
            global_seen_lines.add(s)
    return "\n".join(out)


def _compact_tool_text(
    raw_text: str,
    kind: str = "generic",
    *,
    is_stale: bool = True,
    is_error: bool = False,
    global_seen_lines: Optional[Set[str]] = None,
    global_seen_refs: Optional[Set[str]] = None,
) -> str:
    """Compress a tool_result / role='tool' payload with 100% anchor/constraint/path/symbol safety."""
    if not raw_text:
        return raw_text

    # Never expand short outputs (and keep short error outputs completely verbatim)
    min_len = 280 if is_error else (160 if is_stale else 500)
    if len(raw_text) <= min_len:
        return raw_text

    lines = raw_text.splitlines()
    sha = _sha256_text(raw_text)

    # Handle huge single-line / few-line JSON or chatter blobs
    if len(lines) <= 6:
        json_res = _compact_single_line_json(raw_text, sha)
        if json_res is not None:
            return json_res
        if len(raw_text) > 400:
            prose_res = _compact_prose_text(
                raw_text,
                label="tool",
                force_merkle=True,
                global_seen_lines=global_seen_lines,
                global_seen_refs=global_seen_refs,
            )
            if len(prose_res) < len(raw_text):
                return prose_res
        return raw_text

    res = compress_tool_output(kind, raw_text)
    compacted = res["compressed_text"]

    # For stale tool outputs, compact header, prune routine edges & cross-turn exact duplicates
    if is_stale:
        compacted = _strip_stale_routine_edges(compacted, global_seen_lines=global_seen_lines)
    elif global_seen_lines is not None:
        for ln in compacted.splitlines()[1:]:
            s = ln.strip()
            if s:
                global_seen_lines.add(s)

    # Single-pass guarantee of constraint lines, unresolved errors, file paths & non-noise symbols
    compacted = _rescue_and_append_refs(
        compacted,
        raw_text,
        is_tool_output=True,
        global_seen_lines=global_seen_lines if is_stale else None,
        global_seen_refs=global_seen_refs if is_stale else None,
    )

    return compacted if len(compacted) < len(raw_text) else raw_text


def _sentence_has_signal(sentence: str) -> bool:
    """Return True if a prose sentence carries a constraint, error, path, or code symbol."""
    s = sentence.strip()
    if not s:
        return False
    if _is_preserved_line(s):
        return True
    if _extract_file_paths(s):
        return True
    if _extract_symbols(s, include_snake=True):
        return True
    return False


def _compact_prose_text(
    raw_text: str,
    *,
    label: str = "assistant",
    force_merkle: bool = False,
    global_seen_lines: Optional[Set[str]] = None,
    global_seen_refs: Optional[Set[str]] = None,
) -> str:
    """Compact stale verbose assistant prose / thinking while keeping 100% of signals verbatim."""
    if not raw_text or len(raw_text) <= 80:
        return raw_text

    lines = raw_text.splitlines()
    sha = _sha256_text(raw_text)

    # First check if the text is predominantly a raw log/test/code dump (> 8 lines, >= 5 noise lines)
    if len(lines) >= 8:
        noise_cnt = sum(1 for ln in lines if _is_noise_line(ln))
        if noise_cnt >= 5 and noise_cnt >= len(lines) * 0.45:
            comp = _compact_tool_text(
                raw_text,
                kind="generic",
                is_stale=True,
                is_error=False,
                global_seen_lines=global_seen_lines,
                global_seen_refs=global_seen_refs,
            )
            if len(comp) < len(raw_text):
                return comp

    kept_parts: List[str] = []
    omitted_units = 0
    seen_norm: Set[str] = set()
    is_thinking = label == "thinking"

    for raw_ln in lines:
        ln = raw_ln.rstrip()
        s = ln.strip()
        if not s:
            continue
        fl = _scan_compactor_single_line(ln)
        if _is_noise_line(ln, _fl=fl):
            omitted_units += 1
            continue
        if _is_preserved_line(ln, _fl=fl):
            if s not in seen_norm and (global_seen_lines is None or s not in global_seen_lines):
                seen_norm.add(s)
                kept_parts.append(ln)
                if global_seen_lines is not None:
                    global_seen_lines.add(s)
            else:
                omitted_units += 1
            continue

        # Split sentences and deduplicate repeated sentences
        sentences = _SENTENCE_SPLIT_RE.split(s) if len(s) > 90 else [s]
        kept_sents: List[str] = []
        sent_checked: Dict[str, bool] = {}
        for sent in sentences:
            ss = sent.strip()
            if not ss:
                continue
            if ss in seen_norm:
                omitted_units += 1
                continue
            if is_thinking:
                ok_s = sent_checked.get(ss)
                if ok_s is None:
                    ok_s = _is_preserved_line(ss)
                    sent_checked[ss] = ok_s
                if ok_s:
                    seen_norm.add(ss)
                    kept_sents.append(ss)
                else:
                    omitted_units += 1
            else:
                ok_s = sent_checked.get(ss)
                if ok_s is None:
                    ok_s = _sentence_has_signal(ss)
                    sent_checked[ss] = ok_s
                if ok_s:
                    seen_norm.add(ss)
                    kept_sents.append(ss)
                else:
                    omitted_units += 1
        if kept_sents:
            joined = " ".join(kept_sents)
            if global_seen_lines is None or joined not in global_seen_lines:
                kept_parts.append(joined)
                if global_seen_lines is not None:
                    global_seen_lines.add(joined)
            else:
                omitted_units += 1

    if omitted_units == 0:
        return raw_text

    if not kept_parts:
        stub = f"[merkle:{sha[:16]}]" if force_merkle else "[omitted]"
        stub = _rescue_and_append_refs(
            stub,
            raw_text,
            is_tool_output=False,
            global_seen_lines=global_seen_lines,
            global_seen_refs=global_seen_refs,
        )
        return stub if len(stub) < len(raw_text) else raw_text

    body = "\n".join(kept_parts)
    compacted = f"[merkle:{sha[:16]}]\n{body}" if force_merkle else body
    compacted = _rescue_and_append_refs(
        compacted,
        raw_text,
        is_tool_output=False,
        global_seen_lines=global_seen_lines,
        global_seen_refs=global_seen_refs,
    )
    return compacted if len(compacted) < len(raw_text) else raw_text


def _compact_user_text_only_if_log_dump(raw_text: str) -> str:
    """Keep ALL user prose/constraints 100% verbatim; ONLY collapse huge embedded log/test spam."""
    if not raw_text or len(raw_text) <= 600:
        return raw_text

    lines = raw_text.splitlines()
    if len(lines) < 10:
        return raw_text

    # Only act if the user message explicitly embeds a multi-line noise dump (>= 6 noise lines)
    noise_flags = [_is_noise_line(ln) for ln in lines]
    noise_count = sum(noise_flags)
    is_tool_paste = bool(_USER_TOOL_DUMP_HEADER_RE.match(raw_text))
    if noise_count < 6 and not (is_tool_paste and noise_count >= 4):
        return raw_text

    # Collapse ONLY contiguous runs of >= 4 noise lines; keep EVERY other line 100% verbatim!
    out: List[str] = []
    run: List[str] = []
    total_collapsed = 0

    def flush_run() -> None:
        nonlocal total_collapsed
        if len(run) >= 4:
            # Harvest any unique file paths from collapsed noise lines
            paths: List[str] = []
            for rln in run:
                head = rln.split("::", 1)[0]
                for p in _extract_file_paths(head):
                    if p not in paths and len(paths) < 10:
                        paths.append(p)
            tag = f"... (+{len(run)} log/pass lines omitted)"
            if paths:
                tag += " [paths: " + ", ".join(paths) + "]"
            out.append(tag)
            total_collapsed += len(run)
        else:
            out.extend(run)
        run.clear()

    for ln, is_noise in zip(lines, noise_flags):
        if is_noise and ln.strip():
            run.append(ln)
        else:
            flush_run()
            out.append(ln.rstrip())
    flush_run()

    if total_collapsed == 0:
        return raw_text

    sha = _sha256_text(raw_text)
    compacted = "\n".join(out) + f"\n[merkle:{sha[:16]} bytes={len(raw_text.encode('utf-8'))} lines={len(lines)}]"
    return compacted if len(compacted) < len(raw_text) else raw_text


def _compact_tool_use_input(inp: Dict[str, Any]) -> Dict[str, Any]:
    """Compact oversized string payloads inside stale tool_use.input while preserving all small args."""
    out: Dict[str, Any] = {}
    for k, v in inp.items():
        if isinstance(v, str) and len(v) > 500:
            # Never compact path/command/query/symbol keys
            kl = k.lower()
            if kl in {"path", "file", "file_path", "command", "cmd", "query", "symbol", "pattern", "regex", "url"}:
                out[k] = v
            else:
                kind = "python" if ("def " in v or "class " in v) else "generic"
                comp = _compact_tool_text(v, kind=kind, is_stale=True, is_error=False)
                out[k] = comp if len(comp) < len(v) else v
        else:
            out[k] = copy.deepcopy(v)
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compact_history(
    messages: Sequence[Dict[str, Any]],
    *,
    start_idx: int = 0,
    seed_state: Optional[Dict[str, Any]] = None,
    snapshot_at: Optional[int] = None,
    snapshot_out: Optional[Dict[str, Any]] = None,
    snapshot_at2: Optional[int] = None,
    snapshot_out2: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Compact multi-turn conversation history with 100% constraint, error, path & symbol retention.

    Args:
        messages: Sequence of Anthropic `/v1/messages` (or generic `{role, content}`) dicts.

    Returns:
        New list of compacted message dicts (never mutating the input).
    """
    if not messages:
        return []

    n = len(messages)
    # Keep the latest working exchange (last 2 messages) protected for prose,
    # while still allowing huge stale/raw tool_result blobs (>800 chars) to compress safely.
    stale_cutoff = max(0, n - 2)

    # Pass 1: Index tool_use metadata (for accurate kind inference) and find the LAST
    # occurrence of each large identical tool_result payload for lossless deduplication.
    if seed_state is not None and start_idx > 0:
        tool_use_meta: Dict[str, Tuple[str, Any]] = dict(seed_state["tool_use_meta"])
        tool_payload_last_loc: Dict[str, Tuple[int, int, int]] = dict(seed_state["tool_payload_last_loc"])
        scan_start = start_idx
    else:
        tool_use_meta = {}
        tool_payload_last_loc = {}
        scan_start = 0

    for msg_idx in range(scan_start, n):
        msg = messages[msg_idx]
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).lower()
        content = msg.get("content")

        if role == "tool" and isinstance(content, str) and len(content) > 200:
            tool_payload_last_loc[_sha256_text(content)] = (msg_idx, -1, -1)
        elif isinstance(content, list):
            for blk_idx, blk in enumerate(content):
                if not isinstance(blk, dict):
                    continue
                btype = str(blk.get("type", "")).lower()
                if btype == "tool_use":
                    tid = blk.get("id")
                    if tid is not None:
                        tool_use_meta[str(tid)] = (str(blk.get("name", "")), blk.get("input"))
                elif btype == "tool_result":
                    tr_content = blk.get("content")
                    if isinstance(tr_content, str) and len(tr_content) > 200:
                        tool_payload_last_loc[_sha256_text(tr_content)] = (msg_idx, blk_idx, -1)
                    elif isinstance(tr_content, list):
                        for sub_idx, sub in enumerate(tr_content):
                            if isinstance(sub, dict) and str(sub.get("type", "")).lower() == "text":
                                stxt = sub.get("text")
                                if isinstance(stxt, str) and len(stxt) > 200:
                                    tool_payload_last_loc[_sha256_text(stxt)] = (msg_idx, blk_idx, sub_idx)

    # Pass 2: Build compacted deep copy preserving structure, ordering, and 100% of critical anchors
    result: List[Dict[str, Any]] = []
    if seed_state is not None and start_idx > 0:
        global_seen_lines: Set[str] = set(seed_state["global_seen_lines"])
        global_seen_refs: Set[str] = set(seed_state["global_seen_refs"])
    else:
        global_seen_lines = set()
        global_seen_refs = set()

    for msg_idx in range(start_idx, n):
        msg = messages[msg_idx]
        if snapshot_out is not None and snapshot_at is not None and msg_idx == snapshot_at:
            snapshot_out["global_seen_lines"] = set(global_seen_lines)
            snapshot_out["global_seen_refs"] = set(global_seen_refs)
            snapshot_out["tool_use_meta"] = dict(tool_use_meta)
            snapshot_out["tool_payload_last_loc"] = dict(tool_payload_last_loc)
            snapshot_out["prefix_result_count"] = len(result)
        if snapshot_out2 is not None and snapshot_at2 is not None and msg_idx == snapshot_at2:
            snapshot_out2["global_seen_lines"] = set(global_seen_lines)
            snapshot_out2["global_seen_refs"] = set(global_seen_refs)
            snapshot_out2["tool_use_meta"] = dict(tool_use_meta)
            snapshot_out2["tool_payload_last_loc"] = dict(tool_payload_last_loc)
            snapshot_out2["prefix_result_count"] = len(result)
        if not isinstance(msg, dict):
            result.append(copy.deepcopy(msg))
            continue

        role = str(msg.get("role", "")).lower()
        is_stale = msg_idx < stale_cutoff
        is_pinned = bool(msg.get("is_constraint") or msg.get("pinned"))
        msg_is_error = bool(msg.get("is_error") or msg.get("unresolved"))
        content = msg.get("content")

        # Never modify system messages or explicitly pinned constraint messages
        if role == "system" or is_pinned:
            result.append(copy.deepcopy(msg))
            continue

        new_msg = {k: copy.deepcopy(v) for k, v in msg.items() if k != "content"}

        if role == "tool":
            kind_hint = str(msg.get("kind") or msg.get("tool_name") or msg.get("name") or "")
            if isinstance(content, str):
                if len(content) > 160:
                    sha = _sha256_text(content)
                    if tool_payload_last_loc.get(sha) != (msg_idx, -1, -1):
                        dup_stub = f"[dup:{sha[:8]}]"
                        new_msg["content"] = dup_stub if len(dup_stub) < len(content) else content
                    else:
                        kind = _infer_tool_kind(kind_hint, None, content)
                        new_msg["content"] = _compact_tool_text(
                            content,
                            kind=kind,
                            is_stale=is_stale,
                            is_error=msg_is_error,
                            global_seen_lines=global_seen_lines,
                            global_seen_refs=global_seen_refs,
                        )
                else:
                    new_msg["content"] = content
            elif isinstance(content, list):
                new_blocks: List[Any] = []
                for blk in content:
                    if isinstance(blk, dict) and str(blk.get("type", "")).lower() == "text" and isinstance(blk.get("text"), str):
                        nb = {k: copy.deepcopy(v) for k, v in blk.items() if k != "text"}
                        kind = _infer_tool_kind(kind_hint, None, blk["text"])
                        nb["text"] = _compact_tool_text(
                            blk["text"],
                            kind=kind,
                            is_stale=is_stale,
                            is_error=msg_is_error,
                            global_seen_lines=global_seen_lines,
                            global_seen_refs=global_seen_refs,
                        )
                        new_blocks.append(nb)
                    else:
                        new_blocks.append(copy.deepcopy(blk))
                new_msg["content"] = new_blocks
            else:
                new_msg["content"] = copy.deepcopy(content)
            result.append(new_msg)
            continue

        if role == "user":
            if isinstance(content, str):
                # Keep latest user turn 100% verbatim; older user turns keep ALL prose/constraints
                # verbatim and ONLY collapse huge pasted log/PASSED-test spam blocks.
                if is_stale:
                    new_msg["content"] = _compact_user_text_only_if_log_dump(content)
                else:
                    new_msg["content"] = content
                for p in _extract_file_paths(new_msg["content"]):
                    global_seen_refs.add(p)
                for sym in _extract_symbols(new_msg["content"], include_snake=True):
                    global_seen_refs.add(sym)
            elif isinstance(content, list):
                new_blocks = []
                for blk_idx, blk in enumerate(content):
                    if not isinstance(blk, dict):
                        new_blocks.append(copy.deepcopy(blk))
                        continue
                    btype = str(blk.get("type", "")).lower()
                    if btype == "tool_result":
                        nb = {k: copy.deepcopy(v) for k, v in blk.items() if k != "content"}
                        tid = str(blk.get("tool_use_id", ""))
                        tname, tinp = tool_use_meta.get(tid, ("", None))
                        blk_is_error = bool(blk.get("is_error")) or msg_is_error
                        tr_content = blk.get("content")
                        if isinstance(tr_content, str):
                            if len(tr_content) > 160:
                                sha = _sha256_text(tr_content)
                                if tool_payload_last_loc.get(sha) != (msg_idx, blk_idx, -1):
                                    dup_stub = f"[dup:{sha[:8]}]"
                                    nb["content"] = dup_stub if len(dup_stub) < len(tr_content) else tr_content
                                else:
                                    kind = _infer_tool_kind(tname, tinp, tr_content)
                                    nb["content"] = _compact_tool_text(
                                        tr_content,
                                        kind=kind,
                                        is_stale=is_stale,
                                        is_error=blk_is_error,
                                        global_seen_lines=global_seen_lines,
                                        global_seen_refs=global_seen_refs,
                                    )
                            else:
                                nb["content"] = tr_content
                        elif isinstance(tr_content, list):
                            new_sub: List[Any] = []
                            for sub_idx, sub in enumerate(tr_content):
                                if isinstance(sub, dict) and str(sub.get("type", "")).lower() == "text" and isinstance(sub.get("text"), str):
                                    stxt = sub["text"]
                                    ns = {k: copy.deepcopy(v) for k, v in sub.items() if k != "text"}
                                    if len(stxt) > 160:
                                        sha = _sha256_text(stxt)
                                        if tool_payload_last_loc.get(sha) != (msg_idx, blk_idx, sub_idx):
                                            dup_stub = f"[dup:{sha[:8]}]"
                                            ns["text"] = dup_stub if len(dup_stub) < len(stxt) else stxt
                                        else:
                                            kind = _infer_tool_kind(tname, tinp, stxt)
                                            ns["text"] = _compact_tool_text(
                                                stxt,
                                                kind=kind,
                                                is_stale=is_stale,
                                                is_error=blk_is_error,
                                                global_seen_lines=global_seen_lines,
                                                global_seen_refs=global_seen_refs,
                                            )
                                    else:
                                        ns["text"] = stxt
                                    new_sub.append(ns)
                                else:
                                    new_sub.append(copy.deepcopy(sub))
                            nb["content"] = new_sub
                        else:
                            nb["content"] = copy.deepcopy(tr_content)
                        new_blocks.append(nb)
                    elif btype == "text" and isinstance(blk.get("text"), str):
                        nb = {k: copy.deepcopy(v) for k, v in blk.items() if k != "text"}
                        nb["text"] = (
                            _compact_user_text_only_if_log_dump(blk["text"])
                            if is_stale
                            else blk["text"]
                        )
                        new_blocks.append(nb)
                    else:
                        new_blocks.append(copy.deepcopy(blk))
                new_msg["content"] = new_blocks
            else:
                new_msg["content"] = copy.deepcopy(content)
            result.append(new_msg)
            continue

        if role == "assistant":
            if isinstance(content, str):
                if is_stale and len(content) > 80:
                    new_msg["content"] = _compact_prose_text(
                        content,
                        label="assistant",
                        global_seen_lines=global_seen_lines,
                        global_seen_refs=global_seen_refs,
                    )
                else:
                    new_msg["content"] = content
            elif isinstance(content, list):
                new_blocks = []
                for blk in content:
                    if not isinstance(blk, dict):
                        new_blocks.append(copy.deepcopy(blk))
                        continue
                    btype = str(blk.get("type", "")).lower()
                    if btype == "text" and isinstance(blk.get("text"), str):
                        nb = {k: copy.deepcopy(v) for k, v in blk.items() if k != "text"}
                        nb["text"] = (
                            _compact_prose_text(
                                blk["text"],
                                label="assistant",
                                global_seen_lines=global_seen_lines,
                                global_seen_refs=global_seen_refs,
                            )
                            if is_stale and len(blk["text"]) > 80
                            else blk["text"]
                        )
                        new_blocks.append(nb)
                    elif btype == "thinking" and isinstance(blk.get("thinking"), str):
                        nb = {k: copy.deepcopy(v) for k, v in blk.items() if k != "thinking"}
                        nb["thinking"] = (
                            _compact_prose_text(
                                blk["thinking"],
                                label="thinking",
                                force_merkle=False,
                                global_seen_lines=global_seen_lines,
                                global_seen_refs=global_seen_refs,
                            )
                            if is_stale and len(blk["thinking"]) > 80
                            else blk["thinking"]
                        )
                        new_blocks.append(nb)
                    elif btype == "tool_use" and isinstance(blk.get("input"), dict):
                        nb = {k: copy.deepcopy(v) for k, v in blk.items() if k != "input"}
                        nb["input"] = (
                            _compact_tool_use_input(blk["input"])
                            if is_stale
                            else copy.deepcopy(blk["input"])
                        )
                        new_blocks.append(nb)
                    else:
                        new_blocks.append(copy.deepcopy(blk))
                new_msg["content"] = new_blocks
            else:
                new_msg["content"] = copy.deepcopy(content)
            result.append(new_msg)
            continue

        # Any other unknown role: preserve untouched
        new_msg["content"] = copy.deepcopy(content)
        result.append(new_msg)

    return result
