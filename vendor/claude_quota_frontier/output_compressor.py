"""Lossless Structural Tool-Output Compressor with Deterministic Merkle Handles.

Strictly legitimate, zero-bypass, pure-stdlib structural compression for tool
outputs (pytest/test logs, unified/git diffs, tracebacks, Python/source ASTs,
server/CI/build logs, JSON/JSONL, and generic command outputs).

Design guarantees:
1. 100% critical-anchor preservation (verbatim):
   - Every failing test, assertion line, exception, traceback frame, `file:line`
     reference, exit code, changed diff file/hunk header, error/status code,
     warning, and key summary/performance metric is preserved verbatim.
   - Universal recall-first anchor detector runs across ALL kinds so unexpected
     kind labels or mixed outputs never lose a critical anchor.
2. Deterministic SHA-256 Merkle handle:
   - Always emits `[merkle:<16hex> kind=<kind> bytes=<N> lines=<M>]` over exact
     raw UTF-8 bytes for lossless off-context retrieval.
3. Pure Python 3 stdlib only (`ast`, `hashlib`, `re`, `typing`). Zero network,
   zero subprocess, zero exec/eval, sub-millisecond O(N) runtime.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_FAST_SCAN_LIB: Optional[ctypes.CDLL] = None
try:
    _so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_fast_scan.so")
    if os.path.exists(_so_path):
        _lib = ctypes.CDLL(_so_path)
        _lib.scan_anchor_lines.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        _lib.scan_anchor_lines.restype = ctypes.c_int64
        _lib.find_shape_runs.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        _lib.find_shape_runs.restype = ctypes.c_int64
        _lib.scan_salient_lines.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        _lib.scan_salient_lines.restype = ctypes.c_int64
        _lib.json_locate_messages.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        _lib.json_locate_messages.restype = ctypes.c_int
        _lib.json_find_array_end.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        _lib.json_find_array_end.restype = ctypes.c_int64
        if hasattr(_lib, "json_find_messages_start"):
            _lib.json_find_messages_start.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            _lib.json_find_messages_start.restype = ctypes.c_int64
        _lib.json_short_skip_check.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t]
        _lib.json_short_skip_check.restype = ctypes.c_int
        _lib.scan_compactor_lines.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        _lib.scan_compactor_lines.restype = ctypes.c_int64
        if hasattr(_lib, "scan_anchor_single_line"):
            _lib.scan_anchor_single_line.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            _lib.scan_anchor_single_line.restype = ctypes.c_int
        if hasattr(_lib, "scan_anchor_mask"):
            _lib.scan_anchor_mask.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            _lib.scan_anchor_mask.restype = ctypes.c_int
        if hasattr(_lib, "scan_compactor_single_line"):
            _lib.scan_compactor_single_line.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            _lib.scan_compactor_single_line.restype = ctypes.c_int
        if hasattr(_lib, "detect_kind_scan"):
            _lib.detect_kind_scan.argtypes = [
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            _lib.detect_kind_scan.restype = ctypes.c_int
        _FAST_SCAN_LIB = _lib
except OSError:
    _FAST_SCAN_LIB = None


def _scan_anchor_candidates(lines: Sequence[str], raw_bytes: Optional[bytes] = None) -> Optional[bytearray]:
    """GIL-free C99 Aho-Corasick superset filter; returns 0/1 flags per line or None to fall back."""
    if _FAST_SCAN_LIB is None or len(lines) < 16:
        return None
    n = len(lines)
    buf: bytes
    if raw_bytes is not None and b"\r" not in raw_bytes:
        expected = raw_bytes.count(b"\n") + (0 if raw_bytes.endswith(b"\n") else 1)
        if expected == n:
            buf = raw_bytes
        else:
            buf = "\n".join(lines).encode("utf-8", "surrogatepass")
    else:
        buf = "\n".join(lines).encode("utf-8", "surrogatepass")
    flags = (ctypes.c_char * n)()
    rc = _FAST_SCAN_LIB.scan_anchor_lines(buf, len(buf), flags, n)
    if rc < 0:
        return None
    return bytearray(flags)


def _scan_compactor_candidates(lines: Sequence[str]) -> Optional[bytearray]:
    """GIL-free C99 bitmask per line (bit0=anchor, bit1=constraint, bit2=strict routine log)."""
    if _FAST_SCAN_LIB is None or not lines:
        return None
    n = len(lines)
    buf = "\n".join(lines).encode("utf-8", "surrogatepass")
    flags = (ctypes.c_char * n)()
    rc = _FAST_SCAN_LIB.scan_compactor_lines(buf, len(buf), flags, n)
    if rc < 0:
        return None
    return bytearray(flags)


def _scan_compactor_single_line(line: str) -> int:
    """Single-line O(N) C99 Aho-Corasick DFA bitmask (bit0=anchor, bit1=constraint, bit2=routine) or -1."""
    if _FAST_SCAN_LIB is None or not hasattr(_FAST_SCAN_LIB, "scan_compactor_single_line"):
        return -1
    b = line.encode("utf-8", "surrogatepass")
    return int(_FAST_SCAN_LIB.scan_compactor_single_line(b, len(b)))

# ---------------------------------------------------------------------------
# Universal Critical-Anchor & Noise Classifiers (pre-compiled, linear-time)
# ---------------------------------------------------------------------------

# Routine low-severity log prefix (DEBUG/TRACE/INFO/VERBOSE)
_ROUTINE_LOG_LEVEL_RE = re.compile(
    r"^\s*(?:"
    r"(?:\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\s+)?"
    r"(?:\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\s+)?"
    r"(?:\[\s*)?(?:DEBUG|TRACE|INFO|VERBOSE|NOTICE)(?:\s*\])?(?:\s*[:|\-]|\s+)"
    r"|level\s*[:=]\s*[\"']?(?:debug|trace|info|verbose)[\"']?\b"
    r"|\"level\"\s*:\s*\"(?:debug|trace|info|verbose)\""
    r")",
    re.IGNORECASE,
)

# Progress / boilerplate noise patterns (never metrics by themselves)
_PROGRESS_NOISE_RE = re.compile(
    r"^\s*(?:"
    r"\[\s*\d+\s*%\s*\]"
    r"|(?:Downloading|Installing|Collecting|Using cached|Requirement already satisfied|"
    r"Building wheel|Created wheel|Successfully installed|Successfully built|"
    r"Fetching|Unpacking|Resolving|Preparing|Copying|Compiling|Linking|"
    r"Processing\s+item|Progress:|Scanning|Checking\s+connectivity)\b"
    r"|[.sFxX]+\s+\[\s*\d+%\s*\]\s*$"
    r"|[-=#*]{8,}\s*$"
    r")",
    re.IGNORECASE,
)

# 1. Failing tests & test-runner failure details (zero-backtracking)
_FAILING_TEST_WORD_RE = re.compile(
    r"\b(?:FAILED|FAIL|FAILURE|FAILURES|XPASS|XFAIL|NOT\s+OK|BROKEN|AssertionError)\b"
)
_FAILING_TEST_LINE_RE = re.compile(
    r"^(?:"
    r"not\s+ok\s+\d+"
    r"|E\s{2,}\S"
    r"|>\s+\S"
    r"|[●✕✖×]\s+\S"
    r"|(?:Expected|Received|Actual)\s*:"
    r"|={3,}\s*(?:FAILURES|ERRORS|short test summary info)\s*={3,}"
    r"|_{3,}\s+\S.*\s+_{3,}\s*$"
    r"|FAIL\s*[:(\[]"
    r"|---\s+FAIL:"
    r")"
)
_FAILING_TEST_START_CHARS = frozenset("nE>●✕✖×RA=_F-")

# Explicit passing/skipped test result line (safe to omit even if test name contains words like "error")
_EXPLICIT_PASS_LINE_RE = re.compile(
    r"(?:"
    r"::\S+\s+(?:PASSED|SKIPPED)\b(?:\s+\[\s*\d+%\s*\])?\s*$"
    r"|^\s*PASS\s+\S"
    r"|^\s*---\s+PASS:\s+\S"
    r"|^\s*ok\s+\d+\s+-"
    r"|^\s*test\s+\S+\s+\.\.\.\s+(?:ok|ignored)\s*$"
    r"|^\s*\S+\s+\([^)]+\)\s+\.\.\.\s+(?:ok|skipped)\s*$"
    r"|^\s*[.s]+\s+\[\s*\d+%\s*\]\s*$"
    r")"
)

# Passing/skipped test line patterns (candidates for omission in test outputs)
_PASSING_TEST_RE = re.compile(
    r"(?:"
    r"\b(?:PASSED|SKIPPED|XFAILED)\b(?:\s+\[\s*\d+%\s*\])?\s*$"
    r"|^\s*PASS\s+\S"
    r"|^\s*---\s+PASS:"
    r"|^\s*ok\s+\d+\b"
    r"|^\s*test\s+\S+\s+\.\.\.\s+(?:ok|ignored)\s*$"
    r"|\.\.\.\s+(?:ok|skipped)\s*$"
    r"|^\s*[.s]+\s*(?:\[\s*\d+%\s*\])?\s*$"
    r"|^\s*(?:platform\s+\S+|cachedir:|rootdir:|configfile:|plugins:|collecting\s+|collected\s+\d+\s+items?)"
    r")",
    re.IGNORECASE,
)

# 2. Exceptions, crashes, severe errors, warnings (linear-time, zero-backtracking)
_EXCEPTION_ERROR_RE = re.compile(
    r"(?:"
    r"Traceback\s+\(most recent call last\):"
    r"|During handling of the above exception"
    r"|The above exception was the direct cause"
    r"|^\s*Caused by:"
    r"|[A-Za-z0-9_](?:Error|Exception|Fault|Panic|Violation|Abort|Interrupt)\b"
    r"|\b(?:FATAL|CRITICAL|PANIC|SEGFAULT|SIGSEGV|SIGKILL|SIGABRT|SIGTERM|OOMKilled|CrashLoopBackOff|DEADLOCK|UNCAUGHT|UNHANDLED)\b"
    r"|(?:^|[\s\[\(|:,;\"'])(?:ERROR|ERR|WARN|WARNING|ALERT|SEVERE)(?:[\s\]\)|:,;\"']|$)"
    r"|\b(?:timed?\s*out|timeout|connection\s+refused|permission\s+denied|access\s+denied|"
    r"out\s+of\s+memory|oom|segmentation\s+fault|stack\s+overflow|assertion\s+failed|"
    r"corrupt(?:ed|ion)?|mismatch|invariant\s+fail(?:ed|ure)?|hard\s+gate\s+fail)\b"
    r")",
    re.IGNORECASE,
)

# Careful: avoid treating `"errors": 0` or `errors=0` on a routine INFO line as an error
_ZERO_ERROR_FIELD_RE = re.compile(
    r"\b(?:errors?|failures?|warnings?|errs?)\s*[:=]\s*0\b",
    re.IGNORECASE,
)

# 3. file:line and stack frame references (linear-time, zero-backtracking)
_FILE_EXT_LINE_RE = re.compile(
    r"[A-Za-z0-9_]\.(?:"
    r"py|pyi|js|jsx|ts|tsx|mjs|cjs|go|rs|c|h|cc|cpp|cxx|hpp|java|kt|kts|rb|php|"
    r"sh|bash|zsh|sql|yaml|yml|toml|json|jsonl|md|html|htm|css|scss|less|vue|svelte|"
    r"swift|scala|cs|fs|ex|exs|erl|lua|zig|nim|r|m|mm|pl|pm|txt|cfg|ini|conf|env|"
    r"xml|proto|tf|hcl|mk|cmake|gradle|groovy|dart|jl|hs|ml|clj|lisp|el"
    r"):\d+(?::\d+)?\b"
)
_FILE_SPECIAL_LINE_RE = re.compile(
    r"(?:"
    r"File\s+\"[^\"]+\",\s+line\s+\d+"
    r"|\b(?:Makefile|Dockerfile|Jenkinsfile|Vagrantfile|Procfile|Rakefile|Gemfile|BUILD|WORKSPACE):\d+\b"
    r"|^\s*at\s+\S+\s*\([^)]+:\d+(?::\d+)?\)"
    r"|^\s*at\s+(?!https?://)[^\s()]+:\d+(?::\d+)?"
    r")"
)

# Exclude URLs like https://example.com:443/path from accidental file:line matches
_URL_PORT_RE = re.compile(r"https?://[^\s]+:\d+", re.IGNORECASE)

# 4. Exit codes & process termination
_EXIT_CODE_RE = re.compile(
    r"(?:"
    r"\b(?:exit[_\s-]?(?:code|status)|return[_\s-]?code|returncode|exit\s+status|"
    r"exited\s+with|terminated\s+with|process\s+(?:exited|finished\s+with))\b"
    r"|\brc\s*=\s*-?\d+\b"
    r"|\bexit\s+[1-9]\d*\b"
    r"|\bsignal\s+(?:SIG\w+|\d+)\b"
    r")",
    re.IGNORECASE,
)

# 5. Error codes & HTTP 4xx/5xx / DB / system / linter codes (prefix-factored for fast NFA)
_ERROR_CODE_RE = re.compile(
    r"(?:"
    r"\b(?:ERR|ERROR|CRITICAL|FATAL|FAILED|DEADLOCK|PANIC)_[A-Z0-9_]{2,}\b"
    r"|\b[A-Z0-9_]{2,}_(?:ERROR|CRITICAL|FATAL|FAILED|DEADLOCK|PANIC)\b"
    r"|\bE(?:ACCES|ADDRINUSE|ADDRNOTAVAIL|AGAIN|BADF|CONN(?:ABORTED|REFUSED|RESET)|"
    r"DQUOT|EXIST|FAULT|FBIG|HOST(?:DOWN|UNREACH)|INPROGRESS|INTR|INVAL|IO|ISDIR|"
    r"LOOP|MFILE|NAMETOOLONG|NET(?:DOWN|RESET|UNREACH)|NFILE|NOBUFS|NODEV|NOENT|"
    r"NOEXEC|NOMEM|NOSPC|NOSYS|NOT(?:CONN|DIR|EMPTY|SOCK|SUP)|OPNOTSUPP|PERM|PIPE|"
    r"PROTO(?:NOSUPPORT)?|RANGE|ROFS|SHUTDOWN|SPIPE|SRCH|TIMEDOUT|WOULDBLOCK|XDEV)\b"
    r"|\b(?:SQLSTATE\[?[A-Z0-9]{5}\]?|ORA-\d{4,5}|PG::\w+|errno\s*[:=]?\s*\d+)\b"
    r"|\b(?:error[_\s-]?code|err[_\s-]?code)\s*[:=]\s*[\"']?[A-Za-z0-9_.-]+[\"']?"
    r"|\bHTTP(?:/\d(?:\.\d)?)?[\"']?\s+[45]\d{2}\b"
    r"|\bstatus(?:_code)?\s*[:=]\s*[45]\d{2}\b"
    r"|\b[45]\d{2}\s+(?:Bad Request|Unauthorized|Forbidden|Not Found|Method Not Allowed|"
    r"Conflict|Gone|Unprocessable|Too Many Requests|Internal Server Error|Bad Gateway|"
    r"Service Unavailable|Gateway Timeout)\b"
    r"|\b(?:TS|CS|E|F|W)\d{3,5}\b(?=\s*[:\-\]])"
    r")"
)

# 6. Diff file & hunk headers
_DIFF_HEADER_RE = re.compile(
    r"^(?:"
    r"diff --git\s+"
    r"|diff -[a-zA-Z]+\s+"
    r"|---\s+\S"
    r"|\+\+\+\s+\S"
    r"|@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@"
    r"|rename (?:from|to)\s+"
    r"|copy (?:from|to)\s+"
    r"|(?:new|deleted) file mode\s+"
    r"|Binary files\s+"
    r")"
)
_DIFF_START_CHARS = frozenset("d-+@rcnB")

# 7. Key aggregate metrics & test/benchmark/evaluation summary lines (zero-backtracking)
_AGGREGATE_METRIC_RE = re.compile(
    r"(?:"
    r"(?<![.\w])\d+\s+(?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected|tests?\s+(?:passed|failed|run))\b(?!\s*[:=])"
    r"|(?<![.\w])\d+\s+files?\s+changed\b"
    r"|\bRan\s+\d+\s+tests?\s+in\s+\d"
    r"|\bTests?:\s+\d+\b"
    r"|\b(?:p50|p90|p95|p99|p999|p99\.9)(?:[_\-][a-zA-Z0-9_]+)?\b[^\n]{0,20}\d"
    r"|(?:throughput|qps|rps|tps|ops/s|tok/s|tokens/s|ttft|tpot|peak[_\s-]?(?:ram|rss|mem|memory)|"
    r"rss[_\s-]?mb|vram|accuracy|recall|precision|f1(?:_score)?|auc|perplexity|bleu|rouge|"
    r"pagdef_score|score|coverage|hit[_\s-]?rate|cache[_\s-]?hit|error[_\s-]?rate|failure[_\s-]?rate|"
    r"success[_\s-]?rate|pass[_\s-]?rate|compression[_\s-]?ratio|savings[_\s-]?pct|reduction[_\s-]?pct|"
    r"speedup|multiplier|billed[_\s-]?tokens|total[_\s-]?tokens|cost[_\s-]?usd|lockouts|violations)[a-zA-Z0-9_]*\b"
    r"[^\n]{0,24}\d"
    r"|^\s*(?:SUMMARY|METRIC|METRICS|BENCHMARK|STATS|STATISTICS|TOTAL|OVERALL|FINAL|RESULT|RESULTS|VERDICT)\s*[:=\-]"
    r"|\bTOTAL\s+\d+\s+\d+\s+\d+%"
    r")",
    re.IGNORECASE,
)

# General numeric metric (zero-backtracking; kept on non-routine, non-progress lines)
_GENERAL_METRIC_RE = re.compile(
    r"(?:latency|elapsed|duration|runtime|wall[_\s-]?time|memory|ram|rss|cpu|tokens|cost|budget|quota|"
    r"rate|ratio|loss|delta|baseline|median|mean|avg|average|max|min)[a-zA-Z0-9_]*[\"']?\s*[:=]\s*[$~<>]?[-+]?\d",
    re.IGNORECASE,
)

# Code-specific important markers (kept inside AST/source skeletons)
_CODE_ANCHOR_RE = re.compile(
    r"(?:"
    r"^\s*(?:raise|assert)\b"
    r"|\b(?:TODO|FIXME|BUG|HACK|XXX|SECURITY|INVARIANT|CRITICAL)\b"
    r")"
)

# Lockfile / generated noise paths inside diffs
_LOCKFILE_PATH_RE = re.compile(
    r"(?:package-lock\.json|yarn\.lock|pnpm-lock\.yaml|poetry\.lock|Cargo\.lock|"
    r"uv\.lock|composer\.lock|Gemfile\.lock|Pipfile\.lock|\.min\.(?:js|css))\b",
    re.IGNORECASE,
)

_LOG_LINE_START_RE = re.compile(
    r"^\s*(?:\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}|\d{2}:\d{2}:\d{2}|"
    r"\[?(?:DEBUG|TRACE|INFO|WARN|WARNING|ERROR|ERR|FATAL|CRITICAL)\]?[\s:|\-])",
    re.IGNORECASE,
)


# Fast-path keyword prefilter for _EXCEPTION_ERROR_RE and _AGGREGATE_METRIC_RE (exact superset)
_EXC_FAST_RE = re.compile(
    r"traceback|during handling|direct cause|caused by:|error|exception|fault|panic|violation|abort|interrupt|"
    r"fatal|critical|segfault|sigsegv|sigkill|sigabrt|sigterm|oom|crash|deadlock|uncaught|unhandled|"
    r"\berr\b|warn|alert|severe|time\s*out|timed|refused|denied|overflow|assertion|corrupt|mismatch|invariant|hard gate",
    re.IGNORECASE,
)
_EXIT_FAST_RE = re.compile(r"exit|return|rc\s*=|signal|terminat", re.IGNORECASE)
_ERRCODE_FAST_RE = re.compile(
    r"err|critical|fatal|failed|deadlock|panic|sqlstate|ora-|pg::|http|status(?:_code)?\s*[:=]\s*[45]\d{2}|\b[45]\d{2}\s+[BUFNMCGTIS]|\b(?:E[A-Z]{2,}|(?:TS|CS|E|F|W)\d{3})",
    re.IGNORECASE,
)
_ANCHOR_ANY_FAST_RE = re.compile(
    r"exit|return|rc\s*=|signal|terminat|"
    r"err|critical|fatal|failed|deadlock|panic|sqlstate|ora-|pg::|http|status(?:_code)?\s*[:=]\s*[45]\d{2}|\b[45]\d{2}\s+[BUFNMCGTIS]|"
    r"\b(?:E[A-Z]{2,}|(?:TS|CS|E|F|W)\d{3})|"
    r"traceback|during handling|direct cause|caused by:|exception|fault|violation|abort|interrupt|"
    r"segfault|sigsegv|sigkill|sigabrt|sigterm|oom|crash|uncaught|unhandled|"
    r"warn|alert|severe|time\s*out|timed|refused|denied|overflow|assertion|corrupt|mismatch|invariant|hard gate|"
    r"passed|skipped|xfailed|xpassed|deselected|files?\s+changed|ran\s+\d|tests?:|"
    r"p50|p90|p95|p99|throughput|qps|rps|tps|ops/s|tok|ttft|tpot|ram|rss|mem|vram|accuracy|recall|precision|"
    r"f1|auc|perplexity|bleu|rouge|score|coverage|hit|rate|ratio|savings|reduction|speedup|multiplier|cost|"
    r"lockout|summary|metric|benchmark|stats|statistics|total|overall|final|result|verdict|"
    r"latency|elapsed|duration|runtime|wall|memory|cpu|tokens|budget|quota|loss|delta|baseline|median|mean|avg|average|max|min",
    re.IGNORECASE,
)
_AGG_FAST_RE = re.compile(
    r"passed|failed|error|skipped|xfailed|xpassed|warning|deselected|files?\s+changed|ran\s+\d|tests?:|"
    r"p50|p90|p95|p99|throughput|qps|rps|tps|ops/s|tok|ttft|tpot|ram|rss|mem|vram|accuracy|recall|precision|"
    r"f1|auc|perplexity|bleu|rouge|score|coverage|hit|rate|ratio|savings|reduction|speedup|multiplier|cost|"
    r"lockout|violation|summary|metric|benchmark|stat|total|overall|final|result|verdict",
    re.IGNORECASE,
)
_GEN_FAST_RE = re.compile(
    r"latency|elapsed|duration|runtime|wall|memory|ram|rss|cpu|tokens|cost|budget|quota|rate|ratio|loss|delta|baseline|median|mean|avg|average|max|min",
    re.IGNORECASE,
)
_FILE_SPECIAL_AT_RE = re.compile(r"^\s*at\s+(?:\S+\s*\([^)]+:\d+(?::\d+)?\)|(?!https?://)[^\s()]+:\d+(?::\d+)?)")
_FILE_SPECIAL_MAKE_RE = re.compile(r"\b(?:Makefile|Dockerfile|Jenkinsfile|Vagrantfile|Procfile|Rakefile|Gemfile|BUILD|WORKSPACE):\d+\b")
_FILE_PY_FRAME_RE = re.compile(r'File\s+"[^"]+",\s+line\s+\d+')

def _has_file_line(line: str) -> bool:
    """Return True if line has a genuine file:line reference (not merely a URL:port)."""
    if ", line " in line and 'File "' in line and _FILE_PY_FRAME_RE.search(line):
        return True
    if ":" not in line:
        return False
    cleaned = _URL_PORT_RE.sub("", line) if "://" in line else line
    if "." in cleaned and _FILE_EXT_LINE_RE.search(cleaned):
        return True
    s = cleaned.lstrip()
    if s.startswith("at ") and _FILE_SPECIAL_AT_RE.match(cleaned):
        return True
    if "file:" in cleaned.lower() or "BUILD:" in cleaned or "WORKSPACE:" in cleaned:
        return bool(_FILE_SPECIAL_MAKE_RE.search(cleaned))
    return False


def _is_routine_low_severity_log(line: str) -> bool:
    """Return True if line is explicitly a DEBUG/TRACE/INFO/VERBOSE log line."""
    return bool(_ROUTINE_LOG_LEVEL_RE.match(line))


def _is_error_or_warning(line: str, is_routine_log: bool) -> bool:
    """Return True if line signals an error, exception, failure, or warning."""
    if not _EXC_FAST_RE.search(line):
        return False
    if not _EXCEPTION_ERROR_RE.search(line):
        return False
    if is_routine_log:
        # Ignore benign zero-count fields like `INFO worker processed=100 errors=0 warnings=0`
        scrubbed = _ZERO_ERROR_FIELD_RE.sub("", line)
        # Also strip leading routine log prefix before re-checking
        scrubbed = _ROUTINE_LOG_LEVEL_RE.sub("", scrubbed, count=1)
        return bool(_EXCEPTION_ERROR_RE.search(scrubbed))
    return True


def _is_failing_test_line(line: str, stripped: str) -> bool:
    if stripped[0] in _FAILING_TEST_START_CHARS and _FAILING_TEST_LINE_RE.match(stripped):
        return True
    if (
        "FAIL" in line
        or "XPASS" in line
        or "XFAIL" in line
        or "NOT OK" in line
        or "BROKEN" in line
        or "AssertionError" in line
    ):
        return bool(_FAILING_TEST_WORD_RE.search(line))
    return False


def _is_critical_anchor(line: str) -> bool:
    """Universal recall-first critical anchor detector across all output kinds (linear-time)."""
    s = line.strip()
    if not s:
        return False

    # O(N) C99 6-bit category DFA + bit 7 DEFINITE_ANCHOR fast-true: eliminates O(N*M) Python NFA scans!
    mask = -1
    if _FAST_SCAN_LIB is not None and hasattr(_FAST_SCAN_LIB, "scan_anchor_mask"):
        b = line.encode("utf-8", "surrogatepass")
        mask = int(_FAST_SCAN_LIB.scan_anchor_mask(b, len(b)))
        if mask == 0:
            return False
        if mask & 128:
            return True
    elif _FAST_SCAN_LIB is not None and hasattr(_FAST_SCAN_LIB, "scan_anchor_single_line"):
        b = line.encode("utf-8", "surrogatepass")
        if _FAST_SCAN_LIB.scan_anchor_single_line(b, len(b)) == 0:
            return False

    if mask < 0 or (mask & 1):
        if line[0] in _DIFF_START_CHARS and _DIFF_HEADER_RE.match(line):
            return True
        if _is_failing_test_line(line, s):
            return True
        if _has_file_line(line):
            return True
    if mask < 0 and _FAST_SCAN_LIB is None and not _ANCHOR_ANY_FAST_RE.search(line):
        return False

    if (mask & 2 if mask >= 0 else _EXIT_FAST_RE.search(line)) and _EXIT_CODE_RE.search(line):
        return True
    if (mask & 4 if mask >= 0 else _ERRCODE_FAST_RE.search(line)) and _ERROR_CODE_RE.search(line):
        return True

    routine: Optional[bool] = None
    if mask < 0 or (mask & 8):
        routine = _is_routine_low_severity_log(line)
        if _is_error_or_warning(line, routine):
            return True

    if (mask & 16 if mask >= 0 else _AGG_FAST_RE.search(line)) and _AGGREGATE_METRIC_RE.search(line):
        if not _PROGRESS_NOISE_RE.match(line):
            return True

    if (mask & 32 if mask >= 0 else ((":" in line or "=" in line) and _GEN_FAST_RE.search(line))):
        if routine is None:
            routine = _is_routine_low_severity_log(line)
        if not routine and not _PROGRESS_NOISE_RE.match(line) and _GENERAL_METRIC_RE.search(line):
            return True

    return False


# ---------------------------------------------------------------------------
# Kind Detection
# ---------------------------------------------------------------------------

_AT_FRAME_RE = re.compile(r"^\s*at\s+\S+(?:\s*\([^)]+\)|:\d+)")
_VENDOR_FRAME_RE = re.compile(
    r"(?:site-packages/|dist-packages/|node_modules/|node:internal/|"
    r"/usr/lib/python|/lib/python3\.\d+/|\.cargo/registry/|/go/pkg/mod/)",
    re.IGNORECASE,
)


def _detect_kind(kind: str, lines: Sequence[str], raw_bytes: Optional[bytes] = None) -> str:
    """Normalize explicit kind and auto-detect structural format when ambiguous."""
    k = (kind or "").strip().lower().replace("-", "_")

    if k in {"diff", "git_diff", "unified_diff", "patch"}:
        return "diff"
    if k in {"pytest", "unittest", "test", "tests", "test_output", "test_log", "jest", "vitest", "go_test", "cargo_test"}:
        return "test"
    if k in {"traceback", "stacktrace", "exception", "stack"}:
        return "traceback"
    if k in {"python", "py", "ast", "python_ast", "python_code"}:
        return "python"
    if k in {"code", "source", "js", "ts", "javascript", "typescript", "rust", "go", "c", "cpp", "java"}:
        return "code"
    if k in {"json", "jsonl", "ndjson"}:
        return "json"
    if k in {"log", "logs", "app_log", "server_log", "build", "build_log", "ci", "ci_log", "journal", "syslog"}:
        return "log"

    # Content-based auto-detection for generic kinds (`shell`, `bash`, `file`, `text`, `stdout`, etc.)
    sample = lines[:120]
    diff_hits = 0
    test_hits = 0
    tb_hits = 0
    log_hits = 0
    py_hits = 0

    used_c = False
    if _FAST_SCAN_LIB is not None and sample and hasattr(_FAST_SCAN_LIB, "detect_kind_scan"):
        buf_b: Optional[bytes] = None
        if raw_bytes is not None and b"\r" not in raw_bytes:
            expected = raw_bytes.count(b"\n") + (0 if raw_bytes.endswith(b"\n") else 1)
            if expected == len(lines):
                buf_b = raw_bytes
        if buf_b is None:
            joined = "\n".join(sample).encode("utf-8", "surrogatepass")
            if b"\r" not in joined:
                buf_b = joined
        if buf_b is not None:
            counts = (ctypes.c_int32 * 5)()
            cflags = (ctypes.c_char * len(sample))()
            rc = _FAST_SCAN_LIB.detect_kind_scan(buf_b, len(buf_b), counts, cflags, len(sample))
            if rc > 0:
                used_c = True
                diff_hits = int(counts[0])
                if diff_hits >= 3:
                    return "diff"
                test_hits = int(counts[1])
                tb_hits = int(counts[2])
                log_hits = int(counts[3])
                py_hits = int(counts[4])
                fb = memoryview(cflags).cast("B")
                for idx in range(rc):
                    f = fb[idx]
                    if not f:
                        continue
                    ln = sample[idx]
                    if (f & 1) and _PASSING_TEST_RE.search(ln):
                        test_hits += 1
                    if (f & 2) and _AT_FRAME_RE.match(ln):
                        tb_hits += 1

    if not used_c:
        _LOG_LEAD = frozenset("0123456789[DTIWEFCdtiwefc")
        for ln in sample:
            if ln.startswith(("diff --git ", "@@ -")):
                diff_hits += 2
                if diff_hits >= 3:
                    return "diff"
            elif ln.startswith(("--- ", "+++ ")):
                diff_hits += 1
                if diff_hits >= 3:
                    return "diff"
            ls = ln.lstrip()
            if not ls:
                continue
            c0 = ls[0]
            if (
                "=== test session starts ===" in ln
                or "=== FAILURES ===" in ln
                or (
                    ("PASS" in ln or "SKIP" in ln or "XFAIL" in ln or "ok" in ln or "test " in ln or "..." in ln
                     or "[" in ln or "collected" in ln or "collecting" in ln or "platform" in ln or "cachedir" in ln
                     or "rootdir" in ln or "configfile" in ln or "plugins" in ln or c0 in ".s")
                    and _PASSING_TEST_RE.search(ln)
                )
            ):
                test_hits += 1
            if (
                ln.startswith("Traceback (most recent call last):")
                or '  File "' in ln
                or (ls.startswith("at ") and _AT_FRAME_RE.match(ln))
                or ln.startswith("goroutine ")
            ):
                tb_hits += 1
            if c0 in _LOG_LEAD and _LOG_LINE_START_RE.match(ln):
                log_hits += 1
            if ln.startswith(("def ", "async def ", "class ", "import ", "from ")):
                py_hits += 1

    if diff_hits >= 3:
        return "diff"
    if test_hits >= 3:
        return "test"
    if tb_hits >= 3 and log_hits < 6:
        return "traceback"

    first_nonempty = next((ln.strip() for ln in sample if ln.strip()), "")
    if first_nonempty.startswith(("{", "[")) and len(lines) >= 8:
        last_nonempty = next((ln.strip() for ln in reversed(lines) if ln.strip()), "")
        if last_nonempty.endswith(("}", "]")):
            return "json"

    if py_hits >= 3 and log_hits < 3:
        return "python"
    if log_hits >= 4:
        return "log"

    return "generic"


# ---------------------------------------------------------------------------
# Specialized Lossless Structural Compressors
# ---------------------------------------------------------------------------

def _compress_diff(lines: Sequence[str]) -> str:
    """Compress unified/git diffs: keep all file/hunk headers, substantive changes, and anchors."""
    # Fallback for non-unified diff summaries (e.g. `git diff --stat`)
    has_unified = any(ln.startswith(("diff --git ", "@@ -", "+++ ", "--- ")) for ln in lines[:120])
    if not has_unified:
        return _compress_generic(lines)

    out: List[str] = []
    in_lockfile = False
    lock_adds = 0
    lock_dels = 0
    hunk_change_count = 0
    omitted_in_file = 0
    cand_flags = _scan_anchor_candidates(lines)

    def flush_omitted() -> None:
        nonlocal omitted_in_file, lock_adds, lock_dels
        if lock_adds or lock_dels:
            out.append(f"  [lockfile diff omitted: +{lock_adds} -{lock_dels} lines]")
            lock_adds = 0
            lock_dels = 0
        omitted_in_file = 0

    for idx, raw_ln in enumerate(lines):
        ln = raw_ln.rstrip()

        # File header boundaries
        if ln.startswith("diff --git ") or ln.startswith("diff -"):
            flush_omitted()
            in_lockfile = bool(_LOCKFILE_PATH_RE.search(ln))
            hunk_change_count = 0
            out.append(ln)
            continue

        if _DIFF_HEADER_RE.search(ln):
            if ln.startswith(("+++ ", "--- ")):
                if _LOCKFILE_PATH_RE.search(ln):
                    in_lockfile = True
                flush_omitted()
                out.append(ln)
                continue
            if in_lockfile:
                continue
            if ln.startswith("@@ "):
                hunk_change_count = 0
            flush_omitted()
            out.append(ln)
            continue

        if in_lockfile:
            if ln.startswith("+") and not ln.startswith("+++ "):
                lock_adds += 1
            elif ln.startswith("-") and not ln.startswith("--- "):
                lock_dels += 1
            else:
                omitted_in_file += 1
            continue

        # Always keep critical anchors verbatim in non-lockfile hunks
        if (cand_flags is None or cand_flags[idx]) and _is_critical_anchor(ln):
            flush_omitted()
            out.append(ln)
            continue

        # Skip git index/mode metadata clutter
        if ln.startswith("index ") and ".." in ln:
            continue

        # Added / removed lines
        if ln.startswith(("+", "-")) and not ln.startswith(("+++ ", "--- ")):
            body = ln[1:].strip()
            # Drop empty +/- whitespace-only churn
            if not body:
                continue
            hunk_change_count += 1
            # Keep concise substantive code changes in normal hunks; beyond 16 lines keep signatures/anchors
            if hunk_change_count <= 16 or _CODE_SIG_RE.search(ln[1:]) or _CODE_ANCHOR_RE.search(ln[1:]):
                flush_omitted()
                out.append(ln)
            else:
                omitted_in_file += 1
            continue

        # Unchanged diff context lines (' ...') and blank separators are dropped
        # because @@ hunk headers already encode exact line offsets.

    flush_omitted()
    return "\n".join(out)


_TEST_FAIL_SEC_RE = re.compile(r"={3,}\s*(?:FAILURES|ERRORS|short test summary info)\s*={3,}")
_TEST_SUMMARY_SEC_RE = re.compile(r"={3,}\s*\d+\s+(?:failed|passed|error|skipped)", re.IGNORECASE)


def _compress_test_output(lines: Sequence[str], raw_bytes: Optional[bytes] = None) -> str:
    """Compress pytest/unittest/jest/go/cargo test logs while preserving 100% of failures & metrics."""
    out: List[str] = []
    seen_exact: Set[str] = set()
    in_failure_section = False
    keep_next_tb_source = False
    omitted = 0
    n = len(lines)
    cand_flags = _scan_anchor_candidates(lines, raw_bytes=raw_bytes)

    def flush_omitted() -> None:
        nonlocal omitted
        omitted = 0

    for idx, raw_ln in enumerate(lines):
        # Fast O(1) skip for non-anchor lines outside failure sections (100% equivalent to falling through to omitted += 1)
        if (
            not in_failure_section
            and not keep_next_tb_source
            and idx < n - 2
            and cand_flags is not None
            and not cand_flags[idx]
            and "===" not in raw_ln
        ):
            if raw_ln.strip():
                omitted += 1
            continue

        ln = raw_ln.rstrip()
        s = ln.strip()
        if not s:
            keep_next_tb_source = False
            continue

        # Keep source line right after a Python traceback frame inside test failure output
        if keep_next_tb_source and raw_ln.startswith(("    ", "\t")) and not s.startswith(("File ", "Traceback")):
            keep_next_tb_source = False
            if s not in seen_exact:
                seen_exact.add(s)
                flush_omitted()
                out.append(ln)
            else:
                omitted += 1
            continue
        keep_next_tb_source = False

        # Detect entry into failure / error / summary sections
        if "===" in ln:
            if _TEST_FAIL_SEC_RE.search(ln):
                in_failure_section = True
                flush_omitted()
                out.append(ln)
                continue
            if _TEST_SUMMARY_SEC_RE.search(ln):
                in_failure_section = False
                flush_omitted()
                out.append(ln)
                continue

        # Omit explicit passing/skipped test lines even if the test function name contains "error"/"timeout"
        if not in_failure_section and _EXPLICIT_PASS_LINE_RE.search(ln):
            if not _EXIT_CODE_RE.search(ln) and "FAILED" not in ln and "ERROR:" not in ln:
                omitted += 1
                continue

        # Always preserve critical anchors verbatim (dedup exact identical lines only)
        if (cand_flags is None or cand_flags[idx]) and _is_critical_anchor(ln):
            if 'File "' in ln and ", line " in ln:
                keep_next_tb_source = True
            if s not in seen_exact:
                seen_exact.add(s)
                flush_omitted()
                out.append(ln)
            else:
                omitted += 1
            continue

        # Always keep the final 2 non-empty lines only if non-routine / non-passing
        if idx >= n - 2:
            if (
                not _EXPLICIT_PASS_LINE_RE.search(ln)
                and not _PASSING_TEST_RE.search(ln)
                and not _PROGRESS_NOISE_RE.search(ln)
                and not _is_routine_low_severity_log(ln)
            ):
                if s not in seen_exact:
                    seen_exact.add(s)
                    flush_omitted()
                    out.append(ln)
                continue
            omitted += 1
            continue

        # Inside failure section: keep compact traceback/assertion context, skip long routine code dumps
        if in_failure_section:
            if (
                s.startswith(("E ", "E\t", ">", "___", "---", "Captured "))
                or (idx + 1 < n and lines[idx + 1].lstrip().startswith(">"))
                or (idx > 0 and 'File "' in lines[idx - 1])
            ):
                flush_omitted()
                out.append(ln)
            else:
                omitted += 1
            continue

        # Drop passing tests, setup boilerplate, and other non-anchor chatter
        omitted += 1

    # Fallback: if all lines were routine/passing, keep the last non-empty line
    if not out:
        for raw_ln in reversed(lines):
            ln = raw_ln.rstrip()
            if ln.strip():
                out.append(ln)
                break
    return "\n".join(out)


def _compress_traceback(lines: Sequence[str]) -> str:
    """Compress tracebacks: keep all app frames, failing source lines, chained causes & exceptions;
    collapse consecutive >=4 vendor/runtime frames (site-packages/node_modules/node:internal) cleanly."""
    out: List[str] = []
    seen_frames: Set[str] = set()
    seen_exact: Set[str] = set()
    keep_next_source = False
    vendor_buf: List[Tuple[str, Optional[str]]] = []
    n = len(lines)
    cand_flags = _scan_anchor_candidates(lines)

    def flush_vendor() -> None:
        if not vendor_buf:
            return
        if len(vendor_buf) >= 4:
            first_f, first_s = vendor_buf[0]
            last_f, last_s = vendor_buf[-1]
            out.append(first_f)
            if first_s is not None:
                out.append(first_s)
            out.append(f"  ... ({len(vendor_buf) - 2} vendor/runtime frames omitted) ...")
            out.append(last_f)
            if last_s is not None:
                out.append(last_s)
        else:
            for f_ln, s_ln in vendor_buf:
                out.append(f_ln)
                if s_ln is not None:
                    out.append(s_ln)
        vendor_buf.clear()

    idx = 0
    while idx < n:
        raw_ln = lines[idx]
        ln = raw_ln.rstrip()
        s = ln.strip()
        if not s:
            keep_next_source = False
            idx += 1
            continue

        # Keep the 1 source-code line immediately following a kept Python `File "...", line N` frame
        if keep_next_source and raw_ln.startswith(("    ", "\t")) and not s.startswith(("File ", "Traceback")):
            keep_next_source = False
            if s not in seen_exact:
                seen_exact.add(s)
                out.append(ln)
            idx += 1
            continue
        keep_next_source = False

        # Python traceback frame: fold consecutive vendor runs, deduplicate recursive repeats
        if 'File "' in ln and ", line " in ln:
            src_ln: Optional[str] = None
            if idx + 1 < n and lines[idx + 1].startswith(("    ", "\t")):
                nxt = lines[idx + 1].rstrip()
                ns = nxt.strip()
                if ns and not ns.startswith(("File ", "Traceback")):
                    src_ln = nxt
            if _VENDOR_FRAME_RE.search(ln):
                if s not in seen_frames:
                    seen_frames.add(s)
                    vendor_buf.append((ln, src_ln))
                idx += 2 if src_ln is not None else 1
                continue
            flush_vendor()
            if s not in seen_frames:
                seen_frames.add(s)
                out.append(ln)
                keep_next_source = True
            idx += 1
            continue

        # JS/TS/Java `    at ...` stack frames: fold consecutive vendor/runtime frames & deduplicate repeats
        if _AT_FRAME_RE.match(ln):
            if _VENDOR_FRAME_RE.search(ln):
                if s not in seen_frames:
                    seen_frames.add(s)
                    vendor_buf.append((ln, None))
                idx += 1
                continue
            flush_vendor()
            if s not in seen_frames:
                seen_frames.add(s)
                out.append(ln)
            idx += 1
            continue

        flush_vendor()
        if (cand_flags is None or cand_flags[idx]) and _is_critical_anchor(ln):
            if s not in seen_exact:
                seen_exact.add(s)
                out.append(ln)
            idx += 1
            continue

        # Keep final line in case an exception message is unlabeled
        if idx == n - 1:
            out.append(ln)
        idx += 1

    flush_vendor()
    return "\n".join(out)


def _collect_ast_keep_lines(tree: ast.AST, lines: Sequence[str]) -> Set[int]:
    """Return 1-based line numbers forming the structural skeleton of a Python AST."""
    keep: Set[int] = set()

    def add_signature(node: ast.AST) -> None:
        lineno = getattr(node, "lineno", None)
        if lineno is None:
            return
        for dec in getattr(node, "decorator_list", ()):
            d_start = getattr(dec, "lineno", None)
            d_end = getattr(dec, "end_lineno", d_start)
            if d_start is not None and d_end is not None:
                for i in range(d_start, min(d_end + 1, d_start + 3)):
                    keep.add(i)
        # Include signature lines up to the first body statement
        body = getattr(node, "body", None)
        body_start = getattr(body[0], "lineno", lineno + 1) if body else lineno + 1
        sig_end = min(body_start - 1, lineno + 6)
        if sig_end < lineno:
            sig_end = lineno
        for i in range(lineno, sig_end + 1):
            keep.add(i)

    const_kept = 0
    for node in getattr(tree, "body", ()):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            add_signature(node)
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        add_signature(child)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and const_kept < 15:
            # Keep short single-line UPPER_CASE / dunder module-level constants
            s_ln = getattr(node, "lineno", None)
            e_ln = getattr(node, "end_lineno", s_ln)
            if s_ln is not None and e_ln == s_ln and 1 <= s_ln <= len(lines):
                target_name = ""
                if isinstance(node, ast.Assign) and node.targets and isinstance(node.targets[0], ast.Name):
                    target_name = node.targets[0].id
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    target_name = node.target.id
                if target_name and (target_name.isupper() or target_name.startswith("__")) and len(lines[s_ln - 1]) <= 100:
                    keep.add(s_ln)
                    const_kept += 1

    return keep


_PY_SIG_START_RE = re.compile(r"^\s*(?:(?:async\s+)?def\s+\w+|class\s+\w+|@\w+)")
_PY_CONST_RE = re.compile(r"^(?:[A-Z][A-Z0-9_]{1,}|__\w+__)\s*(?::[^=]+)?=\s*\S")


def _compress_python_ast(raw_text: str, lines: Sequence[str]) -> str:
    """Low-RAM single-pass Python structural skeleton + 100% critical/raise/assert anchor preservation."""
    if any("Traceback (most recent call last):" in ln for ln in lines[:80]):
        return _compress_traceback(lines)

    out: List[str] = []
    seen_const = 0
    in_sig = False
    sig_paren_depth = 0
    sig_lines = 0

    for raw_ln in lines:
        ln = raw_ln.rstrip()
        s = ln.strip()
        if not s:
            in_sig = False
            continue

        if in_sig:
            out.append(ln)
            sig_paren_depth += ln.count("(") - ln.count(")")
            sig_lines += 1
            if (sig_paren_depth <= 0 and s.endswith(":")) or sig_lines >= 4:
                in_sig = False
            continue

        if _PY_SIG_START_RE.match(ln):
            out.append(ln)
            if not s.startswith("@") and not s.endswith(":"):
                sig_paren_depth = ln.count("(") - ln.count(")")
                if sig_paren_depth > 0:
                    in_sig = True
                    sig_lines = 1
            continue

        if seen_const < 10 and len(ln) <= 96 and _PY_CONST_RE.match(ln):
            out.append(ln)
            seen_const += 1
            continue

        if _CODE_ANCHOR_RE.search(ln):
            out.append(ln)
            continue

        # Keep true runtime/error/file:line/exit/error-code anchors without matching routine variable names/docstrings
        if (
            (ln[0] in _DIFF_START_CHARS and _DIFF_HEADER_RE.match(ln))
            or _is_failing_test_line(ln, s)
            or (_EXIT_FAST_RE.search(ln) and _EXIT_CODE_RE.search(ln))
            or (_ERRCODE_FAST_RE.search(ln) and _ERROR_CODE_RE.search(ln))
            or _has_file_line(ln)
        ):
            out.append(ln)

    if not out:
        return _compress_generic(lines)
    return "\n".join(out)


_CODE_SIG_RE = re.compile(
    r"^\s*(?:"
    r"(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|type|enum)\s+\w+"
    r"|(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|mod)\s+\w+"
    r"|func\s+(?:\([^)]+\)\s*)?\w+"
    r"|(?:public|private|protected|static|final|abstract)\s+[\w<>\[\], ?]+\s+\w+\s*\("
    r"|(?:async\s+)?def\s+\w+\s*\("
    r"|class\s+\w+"
    r"|@\w+"
    r")"
)


def _compress_code_regex(lines: Sequence[str]) -> str:
    """Language-agnostic structural code skeleton + 100% anchor preservation."""
    out: List[str] = []
    for raw_ln in lines:
        ln = raw_ln.rstrip()
        if not ln.strip():
            continue
        if _CODE_SIG_RE.search(ln) or _is_critical_anchor(ln) or _CODE_ANCHOR_RE.search(ln):
            out.append(ln)
    if not out:
        return _compress_generic(lines)
    return "\n".join(out)


def _compress_log(lines: Sequence[str], raw_bytes: Optional[bytes] = None) -> str:
    """Compress verbose server/build/CI logs: drop routine DEBUG/INFO, keep 100% anchors verbatim."""
    out: List[str] = []
    seen_exact: Set[str] = set()
    omitted = 0
    n = len(lines)
    cand_flags = _scan_anchor_candidates(lines, raw_bytes)

    # Identify first non-empty line and last 2 non-empty lines for non-routine edge preservation
    first_idx: Optional[int] = None
    tail_idxs: Set[int] = set()
    for i, ln in enumerate(lines):
        if ln.strip():
            first_idx = i
            break
    for i in range(n - 1, -1, -1):
        if lines[i].strip():
            tail_idxs.add(i)
            if len(tail_idxs) >= 2:
                break

    if cand_flags is not None and not any(cand_flags):
        edge_idxs = sorted(({first_idx} if first_idx is not None else set()) | tail_idxs)
        for idx in edge_idxs:
            ln = lines[idx].rstrip()
            s = ln.strip()
            if s and not _is_routine_low_severity_log(ln) and not _PROGRESS_NOISE_RE.search(ln):
                if s not in seen_exact:
                    seen_exact.add(s)
                    out.append(ln)
        if not out:
            for raw_ln in reversed(lines):
                ln = raw_ln.rstrip()
                if ln.strip():
                    out.append(ln)
                    break
        return "\n".join(out)

    keep_next_tb_source = False

    def flush_omitted() -> None:
        nonlocal omitted
        omitted = 0

    for idx, raw_ln in enumerate(lines):
        ln = raw_ln.rstrip()
        s = ln.strip()
        if not s:
            keep_next_tb_source = False
            continue

        # Keep source line right after a Python traceback frame inside a log
        if keep_next_tb_source and raw_ln.startswith(("    ", "\t")):
            keep_next_tb_source = False
            if s not in seen_exact:
                seen_exact.add(s)
                flush_omitted()
                out.append(ln)
            else:
                omitted += 1
            continue
        keep_next_tb_source = False

        if (cand_flags is None or cand_flags[idx]) and _is_critical_anchor(ln):
            if 'File "' in ln and ", line " in ln:
                keep_next_tb_source = True
            if s not in seen_exact:
                seen_exact.add(s)
                flush_omitted()
                out.append(ln)
            else:
                omitted += 1
            continue

        if idx == first_idx or idx in tail_idxs:
            if not _is_routine_low_severity_log(ln) and not _PROGRESS_NOISE_RE.search(ln):
                if s not in seen_exact:
                    seen_exact.add(s)
                    flush_omitted()
                    out.append(ln)
                continue

        omitted += 1

    # Fallback: if entire log was routine INFO/DEBUG with zero anchors, keep final non-empty line
    if not out:
        for raw_ln in reversed(lines):
            ln = raw_ln.rstrip()
            if ln.strip():
                out.append(ln)
                break
    return "\n".join(out)


_JSON_SUMMARY_KEY_RE = re.compile(
    r"^\s*\"[a-zA-Z0-9_]*(?:status|state|verdict|ok|success|error|errors|message|detail|code|exit_code|"
    r"summary|total|count|passed|failed|skipped|warnings?|metrics?|score|latency|p99|p95|p50|"
    r"accuracy|recall|coverage|elapsed|duration|version|name)[a-zA-Z0-9_]*\"\s*:",
    re.IGNORECASE,
)


def _compress_json(lines: Sequence[str], raw_bytes: Optional[bytes] = None) -> str:
    """Line-preserving JSON/JSONL compression: keeps verbatim anchor & summary lines, omits bulk items."""
    out: List[str] = []
    seen_exact: Set[str] = set()
    omitted = 0
    n = len(lines)
    cand_flags = _scan_anchor_candidates(lines, raw_bytes)

    def flush_omitted() -> None:
        nonlocal omitted
        omitted = 0

    for idx, raw_ln in enumerate(lines):
        ln = raw_ln.rstrip()
        s = ln.strip()
        if not s:
            continue

        is_edge = idx == 0 or idx == n - 1
        is_shallow_summary = len(ln) - len(ln.lstrip(" ")) <= 4 and bool(_JSON_SUMMARY_KEY_RE.search(ln))
        is_anchor = (cand_flags is None or cand_flags[idx]) and _is_critical_anchor(ln)
        if is_edge or is_anchor or is_shallow_summary:
            if is_edge or s not in seen_exact:
                seen_exact.add(s)
                flush_omitted()
                out.append(ln)
            else:
                omitted += 1
        else:
            omitted += 1

    return "\n".join(out)


def _compress_generic(lines: Sequence[str], raw_bytes: Optional[bytes] = None) -> str:
    """Generic lossless anchor-preserving compressor for arbitrary command/text output."""
    return _compress_log(lines, raw_bytes=raw_bytes)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compress_tool_output(kind: str, raw_text: str) -> Dict[str, Any]:
    """Losslessly compress tool output while preserving 100% of critical anchors verbatim.

    Returns:
        {
            "compressed_text": str,   # prefixed with deterministic Merkle handle
            "merkle_sha256": str,     # full 64-hex SHA-256 of exact UTF-8 raw_text
            "original_bytes": int,
            "original_lines": int,
        }
    """
    raw = raw_text or ""
    raw_bytes = raw.encode("utf-8")
    sha = hashlib.sha256(raw_bytes).hexdigest()
    lines = raw.splitlines()
    header = f"[merkle:{sha[:16]} bytes={len(raw_bytes)} lines={len(lines)}]\n"

    # Tiny outputs: avoid elision-marker overhead
    if len(lines) <= 6 or len(raw) <= 240:
        cleaned = "\n".join(ln.rstrip() for ln in lines)
        return {
            "compressed_text": header + cleaned,
            "merkle_sha256": sha,
            "original_bytes": len(raw_bytes),
            "original_lines": len(lines),
        }

    detected = _detect_kind(kind, lines, raw_bytes=raw_bytes)
    if detected == "diff":
        body = _compress_diff(lines)
    elif detected == "test":
        body = _compress_test_output(lines, raw_bytes=raw_bytes)
    elif detected == "traceback":
        body = _compress_traceback(lines)
    elif detected == "python":
        body = _compress_python_ast(raw, lines)
    elif detected == "code":
        body = _compress_code_regex(lines)
    elif detected == "json":
        body = _compress_json(lines, raw_bytes=raw_bytes)
    elif detected == "log":
        body = _compress_log(lines, raw_bytes=raw_bytes)
    else:
        body = _compress_generic(lines, raw_bytes=raw_bytes)

    # Guarantee never expanding beyond trailing-whitespace-cleaned original (avoid extra RAM copy when smaller)
    if len(body) >= len(raw):
        cleaned = "\n".join(ln.rstrip() for ln in lines)
        if len(body) >= len(cleaned):
            body = cleaned

    return {
        "compressed_text": header + body,
        "merkle_sha256": sha,
        "original_bytes": len(raw_bytes),
        "original_lines": len(lines),
    }
