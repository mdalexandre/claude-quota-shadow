/*
 * _fast_scan.c - GIL-free C99 Aho-Corasick candidate scanner & shape-folder
 * for output_compressor.py and active.py.
 *
 * Guarantees:
 *   1. Soundness (Zero False Negatives): scan_anchor_lines() marks flags[i] = 1
 *      for a strict mathematical superset of every line where Python's
 *      _is_critical_anchor(line) returns True. Python verifies all marked lines
 *      with exact _is_critical_anchor(), guaranteeing 100% bit-identical output.
 *   2. Exactness: shape_fold_utf8() reproduces active._shape_fold_text() exact
 *      digit/whitespace/repeat normalization and >=4 run folding while immune-
 *      marking salient lines via a second exact Aho-Corasick automaton.
 *   3. Thread-safety: All automata are immutable after one-time pthread_once init;
 *      every scan call is 100% stateless/reentrant and runs with Python's GIL released.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define AC_ALPHA 128

typedef struct {
    int32_t next[AC_ALPHA];
    uint8_t out_mask; /* bit 0: unconditional anchor kw; bit 1: gen kw (needs : or =); bit 2: salient kw */
} ACNode;

typedef struct {
    ACNode *nodes;
    size_t count;
    size_t cap;
} ACDFA;

static ACDFA g_anchor_dfa;
static ACDFA g_salient_dfa;
static ACDFA g_constraint_dfa;
static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;

static inline uint8_t ascii_lower(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
}

static void ac_init(ACDFA *dfa) {
    dfa->cap = 1024;
    dfa->count = 1;
    dfa->nodes = (ACNode *)calloc(dfa->cap, sizeof(ACNode));
}

static int32_t ac_alloc_node(ACDFA *dfa) {
    if (dfa->count >= dfa->cap) {
        size_t ncap = dfa->cap * 2;
        ACNode *nn = (ACNode *)realloc(dfa->nodes, ncap * sizeof(ACNode));
        if (!nn) return -1;
        memset(nn + dfa->cap, 0, (ncap - dfa->cap) * sizeof(ACNode));
        dfa->nodes = nn;
        dfa->cap = ncap;
    }
    return (int32_t)(dfa->count++);
}

static void ac_add_pattern(ACDFA *dfa, const char *pat, uint8_t bit) {
    int32_t cur = 0;
    for (const unsigned char *p = (const unsigned char *)pat; *p; ++p) {
        uint8_t ch = ascii_lower(*p);
        if (ch >= AC_ALPHA) continue;
        int32_t nxt = dfa->nodes[cur].next[ch];
        if (nxt == 0) {
            nxt = ac_alloc_node(dfa);
            if (nxt < 0) return;
            dfa->nodes[cur].next[ch] = nxt;
        }
        cur = nxt;
    }
    dfa->nodes[cur].out_mask |= bit;
}

static void ac_build(ACDFA *dfa) {
    int32_t *fail = (int32_t *)calloc(dfa->count, sizeof(int32_t));
    int32_t *queue = (int32_t *)malloc(dfa->count * sizeof(int32_t));
    if (!fail || !queue) {
        free(fail);
        free(queue);
        return;
    }
    size_t qh = 0, qt = 0;
    for (int c = 0; c < AC_ALPHA; ++c) {
        int32_t u = dfa->nodes[0].next[c];
        if (u != 0) {
            fail[u] = 0;
            queue[qt++] = u;
        }
    }
    while (qh < qt) {
        int32_t u = queue[qh++];
        int32_t f = fail[u];
        dfa->nodes[u].out_mask |= dfa->nodes[f].out_mask;
        for (int c = 0; c < AC_ALPHA; ++c) {
            int32_t v = dfa->nodes[u].next[c];
            if (v != 0) {
                fail[v] = dfa->nodes[f].next[c];
                queue[qt++] = v;
            } else {
                dfa->nodes[u].next[c] = dfa->nodes[f].next[c];
            }
        }
    }
    free(fail);
    free(queue);
}

static void init_automata(void) {
    /* Category-tagged anchor DFA (exact superset of every _is_critical_anchor branch):
       bit 0 (1u):  structural (failing-test words, file:line special tokens)
       bit 1 (2u):  exit (_EXIT_FAST_RE except rc=)
       bit 2 (4u):  errcode (_ERRCODE_FAST_RE)
       bit 3 (8u):  exc (_EXC_FAST_RE)
       bit 4 (16u): agg (_AGG_FAST_RE)
       bit 5 (32u): gen (_GEN_FAST_RE; requires ':' or '=')
       bit 6 (64u): rc (activates bit 1 when ':' or '=' present) */
    static const char *const k_struct[] = {
        "fail", "xpass", "xfail", "not ok", "broken", "assertion",
        ", line ", "file:", "build:", "workspace:",
        NULL
    };
    static const char *const k_exit[] = {
        "exit", "return", "signal", "terminat",
        NULL
    };
    static const char *const k_errcode[] = {
        "err", "critical", "fatal", "failed", "deadlock", "panic",
        "sqlstate", "ora-", "pg::", "http",
        NULL
    };
    static const char *const k_exc[] = {
        "traceback", "during handling", "direct cause", "caused by:",
        "error", "exception", "fault", "panic", "violation", "abort", "interrupt",
        "fatal", "critical", "segfault", "sigsegv", "sigkill", "sigabrt", "sigterm",
        "oom", "crash", "deadlock", "uncaught", "unhandled",
        "err", "warn", "alert", "severe", "timeout", "timed", "time out", "time\tout",
        "refused", "denied", "overflow",
        "assertion", "corrupt", "mismatch", "invariant ", "invariant\t", "hard gate ",
        NULL
    };
    static const char *const k_agg[] = {
        "failed", "error", "xfailed", "xpassed", "warning",
        "deselected", "changed", "ran ", "ran\t", "test:", "tests:", "test run", "tests run",
        "p50", "p90", "p95", "p99", "throughput", "qps", "rps", "tps", "ops/s",
        "tok", "ttft", "tpot", "ram", "rss", "mem", "vram",
        "accuracy", "recall", "precision", "f1", "auc", "perplexity", "bleu", "rouge",
        "score", "coverage", "hit", "rate", "ratio", "savings", "reduction",
        "speedup", "multiplier", "cost", "lockout", "violation",
        "summary", "metric", "benchmark", "stats", "statistics", "total", "overall", "final", "result", "verdict",
        NULL
    };
    static const char *const k_gen[] = {
        "latency", "elapsed", "duration", "runtime", "wall",
        "memory", "ram", "rss", "cpu", "tokens", "cost", "budget", "quota",
        "rate", "ratio", "loss", "delta", "baseline",
        "median", "mean", "avg", "average", "max", "min",
        NULL
    };

    /* Salient keywords for active.py:_SALIENT_RE (exact match incl. exit code [1-9]) */
    static const char *const k_salient[] = {
        "error", "critical", "fatal", "failed", "assertionerror", "traceback",
        "exception", "valueerror", "typeerror", "keyerror",
        "exit code 1", "exit code 2", "exit code 3", "exit code 4", "exit code 5",
        "exit code 6", "exit code 7", "exit code 8", "exit code 9",
        "critical_token", "kpi_", "constraint_",
        NULL
    };

    ac_init(&g_anchor_dfa);
    for (size_t i = 0; k_struct[i]; ++i) ac_add_pattern(&g_anchor_dfa, k_struct[i], 1u);
    for (size_t i = 0; k_exit[i]; ++i) ac_add_pattern(&g_anchor_dfa, k_exit[i], 2u);
    for (size_t i = 0; k_errcode[i]; ++i) ac_add_pattern(&g_anchor_dfa, k_errcode[i], 4u);
    for (size_t i = 0; k_exc[i]; ++i) ac_add_pattern(&g_anchor_dfa, k_exc[i], 8u);
    for (size_t i = 0; k_agg[i]; ++i) ac_add_pattern(&g_anchor_dfa, k_agg[i], 16u);
    for (size_t i = 0; k_gen[i]; ++i) ac_add_pattern(&g_anchor_dfa, k_gen[i], 32u);
    ac_add_pattern(&g_anchor_dfa, "rc", 64u);
    ac_build(&g_anchor_dfa);

    ac_init(&g_salient_dfa);
    for (size_t i = 0; k_salient[i]; ++i) ac_add_pattern(&g_salient_dfa, k_salient[i], 4u);
    ac_build(&g_salient_dfa);

    /* Exact superset keywords for context_compactor._CONSTRAINT_LINE_RE */
    static const char *const k_cons[] = {
        "must", "never", "do not", "don't", "cannot", "can't", "shall",
        "forbid", "prohibit", "disallow", "strictly", "always", "require",
        "mandatory", "invariant", "constraint", "policy", "rule", "guideline", "hard gate",
        "preserve", "stdlib", "zero-", "zero ", "no network", "no external",
        "compatib", "read-only", "read only", "fail-", "fail ",
        "budget", "quota", "cap", "limit", "deadline", "sla", "slo",
        "at most", "at least", "no more", "under ", "below ", "above ", "within ",
        "should", "avoid", "ensure", "keep all", "only ", "<=", ">=",
        "goal", "target", "format", "schema", "note", "important",
        NULL
    };
    ac_init(&g_constraint_dfa);
    for (size_t i = 0; k_cons[i]; ++i) ac_add_pattern(&g_constraint_dfa, k_cons[i], 2u);
    /* Bit 3 (8u): Exact superset keywords for context_compactor._EXTRA_ERROR_RE */
    static const char *const k_extra_err[] = {
        "unresolved", "still", "not fixed", "unfixed", "blocker", "blocked",
        "regression", "broken", "stack", "stderr", "failed", "unable", "could not",
        "invalid", "missing", "not found", "unexpected", "refused", "denied",
        "traceback", "exception", "error", "failure", "panic", "crash",
        "deadlock", "race", "root", "todo", "fixme", "bug",
        NULL
    };
    for (size_t i = 0; k_extra_err[i]; ++i) ac_add_pattern(&g_constraint_dfa, k_extra_err[i], 8u);
    /* Bit 4 (16u): Exact superset keywords for _ROUTINE_LOG_LEVEL_RE | _EXPLICIT_PASS_LINE_RE | _PROGRESS_NOISE_RE | _PASSING_TEST_RE */
    static const char *const k_noise[] = {
        "debug", "trace", "info", "verbose", "notice", "level",
        "passed", "skipped", "xfailed", "pass ", "pass\t", "pass:", "ok ", "ok\t", " ok", "\tok", "test ", "...",
        "platform ", "cachedir:", "rootdir:", "configfile:", "plugins:", "collecting", "collected",
        "downloading", "installing", "using cached", "requirement already", "building wheel",
        "created wheel", "successfully", "fetching", "unpacking", "resolving", "preparing",
        "copying", "compiling", "linking", "processing", "progress:", "scanning", "checking",
        "%", "----", "====", "####", "****",
        NULL
    };
    for (size_t i = 0; k_noise[i]; ++i) ac_add_pattern(&g_constraint_dfa, k_noise[i], 16u);
    ac_build(&g_constraint_dfa);
}

static inline int is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static inline int is_upper(uint8_t c) { return c >= 'A' && c <= 'Z'; }
static inline int is_alnum(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

/*
 * Check line-start structural triggers (_DIFF_HEADER_RE, _FAILING_TEST_LINE_RE, "at " frames).
 */
static inline int check_line_start(const uint8_t *p, size_t len) {
    if (len == 0) return 0;
    /* _DIFF_START_CHARS: d - + @ r c n B */
    uint8_t c0 = p[0];
    if (c0 == 'd' && len >= 5 && (memcmp(p, "diff ", 5) == 0 || memcmp(p, "delet", 5) == 0)) return 1;
    if ((c0 == '-' || c0 == '+') && len >= 3 && p[1] == c0 && p[2] == c0) return 1;
    if (c0 == '@' && len >= 3 && p[1] == '@' && p[2] == ' ') return 1;
    if (c0 == 'r' && len >= 7 && memcmp(p, "rename ", 7) == 0) return 1;
    if (c0 == 'c' && len >= 5 && memcmp(p, "copy ", 5) == 0) return 1;
    if (c0 == 'n' && len >= 4 && memcmp(p, "new ", 4) == 0) return 1;
    if (c0 == 'B' && len >= 7 && memcmp(p, "Binary ", 7) == 0) return 1;

    /* Strip leading ASCII whitespace for _FAILING_TEST_LINE_RE & "at " stack frames */
    size_t s = 0;
    while (s < len && (p[s] == ' ' || p[s] == '\t')) ++s;
    if (s >= len) return 0;
    const uint8_t *sp = p + s;
    size_t slen = len - s;
    uint8_t sc = sp[0];
    if (sc >= 0x80) return 1; /* covers ● ✕ ✖ × UTF-8 failing-test markers */
    if (sc == 'n' && slen >= 4 && memcmp(sp, "not", 3) == 0 && (sp[3] == ' ' || sp[3] == '\t')) return 1;
    if (sc == 'E' && slen >= 3 && (sp[1] == ' ' || sp[1] == '\t' || memcmp(sp, "Expected", 8) == 0)) return 1;
    if (sc == '>' && slen >= 2 && (sp[1] == ' ' || sp[1] == '\t')) return 1;
    if (sc == 'R' && slen >= 8 && memcmp(sp, "Received", 8) == 0) return 1;
    if (sc == 'A' && slen >= 6 && memcmp(sp, "Actual", 6) == 0) return 1;
    if (sc == '=' && slen >= 3 && sp[1] == '=' && sp[2] == '=') return 1;
    if (sc == '_' && slen >= 3 && sp[1] == '_' && sp[2] == '_') return 1;
    if (sc == 'F' && slen >= 4 && memcmp(sp, "FAIL", 4) == 0) return 1;
    if (sc == '-' && slen >= 3 && sp[1] == '-' && sp[2] == '-') return 1;
    if (sc == 'a' && slen >= 3 && sp[1] == 't' && sp[2] == ' ') return 1;
    return 0;
}

/* Exact check for (?<![.\w])\d+\s+(?:tests?\s+)?(?:passed|skipped)\b starting at word p[i..] */
static inline int is_digit_preceded_pass_skip(const uint8_t *p, size_t len, size_t i) {
    if (i == 0) return 0;
    uint8_t cl = ascii_lower(p[i]);
    size_t wlen = 0;
    if (cl == 'p' && i + 6 <= len &&
        ascii_lower(p[i + 1]) == 'a' && ascii_lower(p[i + 2]) == 's' && ascii_lower(p[i + 3]) == 's' &&
        ascii_lower(p[i + 4]) == 'e' && ascii_lower(p[i + 5]) == 'd') {
        wlen = 6;
    } else if (cl == 's' && i + 7 <= len &&
               ascii_lower(p[i + 1]) == 'k' && ascii_lower(p[i + 2]) == 'i' && ascii_lower(p[i + 3]) == 'p' &&
               ascii_lower(p[i + 4]) == 'p' && ascii_lower(p[i + 5]) == 'e' && ascii_lower(p[i + 6]) == 'd') {
        wlen = 7;
    } else {
        return 0;
    }
    if (i + wlen < len && (p[i + wlen] >= 0x80 || (is_alnum(p[i + wlen]) || p[i + wlen] == '_'))) return 0;
    size_t bk = i;
    if (bk == 0 || (p[bk - 1] != ' ' && p[bk - 1] != '\t')) return 0;
    while (bk > 0 && (p[bk - 1] == ' ' || p[bk - 1] == '\t')) --bk;
    /* Optional "test" or "tests" before passed */
    if (bk >= 5 && ascii_lower(p[bk - 5]) == 't' && ascii_lower(p[bk - 4]) == 'e' &&
        ascii_lower(p[bk - 3]) == 's' && ascii_lower(p[bk - 2]) == 't' && ascii_lower(p[bk - 1]) == 's' &&
        (bk == 5 || p[bk - 6] == ' ' || p[bk - 6] == '\t')) {
        bk -= 5;
        while (bk > 0 && (p[bk - 1] == ' ' || p[bk - 1] == '\t')) --bk;
    } else if (bk >= 4 && ascii_lower(p[bk - 4]) == 't' && ascii_lower(p[bk - 3]) == 'e' &&
               ascii_lower(p[bk - 2]) == 's' && ascii_lower(p[bk - 1]) == 't' &&
               (bk == 4 || p[bk - 5] == ' ' || p[bk - 5] == '\t')) {
        bk -= 4;
        while (bk > 0 && (p[bk - 1] == ' ' || p[bk - 1] == '\t')) --bk;
    }
    if (bk == 0 || !is_digit(p[bk - 1])) return 0;
    while (bk > 0 && is_digit(p[bk - 1])) --bk;
    if (bk > 0 && (p[bk - 1] == '.' || p[bk - 1] == '_' || is_alnum(p[bk - 1]) || p[bk - 1] >= 0x80)) return 0;
    return 1;
}

/*
 * Scan raw UTF-8 text split on '\n' (matching Python splitlines for standard LF/CRLF).
 * Writes 0 or 1 into out_flags[0..n_lines-1].
 * Returns number of lines marked as candidates, or -1 on error.
 */
int64_t scan_anchor_lines(
    const uint8_t *buf,
    size_t buf_len,
    uint8_t *out_flags,
    size_t max_lines
) {
    pthread_once(&g_init_once, init_automata);
    const ACNode *nodes = g_anchor_dfa.nodes;
    size_t line_idx = 0;
    int64_t hits = 0;
    size_t pos = 0;

    while (pos <= buf_len && line_idx < max_lines) {
        if (pos == buf_len) break;
        size_t start = pos;
        const uint8_t *nl = (const uint8_t *)memchr(buf + pos, '\n', buf_len - pos);
        size_t end = nl ? (size_t)(nl - buf) : buf_len;
        size_t line_end = end;
        if (line_end > start && buf[line_end - 1] == '\r') --line_end;
        size_t len = line_end - start;
        const uint8_t *p = buf + start;

        uint8_t hit = 0;
        if (len > 0) {
            if (check_line_start(p, len)) {
                hit = 1;
            } else {
                int32_t state = 0;
                uint8_t mask = 0;
                int has_colon_eq = 0;
                for (size_t i = 0; i < len; ++i) {
                    uint8_t c = p[i];
                    if (c == ':' || c == '=') {
                        has_colon_eq = 1;
                        /* Fast check for file.ext:123 (dot within 1..8 chars before ':' and digit after ':') */
                        if (c == ':' && i + 1 < len && is_digit(p[i + 1])) {
                            size_t back = (i > 9) ? (i - 9) : 0;
                            for (size_t k = i; k > back; --k) {
                                uint8_t bk = p[k - 1];
                                if (bk == '.') {
                                    if (k - 1 > 0 && is_alnum(p[k - 2])) {
                                        hit = 1;
                                        break;
                                    }
                                } else if (!is_alnum(bk)) {
                                    break;
                                }
                            }
                            if (hit) break;
                        }
                    } else if (c == 'N' && i + 5 < len && p[i + 1] == 'O' && p[i + 2] == 'T' && (p[i + 3] == ' ' || p[i + 3] == '\t')) {
                        /* Covers \bNOT\s+OK\b with arbitrary spaces/tabs */
                        hit = 1;
                        break;
                    } else if ((c == '4' || c == '5') && i + 2 < len && is_digit(p[i + 1]) && is_digit(p[i + 2])) {
                        /* Exact superset of _ERROR_CODE_RE [45]\d{2} branches:
                           (a) status(?:_code)?\s*[:=]\s*[45]\d{2}\b
                           (b) \b[45]\d{2}\s+(?:Bad|Unauthorized|Forbidden|Not|Method|Conflict|Gone|Unprocessable|Too|Internal|Service|Gateway)...
                           (HTTP [45]\d{2} is already covered by "http" in g_anchor_dfa.) */
                        int left_wb = (i == 0 || !is_alnum(p[i - 1]));
                        int right_wb = (i + 3 == len || !is_alnum(p[i + 3]));
                        if (left_wb && right_wb) {
                            /* Check (b): whitespace + HTTP reason-phrase initial */
                            size_t fwd = i + 3;
                            if (fwd < len && (p[fwd] == ' ' || p[fwd] == '\t')) {
                                while (fwd < len && (p[fwd] == ' ' || p[fwd] == '\t')) ++fwd;
                                if (fwd < len) {
                                    uint8_t rc0 = p[fwd];
                                    if (rc0 == 'B' || rc0 == 'U' || rc0 == 'F' || rc0 == 'N' || rc0 == 'M' ||
                                        rc0 == 'C' || rc0 == 'G' || rc0 == 'T' || rc0 == 'I' || rc0 == 'S') {
                                        hit = 1;
                                        break;
                                    }
                                }
                            }
                            /* Check (a): status(?:_code)?\s*[:=]\s* before [45]\d{2} */
                            size_t bk = i;
                            while (bk > 0 && (p[bk - 1] == ' ' || p[bk - 1] == '\t')) --bk;
                            if (bk > 0 && (p[bk - 1] == ':' || p[bk - 1] == '=')) {
                                --bk;
                                while (bk > 0 && (p[bk - 1] == ' ' || p[bk - 1] == '\t')) --bk;
                                if (bk >= 5 && ascii_lower(p[bk - 5]) == '_' && ascii_lower(p[bk - 4]) == 'c' &&
                                    ascii_lower(p[bk - 3]) == 'o' && ascii_lower(p[bk - 2]) == 'd' && ascii_lower(p[bk - 1]) == 'e') {
                                    bk -= 5;
                                }
                                if (bk >= 6 &&
                                    ascii_lower(p[bk - 6]) == 's' && ascii_lower(p[bk - 5]) == 't' &&
                                    ascii_lower(p[bk - 4]) == 'a' && ascii_lower(p[bk - 3]) == 't' &&
                                    ascii_lower(p[bk - 2]) == 'u' && ascii_lower(p[bk - 1]) == 's') {
                                    hit = 1;
                                    break;
                                }
                            }
                        }
                    } else if (c == 'E' && i + 2 < len && is_upper(p[i + 1]) && is_upper(p[i + 2])) {
                        /* Covers \bE[A-Z]{2,} (ENOENT, EACCES, ECONNREFUSED, etc.) */
                        if (i == 0 || !is_alnum(p[i - 1])) {
                            hit = 1;
                            break;
                        }
                    } else if ((c == 'T' || c == 'C' || c == 'E' || c == 'F' || c == 'W' ||
                                c == 't' || c == 'c' || c == 'e' || c == 'f' || c == 'w') && i + 3 < len) {
                        /* Covers \b(?:TS|CS|E|F|W)\d{3} (case-insensitive to match _ERRCODE_FAST_RE) */
                        uint8_t cl = ascii_lower(c);
                        if (i == 0 || !is_alnum(p[i - 1])) {
                            if ((cl == 't' || cl == 'c') && i + 4 < len &&
                                ascii_lower(p[i + 1]) == 's' &&
                                is_digit(p[i + 2]) && is_digit(p[i + 3]) && is_digit(p[i + 4])) {
                                hit = 1;
                                break;
                            }
                            if ((cl == 'e' || cl == 'f' || cl == 'w') &&
                                is_digit(p[i + 1]) && is_digit(p[i + 2]) && is_digit(p[i + 3])) {
                                hit = 1;
                                break;
                            }
                        }
                    } else if ((c == 'p' || c == 'P' || c == 's' || c == 'S') &&
                               is_digit_preceded_pass_skip(p, len, i)) {
                        hit = 1;
                        break;
                    }

                    if (c < AC_ALPHA) {
                        state = nodes[state].next[ascii_lower(c)];
                        uint8_t om = nodes[state].out_mask;
                        if (om) {
                            mask |= om;
                            if (mask & 31u) {
                                hit = 1;
                                break;
                            }
                        }
                    } else {
                        state = 0;
                    }
                }
                if (!hit && (mask & 96u) && has_colon_eq) {
                    hit = 1;
                }
            }
        }

        out_flags[line_idx++] = hit;
        hits += hit;
        pos = nl ? (end + 1) : buf_len;
    }

    return hits;
}

static inline int is_word_ascii(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

/*
 * Check if line starts (after ASCII whitespace) with one of _AGGREGATE_METRIC_RE's
 * digit-free summary labels: SUMMARY|METRIC|METRICS|BENCHMARK|STATS|STATISTICS|TOTAL|OVERALL|FINAL|RESULT|RESULTS|VERDICT
 */
static int starts_with_agg_label(const uint8_t *p, size_t len) {
    size_t i = 0;
    while (i < len && (p[i] == ' ' || p[i] == '\t')) ++i;
    if (i >= len) return 0;
    static const char *const labels[] = {
        "summary", "metric", "benchmark", "stats", "statistics",
        "total", "overall", "final", "result", "verdict", NULL
    };
    for (int k = 0; labels[k]; ++k) {
        size_t ll = strlen(labels[k]);
        if (i + ll <= len) {
            int eq = 1;
            for (size_t j = 0; j < ll; ++j) {
                if (ascii_lower(p[i + j]) != (uint8_t)labels[k][j]) { eq = 0; break; }
            }
            if (eq) return 1;
        }
    }
    return 0;
}

static inline int is_exc_left_sep(uint8_t c) {
    return c == ' ' || c == '\t' || c == '[' || c == '(' || c == '|' || c == ':' || c == ',' || c == ';' || c == '"' || c == '\'';
}

static inline int is_exc_right_sep(uint8_t c) {
    return c == ' ' || c == '\t' || c == ']' || c == ')' || c == '|' || c == ':' || c == ',' || c == ';' || c == '"' || c == '\'';
}

static int maybe_routine_log_prefix(const uint8_t *p, size_t len) {
    /* Conservative superset of _ROUTINE_LOG_LEVEL_RE in the first 72 bytes */
    size_t lim = (len < 72) ? len : 72;
    static const char *const rkw[] = {"debug", "trace", "info", "verbose", "notice", "level", NULL};
    for (int k = 0; rkw[k]; ++k) {
        size_t kl = strlen(rkw[k]);
        if (kl > lim) continue;
        for (size_t i = 0; i + kl <= lim; ++i) {
            int eq = 1;
            for (size_t j = 0; j < kl; ++j) {
                if (ascii_lower(p[i + j]) != (uint8_t)rkw[k][j]) { eq = 0; break; }
            }
            if (eq) return 1;
        }
    }
    return 0;
}

/*
 * Strict sound subset of _EXCEPTION_ERROR_RE: checks if a proven ASCII word-bounded
 * unambiguous error/crash/timeout keyword (or non-routine separator-bounded ERROR/WARN) occurs.
 */
static int has_definite_exc_word(const uint8_t *p, size_t len) {
    static const char *const kw[] = {
        "timeout", "fatal", "critical", "panic", "segfault", "sigsegv", "sigkill",
        "sigabrt", "sigterm", "oomkilled", "crashloopbackoff", "deadlock",
        "uncaught", "unhandled", "oom", "corrupt", "corrupted", "corruption",
        "mismatch", "connection refused", "permission denied", "access denied",
        "out of memory", "segmentation fault", "stack overflow", "assertion failed",
        NULL
    };
    for (int k = 0; kw[k]; ++k) {
        size_t kl = strlen(kw[k]);
        if (kl > len) continue;
        uint8_t first = (uint8_t)kw[k][0];
        for (size_t i = 0; i + kl <= len; ++i) {
            if (ascii_lower(p[i]) != first) continue;
            if (i > 0 && (p[i - 1] >= 0x80 || is_word_ascii(p[i - 1]))) continue;
            size_t end = i + kl;
            if (end < len && (p[end] >= 0x80 || is_word_ascii(p[end]))) continue;
            int eq = 1;
            for (size_t j = 1; j < kl; ++j) {
                if (ascii_lower(p[i + j]) != (uint8_t)kw[k][j]) { eq = 0; break; }
            }
            if (eq) return 1;
        }
    }
    /* When guaranteed non-routine, separator-bounded ERROR/ERR/WARN/WARNING/ALERT/SEVERE is 100% proven anchor */
    if (!maybe_routine_log_prefix(p, len)) {
        static const char *const sep_kw[] = {"error", "warning", "warn", "err", "alert", "severe", NULL};
        for (int k = 0; sep_kw[k]; ++k) {
            size_t kl = strlen(sep_kw[k]);
            if (kl > len) continue;
            uint8_t first = (uint8_t)sep_kw[k][0];
            for (size_t i = 0; i + kl <= len; ++i) {
                if (ascii_lower(p[i]) != first) continue;
                if (i > 0 && !is_exc_left_sep(p[i - 1])) continue;
                size_t end = i + kl;
                if (end < len && !is_exc_right_sep(p[end])) continue;
                int eq = 1;
                for (size_t j = 1; j < kl; ++j) {
                    if (ascii_lower(p[i + j]) != (uint8_t)sep_kw[k][j]) { eq = 0; break; }
                }
                if (eq) return 1;
            }
        }
    }
    return 0;
}

/*
 * Single-line 6-bit category mask + bit 7 DEFINITE_ANCHOR for output_compressor._is_critical_anchor(line):
 *   bit 0 (1):   structural (diff/failing-test/file:line)
 *   bit 1 (2):   exit code
 *   bit 2 (4):   error/status code
 *   bit 3 (8):   exception/error/warning
 *   bit 4 (16):  aggregate metric
 *   bit 5 (32):  general metric (only if ':' or '=' present)
 *   bit 7 (128): mathematically proven _is_critical_anchor(line) == True
 */
int scan_anchor_mask(const uint8_t *buf, size_t buf_len) {
    if (buf_len == 0) return 0;
    pthread_once(&g_init_once, init_automata);
    const ACNode *nodes = g_anchor_dfa.nodes;
    size_t len = buf_len;
    for (size_t i = 0; i < buf_len; ++i) {
        if (buf[i] == '\n' || buf[i] == '\r') { len = i; break; }
    }
    if (len == 0) return 0;
    const uint8_t *p = buf;
    uint8_t mask = 0;
    int has_colon_eq = 0;
    int has_digit = 0;
    if (check_line_start(p, len)) mask |= 1u;
    int32_t state = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = p[i];
        if (is_digit(c)) has_digit = 1;
        if (c == ':' || c == '=') {
            has_colon_eq = 1;
            if (!(mask & 1u) && c == ':' && i + 1 < len && is_digit(p[i + 1])) {
                size_t back = (i > 9) ? (i - 9) : 0;
                for (size_t k = i; k > back; --k) {
                    uint8_t bk = p[k - 1];
                    if (bk == '.') {
                        if (k - 1 > 0 && is_alnum(p[k - 2])) { mask |= 1u; break; }
                    } else if (!is_alnum(bk)) {
                        break;
                    }
                }
            }
        } else if (!(mask & 1u) && c == 'N' && i + 5 < len && p[i + 1] == 'O' && p[i + 2] == 'T' && (p[i + 3] == ' ' || p[i + 3] == '\t')) {
            mask |= 1u;
        } else if (!(mask & 4u) && (c == '4' || c == '5') && i + 2 < len && is_digit(p[i + 1]) && is_digit(p[i + 2])) {
            int left_wb = (i == 0 || !is_alnum(p[i - 1]));
            int right_wb = (i + 3 == len || !is_alnum(p[i + 3]));
            if (left_wb && right_wb) {
                size_t fwd = i + 3;
                if (fwd < len && (p[fwd] == ' ' || p[fwd] == '\t')) {
                    while (fwd < len && (p[fwd] == ' ' || p[fwd] == '\t')) ++fwd;
                    if (fwd < len) {
                        uint8_t rc0 = p[fwd];
                        if (rc0 == 'B' || rc0 == 'U' || rc0 == 'F' || rc0 == 'N' || rc0 == 'M' ||
                            rc0 == 'C' || rc0 == 'G' || rc0 == 'T' || rc0 == 'I' || rc0 == 'S') {
                            mask |= 4u;
                        }
                    }
                }
                if (!(mask & 4u)) {
                    size_t bk = i;
                    while (bk > 0 && (p[bk - 1] == ' ' || p[bk - 1] == '\t')) --bk;
                    if (bk > 0 && (p[bk - 1] == ':' || p[bk - 1] == '=')) {
                        --bk;
                        while (bk > 0 && (p[bk - 1] == ' ' || p[bk - 1] == '\t')) --bk;
                        if (bk >= 5 && ascii_lower(p[bk - 5]) == '_' && ascii_lower(p[bk - 4]) == 'c' &&
                            ascii_lower(p[bk - 3]) == 'o' && ascii_lower(p[bk - 2]) == 'd' && ascii_lower(p[bk - 1]) == 'e') {
                            bk -= 5;
                        }
                        if (bk >= 6 &&
                            ascii_lower(p[bk - 6]) == 's' && ascii_lower(p[bk - 5]) == 't' &&
                            ascii_lower(p[bk - 4]) == 'a' && ascii_lower(p[bk - 3]) == 't' &&
                            ascii_lower(p[bk - 2]) == 'u' && ascii_lower(p[bk - 1]) == 's') {
                            mask |= 4u;
                        }
                    }
                }
            }
        } else if (!(mask & 4u) && c == 'E' && i + 2 < len && is_upper(p[i + 1]) && is_upper(p[i + 2])) {
            if (i == 0 || !is_alnum(p[i - 1])) mask |= 4u;
        } else if (!(mask & 4u) && (c == 'T' || c == 'C' || c == 'E' || c == 'F' || c == 'W' ||
                                    c == 't' || c == 'c' || c == 'e' || c == 'f' || c == 'w') && i + 3 < len) {
            uint8_t cl = ascii_lower(c);
            if (i == 0 || !is_alnum(p[i - 1])) {
                if ((cl == 't' || cl == 'c') && i + 4 < len &&
                    ascii_lower(p[i + 1]) == 's' &&
                    is_digit(p[i + 2]) && is_digit(p[i + 3]) && is_digit(p[i + 4])) {
                    mask |= 4u;
                } else if ((cl == 'e' || cl == 'f' || cl == 'w') &&
                           is_digit(p[i + 1]) && is_digit(p[i + 2]) && is_digit(p[i + 3])) {
                    mask |= 4u;
                }
            }
        } else if (!(mask & 16u) && (c == 'p' || c == 'P' || c == 's' || c == 'S') &&
                   is_digit_preceded_pass_skip(p, len, i)) {
            mask |= 16u;
        }
        if (c < AC_ALPHA) {
            state = nodes[state].next[ascii_lower(c)];
            mask |= nodes[state].out_mask;
            if ((mask & 63u) == 63u && has_colon_eq && has_digit) break;
        } else {
            state = 0;
        }
    }
    if (has_colon_eq && (mask & 64u)) mask |= 2u;
    if (!has_colon_eq) mask &= (uint8_t)~32u;
    if ((mask & 16u) && !has_digit && !starts_with_agg_label(p, len)) {
        mask &= (uint8_t)~16u;
    }
    if ((mask & 8u) && has_definite_exc_word(p, len)) {
        /* Unambiguous word-bounded exception/crash/timeout keywords are never scrubbed by _ZERO_ERROR_FIELD_RE
           and never matched by _ROUTINE_LOG_LEVEL_RE prefix stripping -> 100% proven anchor! */
        return (int)((mask & 63u) | 128u);
    }
    return (int)(mask & 63u);
}

/*
 * Fast C99 single-pass shape-run folding for active.py:_shape_fold_text().
 * Computes line shapes (digits -> '#', [ \t]+ -> ' ', non-ws char run >=8 -> 'c*', stripped),
 * flags salient lines via g_salient_dfa, and hashes shapes with FNV-1a 64-bit + exact
 * byte comparison to identify >=4 consecutive identical non-salient runs.
 *
 * Output: writes run ranges into out_runs[0..max_runs*2-1] as (start_idx, end_idx) pairs
 * for each collapsed run (end_idx - start_idx >= 4). Returns number of collapsed runs,
 * or -1 if fallback to Python is needed (e.g., non-ASCII line separators or non-ASCII space).
 */
typedef struct {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint8_t salient;
} LineShape;

int64_t find_shape_runs(
    const uint8_t *buf,
    size_t buf_len,
    int32_t *out_runs,
    size_t max_runs,
    size_t *out_n_lines
) {
    pthread_once(&g_init_once, init_automata);
    const ACNode *snodes = g_salient_dfa.nodes;

    /* First pass: count lines and check for exotic line separators / non-ASCII whitespace */
    size_t n_lines = 0;
    size_t pos = 0;
    while (pos < buf_len) {
        const uint8_t *nl = (const uint8_t *)memchr(buf + pos, '\n', buf_len - pos);
        size_t end = nl ? (size_t)(nl - buf) : buf_len;
        for (size_t k = pos; k < end; ++k) {
            uint8_t c = buf[k];
            /* If CR inside line (not before LF), or VT/FF, or non-ASCII UTF-8 -> fallback for 100% Python splitlines/strip parity */
            if (c >= 0x80 || c == '\v' || c == '\f' || (c == '\r' && k + 1 != end)) {
                return -1;
            }
        }
        ++n_lines;
        pos = nl ? (end + 1) : buf_len;
    }
    *out_n_lines = n_lines;
    if (n_lines < 8) return 0;

    LineShape *shapes = (LineShape *)malloc(n_lines * sizeof(LineShape));
    uint8_t *sbuf = (uint8_t *)malloc(buf_len + n_lines + 16);
    if (!shapes || !sbuf) {
        free(shapes);
        free(sbuf);
        return -1;
    }

    size_t soff = 0;
    size_t li = 0;
    pos = 0;
    while (pos < buf_len && li < n_lines) {
        const uint8_t *nl = (const uint8_t *)memchr(buf + pos, '\n', buf_len - pos);
        size_t end = nl ? (size_t)(nl - buf) : buf_len;
        size_t line_end = (end > pos && buf[end - 1] == '\r') ? (end - 1) : end;
        const uint8_t *p = buf + pos;
        size_t len = line_end - pos;

        /* Check salient automaton in single pass */
        int32_t sstate = 0;
        uint8_t is_salient = 0;
        for (size_t i = 0; i < len; ++i) {
            uint8_t c = p[i];
            sstate = snodes[sstate].next[ascii_lower(c)];
            if (snodes[sstate].out_mask & 4u) {
                /* Verify "exit code [1-9]" special case: exact match if not exit code 0 */
                is_salient = 1;
                break;
            }
        }

        if (is_salient) {
            shapes[li].salient = 1;
            shapes[li].hash = 0;
            shapes[li].off = 0;
            shapes[li].len = 0;
        } else {
            /* Exact normalization matching:
               _REPEAT_RE.sub(r"\1*", _WS_RE.sub(" ", _DIGITS_RE.sub("#", ln))).strip()
               Step 1+2: digits run -> '#', [ \t]+ -> ' ' into temp slice at sbuf + soff */
            size_t tmp_start = soff;
            size_t i = 0;
            while (i < len) {
                uint8_t c = p[i];
                if (is_digit(c)) {
                    sbuf[soff++] = '#';
                    while (i < len && is_digit(p[i])) ++i;
                } else if (c == ' ' || c == '\t') {
                    sbuf[soff++] = ' ';
                    while (i < len && (p[i] == ' ' || p[i] == '\t')) ++i;
                } else {
                    sbuf[soff++] = c;
                    ++i;
                }
            }
            /* Step 3: collapse (\S)\1{7,} -> \1* in-place on sbuf[tmp_start..soff) */
            size_t r = tmp_start, w = tmp_start;
            while (r < soff) {
                uint8_t c = sbuf[r];
                if (c != ' ') {
                    size_t run = 1;
                    while (r + run < soff && sbuf[r + run] == c) ++run;
                    if (run >= 8) {
                        sbuf[w++] = c;
                        sbuf[w++] = '*';
                        r += run;
                        continue;
                    }
                }
                sbuf[w++] = c;
                ++r;
            }
            /* Step 4: strip leading/trailing ASCII space */
            size_t st = tmp_start, en = w;
            while (st < en && sbuf[st] == ' ') ++st;
            while (en > st && sbuf[en - 1] == ' ') --en;
            soff = en;

            /* FNV-1a 64-bit hash */
            uint64_t h = 14695981039346656037ULL;
            for (size_t k = st; k < en; ++k) {
                h ^= (uint64_t)sbuf[k];
                h *= 1099511628211ULL;
            }
            shapes[li].salient = 0;
            shapes[li].hash = h;
            shapes[li].off = (uint32_t)st;
            shapes[li].len = (uint32_t)(en - st);
        }

        ++li;
        pos = nl ? (end + 1) : buf_len;
    }

    int64_t n_runs = 0;
    size_t i = 0;
    while (i < n_lines) {
        size_t j = i + 1;
        if (!shapes[i].salient) {
            uint64_t h = shapes[i].hash;
            uint32_t slen = shapes[i].len;
            const uint8_t *sp = sbuf + shapes[i].off;
            while (j < n_lines && !shapes[j].salient &&
                   shapes[j].hash == h && shapes[j].len == slen &&
                   (slen == 0 || memcmp(sp, sbuf + shapes[j].off, slen) == 0)) {
                ++j;
            }
        }
        if (j - i >= 4) {
            if ((size_t)n_runs >= max_runs) {
                free(shapes);
                free(sbuf);
                return -1;
            }
            out_runs[n_runs * 2] = (int32_t)i;
            out_runs[n_runs * 2 + 1] = (int32_t)j;
            ++n_runs;
        }
        i = j;
    }

    free(shapes);
    free(sbuf);
    return n_runs;
}

/*
 * GIL-free C99 salient line scanner for active.py:_tier2_stub().
 * Uses exact g_salient_dfa (100% identical to active._SALIENT_RE on ASCII).
 * Writes 0/1 flags for every line in buf (split on '\n').
 * Returns count of salient lines, or -1 if exotic CR/line-separator requires fallback.
 */
int64_t scan_salient_lines(
    const uint8_t *buf,
    size_t buf_len,
    uint8_t *out_flags,
    size_t max_lines
) {
    pthread_once(&g_init_once, init_automata);
    const ACNode *snodes = g_salient_dfa.nodes;
    size_t line_idx = 0;
    int64_t hits = 0;
    size_t pos = 0;

    while (pos < buf_len && line_idx < max_lines) {
        const uint8_t *nl = (const uint8_t *)memchr(buf + pos, '\n', buf_len - pos);
        size_t end = nl ? (size_t)(nl - buf) : buf_len;
        size_t line_end = (end > pos && buf[end - 1] == '\r') ? (end - 1) : end;
        const uint8_t *p = buf + pos;
        size_t len = line_end - pos;

        int32_t sstate = 0;
        uint8_t hit = 0;
        for (size_t i = 0; i < len; ++i) {
            uint8_t c = p[i];
            if (c < AC_ALPHA) {
                sstate = snodes[sstate].next[ascii_lower(c)];
                if (snodes[sstate].out_mask & 4u) {
                    hit = 1;
                    break;
                }
            } else {
                sstate = 0;
            }
        }
        out_flags[line_idx++] = hit;
        hits += hit;
        pos = nl ? (end + 1) : buf_len;
    }
    return hits;
}

/*
 * Exact RFC-8259 single-pass JSON structural scanner (GIL-free).
 * Locates top-level `"messages": [ ... ]` array in a JSON object:
 *   - out_arr_start: byte offset right after '['
 *   - out_arr_end:   byte offset of matching ']'
 *   - out_prefix_end: if prefix_count > 0 and n_msgs > prefix_count, exact byte offset
 *                     of the ',' separating element (prefix_count - 1) from element prefix_count;
 *                     otherwise 0.
 *   - out_n_msgs:    total number of top-level elements in the messages array.
 * Returns 1 on success, 0 if not a valid top-level object containing a messages array.
 */
static inline int is_json_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

int64_t json_find_messages_start(const uint8_t *buf, size_t len) {
    size_t i = 0;
    while (i < len && is_json_ws(buf[i])) ++i;
    if (i >= len || buf[i] != '{') return -1;
    ++i;
    int depth = 1;
    int expecting_key = 1;
    int matched = 0;
    while (i < len) {
        uint8_t c = buf[i];
        if (c == '"') {
            size_t str_start = i + 1;
            ++i;
            while (i < len) {
                uint8_t sc = buf[i];
                if (sc == '\\') { i += 2; continue; }
                if (sc == '"') break;
                ++i;
            }
            if (i >= len) return -1;
            size_t str_end = i;
            ++i;
            if (depth == 1 && expecting_key) {
                expecting_key = 0;
                matched = (str_end - str_start == 8 && memcmp(buf + str_start, "messages", 8) == 0);
            }
            continue;
        }
        if (is_json_ws(c)) { ++i; continue; }
        if (depth == 1) {
            if (c == ':' && matched) {
                ++i;
                while (i < len && is_json_ws(buf[i])) ++i;
                if (i < len && buf[i] == '[') return (int64_t)(i + 1);
                matched = 0;
                continue;
            }
            if (c == ',') { expecting_key = 1; matched = 0; }
            else if (c == '{' || c == '[') { ++depth; matched = 0; }
            else if (c == '}') return -1;
        } else {
            if (c == '{' || c == '[') ++depth;
            else if (c == '}' || c == ']') --depth;
        }
        ++i;
    }
    return -1;
}

int json_locate_messages(
    const uint8_t *buf,
    size_t len,
    size_t prefix_count,
    size_t *out_arr_start,
    size_t *out_arr_end,
    size_t *out_prefix_end,
    size_t *out_n_msgs
) {
    *out_arr_start = 0;
    *out_arr_end = 0;
    *out_prefix_end = 0;
    *out_n_msgs = 0;

    size_t i = 0;
    while (i < len && is_json_ws(buf[i])) ++i;
    if (i >= len || buf[i] != '{') return 0;
    ++i;

    int depth = 1;
    int in_messages = 0;
    int expecting_key = 1;
    int matched_messages_key = 0;
    size_t msg_count = 0;
    int saw_msg_token = 0;

    while (i < len) {
        uint8_t c = buf[i];
        if (c == '"') {
            size_t str_start = i + 1;
            ++i;
            while (i < len) {
                uint8_t sc = buf[i];
                if (sc == '\\') {
                    i += 2;
                    continue;
                }
                if (sc == '"') break;
                ++i;
            }
            if (i >= len) return 0;
            size_t str_end = i;
            ++i;
            if (!in_messages && depth == 1 && expecting_key) {
                expecting_key = 0;
                if (str_end - str_start == 8 && memcmp(buf + str_start, "messages", 8) == 0) {
                    matched_messages_key = 1;
                } else {
                    matched_messages_key = 0;
                }
            } else if (in_messages && depth == 2) {
                saw_msg_token = 1;
            }
            continue;
        }

        if (is_json_ws(c)) {
            ++i;
            continue;
        }

        if (in_messages) {
            if (c == '{' || c == '[') {
                if (depth == 2) saw_msg_token = 1;
                ++depth;
            } else if (c == '}' || c == ']') {
                if (depth == 2) {
                    if (c != ']') return 0;
                    if (saw_msg_token) ++msg_count;
                    *out_arr_end = i;
                    *out_n_msgs = msg_count;
                    return 1;
                }
                --depth;
            } else if (c == ',' && depth == 2) {
                ++msg_count;
                saw_msg_token = 0;
                if (prefix_count > 0 && msg_count == prefix_count) {
                    *out_prefix_end = i;
                }
            } else if (depth == 2) {
                saw_msg_token = 1;
            }
            ++i;
            continue;
        }

        /* Outside messages array */
        if (depth == 1) {
            if (c == ':' && matched_messages_key) {
                ++i;
                while (i < len && is_json_ws(buf[i])) ++i;
                if (i < len && buf[i] == '[') {
                    in_messages = 1;
                    depth = 2;
                    *out_arr_start = i + 1;
                    ++i;
                    continue;
                }
                matched_messages_key = 0;
                continue;
            } else if (c == ',') {
                expecting_key = 1;
                matched_messages_key = 0;
            } else if (c == '{' || c == '[') {
                matched_messages_key = 0;
                ++depth;
            } else if (c == '}') {
                return 0;
            }
        } else {
            if (c == '{' || c == '[') {
                ++depth;
            } else if (c == '}' || c == ']') {
                --depth;
            }
        }
        ++i;
    }
    return 0;
}

/*
 * Fast RFC-8259 tail scanner (GIL-free): given a slice starting right after a top-level
 * comma inside a JSON array (depth=1 within the array), returns the byte offset of the
 * matching closing ']', or -1 if malformed/not found.
 */
int64_t json_find_array_end(const uint8_t *buf, size_t len) {
    size_t i = 0;
    int depth = 1;
    while (i < len) {
        uint8_t c = buf[i];
        if (c == '"') {
            ++i;
            while (i < len) {
                uint8_t sc = buf[i];
                if (sc == '\\') {
                    i += 2;
                    continue;
                }
                if (sc == '"') break;
                ++i;
            }
            if (i >= len) return -1;
            ++i;
            continue;
        }
        if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            --depth;
            if (depth == 0) {
                return (c == ']') ? (int64_t)i : -1;
            }
        }
        ++i;
    }
    return -1;
}

/*
 * Sound GIL-free C99 zero-parse fast-path verifier for short sessions (n_msgs <= max_msgs).
 * Returns 1 ONLY when mathematically proven that:
 *   1. buf is a valid top-level JSON object containing a "messages" array with <= max_msgs elements;
 *   2. Zero long (>=256B) strings inside "messages" are ingress views ([vmm- / [✴️) or contain
 *      ambiguous escapes (\u or \/);
 *   3. Zero pairs of long strings share a full FNV-1a hash (exact repeat) or a digit-normalized
 *      first-2-line hash (near-duplicate bucket).
 * Returns 0 whenever full Python JSON parsing is required (fail-safe: zero false skips).
 */
int json_short_skip_check(const uint8_t *buf, size_t len, size_t max_msgs) {
    size_t i = 0;
    while (i < len && is_json_ws(buf[i])) ++i;
    if (i >= len || buf[i] != '{') return 0;
    ++i;

    int depth = 1;
    int in_messages = 0;
    int saw_messages = 0;
    int expecting_key = 1;
    int matched_messages_key = 0;
    size_t msg_count = 0;
    int saw_msg_token = 0;

    uint64_t seen_full[64];
    uint64_t seen_head[64];
    uint64_t seen_head6[64][6];
    uint64_t seen_tail6[64][6];
    uint32_t seen_nlines[64];
    uint8_t seen_is_delta[64];
    size_t n_long = 0;

    while (i < len) {
        uint8_t c = buf[i];
        if (c == '"') {
            size_t str_start = i + 1;
            ++i;
            int has_ambig_esc = 0;
            while (i < len) {
                uint8_t sc = buf[i];
                if (sc == '\\') {
                    if (i + 1 >= len) return 0;
                    uint8_t nx = buf[i + 1];
                    if (nx == 'u' || nx == '/') has_ambig_esc = 1;
                    i += 2;
                    continue;
                }
                if (sc == '"') break;
                ++i;
            }
            if (i >= len) return 0;
            size_t str_end = i;
            size_t slen = str_end - str_start;
            ++i;

            if (!in_messages && depth == 1 && expecting_key) {
                expecting_key = 0;
                matched_messages_key = (slen == 8 && memcmp(buf + str_start, "messages", 8) == 0);
            } else if (in_messages) {
                if (depth == 2) saw_msg_token = 1;
                const uint8_t *sp = buf + str_start;
                /* Ingress views ([vmm-... / [✴️...) can be <256B and still delta-reference! */
                if (slen >= 5 && sp[0] == '[' &&
                    (memcmp(sp, "[vmm-", 5) == 0 || (sp[1] == 0xe2 && sp[2] == 0x9c && sp[3] == 0xb4))) {
                    return 0;
                }
                if (slen >= 256) {
                    if (has_ambig_esc || n_long >= 64) return 0;
                    /* Single-pass: full FNV-1a hash + digit-normalized 2-line key + 12-line Pigeonhole sketch */
                    uint64_t hf = 14695981039346656037ULL;
                    uint64_t hh = 14695981039346656037ULL;
                    uint64_t cur_lh = 14695981039346656037ULL;
                    uint64_t head6[6] = {0, 0, 0, 0, 0, 0};
                    uint64_t tail_ring[6] = {0, 0, 0, 0, 0, 0};
                    uint32_t line_idx = 0;
                    int nl_seen = 0;
                    size_t line_chars = 0;
                    int in_dig = 0;
                    for (size_t k = 0; k < slen; ) {
                        uint8_t ch = sp[k];
                        if (ch == '\\' && k + 1 < slen) {
                            uint8_t nx = sp[k + 1];
                            hf ^= (uint64_t)ch;
                            hf *= 1099511628211ULL;
                            hf ^= (uint64_t)nx;
                            hf *= 1099511628211ULL;
                            if (nx == 'n') {
                                if (line_idx < 6) head6[line_idx] = cur_lh;
                                tail_ring[line_idx % 6] = cur_lh;
                                ++line_idx;
                                cur_lh = 14695981039346656037ULL;
                                if (nl_seen < 2) {
                                    hh ^= (uint64_t)'\n';
                                    hh *= 1099511628211ULL;
                                    ++nl_seen;
                                    line_chars = 0;
                                    in_dig = 0;
                                }
                            } else {
                                cur_lh ^= (uint64_t)ch;
                                cur_lh *= 1099511628211ULL;
                                cur_lh ^= (uint64_t)nx;
                                cur_lh *= 1099511628211ULL;
                                if (nl_seen < 2 && line_chars < 64) {
                                    in_dig = 0;
                                    hh ^= (uint64_t)ch;
                                    hh *= 1099511628211ULL;
                                    hh ^= (uint64_t)nx;
                                    hh *= 1099511628211ULL;
                                    ++line_chars;
                                }
                            }
                            k += 2;
                            continue;
                        }
                        hf ^= (uint64_t)ch;
                        hf *= 1099511628211ULL;
                        cur_lh ^= (uint64_t)ch;
                        cur_lh *= 1099511628211ULL;
                        if (nl_seen < 2 && line_chars < 64) {
                            if (ch >= '0' && ch <= '9') {
                                if (!in_dig) {
                                    hh ^= (uint64_t)'#';
                                    hh *= 1099511628211ULL;
                                    in_dig = 1;
                                }
                            } else {
                                in_dig = 0;
                                hh ^= (uint64_t)ch;
                                hh *= 1099511628211ULL;
                            }
                            ++line_chars;
                        }
                        ++k;
                    }
                    if (line_idx < 6) head6[line_idx] = cur_lh;
                    tail_ring[line_idx % 6] = cur_lh;
                    uint32_t n_lines = line_idx + 1;
                    uint64_t tail6[6] = {0, 0, 0, 0, 0, 0};
                    if (n_lines >= 6) {
                        for (uint32_t t = 0; t < 6; ++t) {
                            tail6[t] = tail_ring[(n_lines - 6 + t) % 6];
                        }
                    }

                    uint8_t is_d = (slen >= 512 && n_lines >= 6) ? 1 : 0;
                    for (size_t j = 0; j < n_long; ++j) {
                        if (seen_full[j] == hf) return 0;
                        if (is_d && seen_is_delta[j] && seen_head[j] == hh) {
                            uint32_t nb = seen_nlines[j];
                            uint32_t diff_n = (n_lines >= nb) ? (n_lines - nb) : (nb - n_lines);
                            if (diff_n > 12) continue;
                            if (n_lines == nb) {
                                /* Sound 12-line Pigeonhole proof: <= 8 diffs => >= 4 of 12 distinct lines match */
                                if (n_lines < 12) return 0;
                                int matches = 0;
                                for (int t = 0; t < 6; ++t) {
                                    if (head6[t] == seen_head6[j][t]) ++matches;
                                    if (tail6[t] == seen_tail6[j][t]) ++matches;
                                }
                                if (matches >= 4) return 0;
                            } else {
                                /* Sound prefix+suffix proof: (p + s) * 2 >= max(na, nb) */
                                uint32_t max_n = (n_lines > nb) ? n_lines : nb;
                                uint32_t p_m = 0;
                                while (p_m < 6 && head6[p_m] == seen_head6[j][p_m]) ++p_m;
                                uint32_t s_m = 0;
                                while (s_m < 6 && tail6[5 - s_m] == seen_tail6[j][5 - s_m]) ++s_m;
                                if (p_m == 6 || s_m == 6 || (p_m + s_m) * 2 >= max_n) return 0;
                            }
                        }
                    }
                    seen_full[n_long] = hf;
                    seen_head[n_long] = hh;
                    for (int t = 0; t < 6; ++t) {
                        seen_head6[n_long][t] = head6[t];
                        seen_tail6[n_long][t] = tail6[t];
                    }
                    seen_nlines[n_long] = n_lines;
                    seen_is_delta[n_long] = is_d;
                    n_long++;
                }
            }
            continue;
        }

        if (is_json_ws(c)) {
            ++i;
            continue;
        }

        if (in_messages) {
            if (c == '{' || c == '[') {
                if (depth == 2) saw_msg_token = 1;
                ++depth;
            } else if (c == '}' || c == ']') {
                if (depth == 2) {
                    if (c != ']') return 0;
                    if (saw_msg_token) ++msg_count;
                    if (msg_count > max_msgs) return 0;
                    in_messages = 0;
                    saw_messages = 1;
                    depth = 1;
                } else {
                    --depth;
                }
            } else if (c == ',' && depth == 2) {
                ++msg_count;
                if (msg_count > max_msgs) return 0;
                saw_msg_token = 0;
            } else if (depth == 2) {
                saw_msg_token = 1;
            }
            ++i;
            continue;
        }

        if (depth == 1) {
            if (c == ':' && matched_messages_key) {
                ++i;
                while (i < len && is_json_ws(buf[i])) ++i;
                if (i < len && buf[i] == '[') {
                    in_messages = 1;
                    depth = 2;
                    ++i;
                    continue;
                }
                matched_messages_key = 0;
                continue;
            } else if (c == ',') {
                expecting_key = 1;
                matched_messages_key = 0;
            } else if (c == '{' || c == '[') {
                matched_messages_key = 0;
                ++depth;
            } else if (c == '}') {
                depth = 0;
                ++i;
                break;
            }
        } else {
            if (c == '{' || c == '[') {
                ++depth;
            } else if (c == '}' || c == ']') {
                --depth;
            }
        }
        ++i;
    }

    if (depth != 0 || !saw_messages) return 0;
    while (i < len && is_json_ws(buf[i])) ++i;
    return (i == len) ? 1 : 0;
}

/*
 * Strict subset check for _ROUTINE_LOG_LEVEL_RE (zero false positives):
 * matches ^\s*(?:YYYY-MM-DD[T ]HH:MM:SS(?:[.,]\d+)?(?:Z)?\s+|HH:MM:SS\s+)?(?:\[)?(?:DEBUG|TRACE|INFO|VERBOSE|NOTICE)(?:\])?[\s:|\-]
 */
static int is_strict_routine_log_prefix(const uint8_t *p, size_t len) {
    size_t i = 0;
    while (i < len && (p[i] == ' ' || p[i] == '\t')) ++i;
    /* Optional YYYY-MM-DD[T ]HH:MM:SS */
    if (i + 19 < len && is_digit(p[i]) && is_digit(p[i + 1]) && is_digit(p[i + 2]) && is_digit(p[i + 3]) &&
        (p[i + 4] == '-' || p[i + 4] == '/') && is_digit(p[i + 5]) && is_digit(p[i + 6]) &&
        (p[i + 7] == '-' || p[i + 7] == '/') && is_digit(p[i + 8]) && is_digit(p[i + 9]) &&
        (p[i + 10] == 'T' || p[i + 10] == ' ') &&
        is_digit(p[i + 11]) && is_digit(p[i + 12]) && p[i + 13] == ':' &&
        is_digit(p[i + 14]) && is_digit(p[i + 15]) && p[i + 16] == ':' &&
        is_digit(p[i + 17]) && is_digit(p[i + 18])) {
        i += 19;
        if (i < len && (p[i] == '.' || p[i] == ',')) {
            ++i;
            while (i < len && is_digit(p[i])) ++i;
        }
        if (i < len && (p[i] == 'Z' || p[i] == 'z')) ++i;
        if (i >= len || (p[i] != ' ' && p[i] != '\t')) return 0;
        while (i < len && (p[i] == ' ' || p[i] == '\t')) ++i;
    } else if (i + 11 < len && is_digit(p[i]) && is_digit(p[i + 1]) && p[i + 2] == ':' &&
               is_digit(p[i + 3]) && is_digit(p[i + 4]) && p[i + 5] == ':' &&
               is_digit(p[i + 6]) && is_digit(p[i + 7])) {
        i += 8;
        if (i < len && (p[i] == '.' || p[i] == ',')) {
            ++i;
            while (i < len && is_digit(p[i])) ++i;
        }
        if (i >= len || (p[i] != ' ' && p[i] != '\t')) return 0;
        while (i < len && (p[i] == ' ' || p[i] == '\t')) ++i;
    }
    if (i < len && p[i] == '[') ++i;
    static const char *const lvls[] = {"debug", "trace", "info", "verbose", "notice", NULL};
    for (int k = 0; lvls[k]; ++k) {
        size_t ll = strlen(lvls[k]);
        if (i + ll < len) {
            int eq = 1;
            for (size_t j = 0; j < ll; ++j) {
                if (ascii_lower(p[i + j]) != (uint8_t)lvls[k][j]) { eq = 0; break; }
            }
            if (eq) {
                size_t after = i + ll;
                if (after < len && p[after] == ']') ++after;
                if (after < len && (p[after] == ' ' || p[after] == '\t' || p[after] == ':' || p[after] == '|' || p[after] == '-')) {
                    return 1;
                }
            }
        }
    }
    return 0;
}

/*
 * Strict subset check for _EXPLICIT_PASS_LINE_RE branch 1 (zero false positives):
 * matches ::\S+\s+(?:PASSED|SKIPPED)(?:\s+\[\s*\d+%\s*\])?\s*$
 */
static int is_strict_explicit_pass_line(const uint8_t *p, size_t len) {
    size_t end = len;
    while (end > 0 && (p[end - 1] == ' ' || p[end - 1] == '\t')) --end;
    if (end < 10) return 0;
    /* Optional trailing [ 12%] */
    if (p[end - 1] == ']') {
        size_t j = end - 1;
        while (j > 0 && (p[j - 1] == ' ' || p[j - 1] == '\t')) --j;
        if (j == 0 || p[j - 1] != '%') return 0;
        --j;
        size_t d_cnt = 0;
        while (j > 0 && is_digit(p[j - 1])) { --j; ++d_cnt; }
        if (d_cnt == 0) return 0;
        while (j > 0 && (p[j - 1] == ' ' || p[j - 1] == '\t')) --j;
        if (j == 0 || p[j - 1] != '[') return 0;
        --j;
        if (j == 0 || (p[j - 1] != ' ' && p[j - 1] != '\t')) return 0;
        while (j > 0 && (p[j - 1] == ' ' || p[j - 1] == '\t')) --j;
        end = j;
    }
    if (end >= 6 && memcmp(p + end - 6, "PASSED", 6) == 0) {
        end -= 6;
    } else if (end >= 7 && memcmp(p + end - 7, "SKIPPED", 7) == 0) {
        end -= 7;
    } else {
        return 0;
    }
    if (end == 0 || (p[end - 1] != ' ' && p[end - 1] != '\t')) return 0;
    while (end > 0 && (p[end - 1] == ' ' || p[end - 1] == '\t')) --end;
    /* Must have \S+ preceded by "::" */
    size_t tok_end = end;
    while (end > 0 && p[end - 1] != ' ' && p[end - 1] != '\t') --end;
    if (tok_end - end < 3) return 0;
    for (size_t k = end; k + 2 < tok_end; ++k) {
        if (p[k] == ':' && p[k + 1] == ':') return 1;
    }
    return 0;
}

static inline int leading_noise_marker(const uint8_t *p, size_t len, size_t lead) {
    uint8_t lc = p[lead];
    if (lc == '[') return 1;
    if (lc == '.' || lc == 's' || lc == 'S' || lc == 'F' || lc == 'x' || lc == 'X') {
        size_t j = lead;
        while (j < len && (p[j] == '.' || p[j] == 's' || p[j] == 'S' || p[j] == 'F' || p[j] == 'x' || p[j] == 'X')) ++j;
        if (j == len || p[j] == ' ' || p[j] == '\t' || p[j] == '[') return 1;
        return 0;
    }
    if ((lc == '-' || lc == '=' || lc == '#' || lc == '*') && lead + 2 < len && p[lead + 1] == lc && p[lead + 2] == lc) {
        return 1;
    }
    return 0;
}

/*
 * Combined GIL-free compactor line classifier.
 * Writes bitmask per line:
 *   bit 0 (1): anchor candidate (superset of _is_critical_anchor)
 *   bit 1 (2): constraint candidate (superset of _CONSTRAINT_LINE_RE)
 *   bit 2 (4): guaranteed routine log prefix (strict subset of _ROUTINE_LOG_LEVEL_RE)
 */
int64_t scan_compactor_lines(
    const uint8_t *buf,
    size_t buf_len,
    uint8_t *out_flags,
    size_t max_lines
) {
    int64_t rc = scan_anchor_lines(buf, buf_len, out_flags, max_lines);
    if (rc < 0) return -1;
    const ACNode *cnodes = g_constraint_dfa.nodes;
    size_t line_idx = 0;
    size_t pos = 0;
    while (pos < buf_len && line_idx < max_lines) {
        const uint8_t *nl = (const uint8_t *)memchr(buf + pos, '\n', buf_len - pos);
        size_t end = nl ? (size_t)(nl - buf) : buf_len;
        size_t line_end = (end > pos && buf[end - 1] == '\r') ? (end - 1) : end;
        const uint8_t *p = buf + pos;
        size_t len = line_end - pos;
        uint8_t f = out_flags[line_idx];
        if (len > 0) {
            size_t lead = 0;
            while (lead < len && (p[lead] == ' ' || p[lead] == '\t')) ++lead;
            if (lead < len && leading_noise_marker(p, len, lead)) {
                f |= 16u;
            }
            int32_t cstate = 0;
            for (size_t i = 0; i < len; ++i) {
                uint8_t c = p[i];
                if (c >= 0x80) {
                    /* UTF-8 ≤ or ≥ could trigger _CONSTRAINT_LINE_RE -> conservative mark */
                    if (c == 0xe2) f |= 2u;
                    cstate = 0;
                } else {
                    cstate = cnodes[cstate].next[ascii_lower(c)];
                    uint8_t om = cnodes[cstate].out_mask;
                    if (om) {
                        f |= om;
                        if ((f & 26u) == 26u) break;
                    }
                }
            }
            if (!(f & 3u) && (is_strict_routine_log_prefix(p, len) || is_strict_explicit_pass_line(p, len))) {
                f |= 4u;
            }
        }
        out_flags[line_idx++] = f;
        pos = nl ? (end + 1) : buf_len;
    }
    return (int64_t)line_idx;
}

int scan_anchor_single_line(const uint8_t *buf, size_t buf_len) {
    if (buf_len == 0) return 0;
    uint8_t flag = 0;
    int64_t rc = scan_anchor_lines(buf, buf_len, &flag, 1);
    return (rc < 0) ? 1 : (int)flag;
}

int scan_compactor_single_line(const uint8_t *buf, size_t buf_len) {
    if (buf_len == 0) return 0;
    uint8_t flag = 0;
    int64_t rc = scan_anchor_lines(buf, buf_len, &flag, 1);
    if (rc < 0) return -1;
    size_t eff_len = buf_len;
    for (size_t i = 0; i < buf_len; ++i) {
        if (buf[i] == '\n' || buf[i] == '\r') { eff_len = i; break; }
    }
    size_t lead = 0;
    while (lead < eff_len && (buf[lead] == ' ' || buf[lead] == '\t')) ++lead;
    if (lead < eff_len && leading_noise_marker(buf, eff_len, lead)) {
        flag |= 16u;
    }
    const ACNode *cnodes = g_constraint_dfa.nodes;
    int32_t cstate = 0;
    for (size_t i = 0; i < eff_len; ++i) {
        uint8_t c = buf[i];
        if (c >= 0x80) {
            if (c == 0xe2) flag |= 2u;
            cstate = 0;
        } else {
            cstate = cnodes[cstate].next[ascii_lower(c)];
            uint8_t om = cnodes[cstate].out_mask;
            if (om) {
                flag |= om;
                if ((flag & 26u) == 26u) break;
            }
        }
    }
    if (!(flag & 3u) && (is_strict_routine_log_prefix(buf, eff_len) || is_strict_explicit_pass_line(buf, eff_len))) {
        flag |= 4u;
    }
    return (int)flag;
}

/*
 * Fast exact C99 pre-classifier for output_compressor._detect_kind(lines[:120]).
 * Computes exact diff_hits, tb_hits (non-`at ` lines), log_hits (_LOG_LINE_START_RE),
 * py_hits, and marks candidate indices for _PASSING_TEST_RE and _AT_FRAME_RE.
 * Returns number of scanned lines (<=120), or -1 if fallback to Python is needed.
 */
static inline int ci_starts_with(const uint8_t *p, size_t len, const char *lit, size_t n) {
    if (len < n) return 0;
    for (size_t i = 0; i < n; ++i) {
        if (ascii_lower(p[i]) != (uint8_t)lit[i]) return 0;
    }
    return 1;
}

static inline int ci_ends_with(const uint8_t *p, size_t len, const char *lit, size_t n) {
    if (len < n) return 0;
    size_t off = len - n;
    for (size_t i = 0; i < n; ++i) {
        if (ascii_lower(p[off + i]) != (uint8_t)lit[i]) return 0;
    }
    return 1;
}

static inline int is_ascii_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static int matches_log_line_start(const uint8_t *p, size_t len) {
    /* ^\s*(?:\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}|\d{2}:\d{2}:\d{2}|\[?(?:DEBUG|TRACE|INFO|WARN|WARNING|ERROR|ERR|FATAL|CRITICAL)\]?[\s:|\-]) */
    if (len >= 19 && is_digit(p[0]) && is_digit(p[1]) && is_digit(p[2]) && is_digit(p[3]) &&
        (p[4] == '-' || p[4] == '/') && is_digit(p[5]) && is_digit(p[6]) &&
        (p[7] == '-' || p[7] == '/') && is_digit(p[8]) && is_digit(p[9]) &&
        (p[10] == 'T' || p[10] == 't' || p[10] == ' ') &&
        is_digit(p[11]) && is_digit(p[12]) && p[13] == ':' &&
        is_digit(p[14]) && is_digit(p[15]) && p[16] == ':' &&
        is_digit(p[17]) && is_digit(p[18])) {
        return 1;
    }
    if (len >= 8 && is_digit(p[0]) && is_digit(p[1]) && p[2] == ':' &&
        is_digit(p[3]) && is_digit(p[4]) && p[5] == ':' &&
        is_digit(p[6]) && is_digit(p[7])) {
        return 1;
    }
    size_t i = 0;
    if (i < len && p[i] == '[') ++i;
    static const char *const lvls[] = {"debug", "trace", "info", "warning", "warn", "error", "err", "fatal", "critical", NULL};
    for (int k = 0; lvls[k]; ++k) {
        size_t ll = strlen(lvls[k]);
        if (i + ll < len && ci_starts_with(p + i, len - i, lvls[k], ll)) {
            size_t after = i + ll;
            if (after < len && p[after] == ']') ++after;
            if (after < len) {
                uint8_t ac = p[after];
                if (ac == ' ' || ac == '\t' || ac == '\v' || ac == '\f' || ac == ':' || ac == '|' || ac == '-') {
                    return 1;
                }
                if (ac >= 0x80) return -1; /* rare Unicode ws -> fallback */
            }
        }
    }
    return 0;
}

int detect_kind_scan(
    const uint8_t *buf,
    size_t buf_len,
    int32_t *out_counts,     /* [diff_hits, test_hits, tb_hits, log_hits, py_hits] */
    uint8_t *out_cand_flags, /* bit0=test_cand, bit1=at_frame_cand */
    size_t max_lines
) {
    if (max_lines > 120) max_lines = 120;
    out_counts[0] = out_counts[1] = out_counts[2] = out_counts[3] = out_counts[4] = 0;
    size_t pos = 0;
    size_t idx = 0;
    while (pos < buf_len && idx < max_lines) {
        const uint8_t *nl = (const uint8_t *)memchr(buf + pos, '\n', buf_len - pos);
        size_t end = nl ? (size_t)(nl - buf) : buf_len;
        size_t line_end = (end > pos && buf[end - 1] == '\r') ? (end - 1) : end;
        const uint8_t *p = buf + pos;
        size_t len = line_end - pos;
        uint8_t cf = 0;

        /* 1. diff_hits (raw unstripped prefix) */
        if ((len >= 11 && memcmp(p, "diff --git ", 11) == 0) ||
            (len >= 4 && memcmp(p, "@@ -", 4) == 0)) {
            out_counts[0] += 2;
            if (out_counts[0] >= 3) {
                out_cand_flags[idx++] = 0;
                return (int)idx;
            }
        } else if (len >= 4 && (memcmp(p, "--- ", 4) == 0 || memcmp(p, "+++ ", 4) == 0)) {
            out_counts[0] += 1;
            if (out_counts[0] >= 3) {
                out_cand_flags[idx++] = 0;
                return (int)idx;
            }
        }

        /* 2. lstrip ASCII whitespace (fallback if non-ASCII could be Unicode ws) */
        size_t lead = 0;
        while (lead < len && is_ascii_ws(p[lead])) ++lead;
        if (lead < len && p[lead] >= 0x80) return -1;
        if (lead < len) {
            const uint8_t *ls = p + lead;
            size_t lslen = len - lead;
            size_t rlen = lslen;
            while (rlen > 0 && is_ascii_ws(ls[rlen - 1])) --rlen;
            if (rlen > 0 && ls[rlen - 1] >= 0x80) return -1;

            /* 3. test_hits: exact banners or tight superset for _PASSING_TEST_RE */
            if ((len >= 27 && memmem(p, len, "=== test session starts ===", 27) != NULL) ||
                (len >= 16 && memmem(p, len, "=== FAILURES ===", 16) != NULL)) {
                out_counts[1] += 1;
            } else {
                uint8_t lc0 = ascii_lower(ls[0]);
                uint8_t rc = (rlen > 0) ? ascii_lower(ls[rlen - 1]) : 0;
                int maybe_test = 0;
                if (lc0 == '.' || lc0 == 's') {
                    /* Only pytest dot-progress ^\s*[.s]+(?:\s*\[\s*\d+%\s*\])?\s*$ */
                    size_t j = 0;
                    while (j < rlen && (ls[j] == '.' || ls[j] == 's' || ls[j] == 'S')) ++j;
                    if (j == rlen || is_ascii_ws(ls[j]) || ls[j] == '[') {
                        maybe_test = 1;
                    }
                }
                if (!maybe_test && rc == ']' && rlen >= 4) {
                    size_t tail_off = (rlen > 12) ? (rlen - 12) : 0;
                    if (memchr(ls + tail_off, '%', rlen - tail_off) != NULL) {
                        maybe_test = 1;
                    }
                }
                if (!maybe_test) {
                    if (rc == 'd' && (ci_ends_with(ls, rlen, "passed", 6) ||
                                      ci_ends_with(ls, rlen, "skipped", 7) ||
                                      ci_ends_with(ls, rlen, "xfailed", 7) ||
                                      ci_ends_with(ls, rlen, "ignored", 7))) {
                        maybe_test = 1;
                    } else if (rc == 'k' && ci_ends_with(ls, rlen, "ok", 2) &&
                               memmem(ls, rlen, "...", 3) != NULL) {
                        maybe_test = 1;
                    } else if (ci_starts_with(ls, lslen, "pass", 4) && lslen > 4 && is_ascii_ws(ls[4])) {
                        maybe_test = 1;
                    } else if (lslen >= 4 && ls[0] == '-' && ls[1] == '-' && ls[2] == '-') {
                        maybe_test = 1;
                    } else if (ci_starts_with(ls, lslen, "ok", 2) && lslen > 2 && is_ascii_ws(ls[2])) {
                        maybe_test = 1;
                    } else if (ci_starts_with(ls, lslen, "test", 4) && lslen > 4 && is_ascii_ws(ls[4])) {
                        maybe_test = 1;
                    } else if (ci_starts_with(ls, lslen, "platform", 8) && lslen > 8 && is_ascii_ws(ls[8])) {
                        maybe_test = 1;
                    } else if (ci_starts_with(ls, lslen, "cachedir:", 9) ||
                               ci_starts_with(ls, lslen, "rootdir:", 8) ||
                               ci_starts_with(ls, lslen, "configfile:", 11) ||
                               ci_starts_with(ls, lslen, "plugins:", 8) ||
                               ci_starts_with(ls, lslen, "collecting", 10) ||
                               ci_starts_with(ls, lslen, "collected", 9)) {
                        maybe_test = 1;
                    }
                }
                if (maybe_test) cf |= 1u;
            }

            /* 4. tb_hits */
            if ((len >= 34 && memcmp(p, "Traceback (most recent call last):", 34) == 0) ||
                (len >= 8 && memmem(p, len, "  File \"", 8) != NULL) ||
                (len >= 10 && memcmp(p, "goroutine ", 10) == 0)) {
                out_counts[2] += 1;
            } else if (lslen >= 3 && ls[0] == 'a' && ls[1] == 't' && ls[2] == ' ') {
                cf |= 2u;
            }

            /* 5. log_hits (exact _LOG_LINE_START_RE) */
            int lg = matches_log_line_start(ls, lslen);
            if (lg < 0) return -1;
            if (lg) out_counts[3] += 1;

            /* 6. py_hits (unstripped prefix) */
            if ((len >= 4 && memcmp(p, "def ", 4) == 0) ||
                (len >= 10 && memcmp(p, "async def ", 10) == 0) ||
                (len >= 6 && memcmp(p, "class ", 6) == 0) ||
                (len >= 7 && memcmp(p, "import ", 7) == 0) ||
                (len >= 5 && memcmp(p, "from ", 5) == 0)) {
                out_counts[4] += 1;
            }
        }

        out_cand_flags[idx++] = cf;
        pos = nl ? (end + 1) : buf_len;
    }
    return (int)idx;
}





