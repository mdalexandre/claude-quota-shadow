"""Active mode tests: deterministic, prefix stable rewrites that never touch recent or assistant content."""
from __future__ import annotations

import copy
import gzip
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cqshadow import active  # noqa: E402

SEEN: list[bytes] = []


def _read_text(path: str) -> str:
    with open(path, encoding='utf-8') as fh:
        return fh.read()


def big_output(tag: str) -> str:
    lines = [f'{tag} 2026-12-10 INFO worker step {i} completed ok in {i % 7} ms' for i in range(300)]
    lines.append('Traceback (most recent call last):\n  File "/srv/app/a.py", line 3\nValueError: bad')
    return '\n'.join(lines)


def conversation(n_pairs: int, repeat_every: int = 0) -> list[dict]:
    msgs: list[dict] = [{'role': 'user', 'content': 'write five articles about pricing'}]
    for i in range(n_pairs):
        tid = f'toolu_{i:04d}'
        msgs.append({'role': 'assistant', 'content': [
            {'type': 'thinking', 'thinking': f'plan {i}', 'signature': f'sig{i}'},
            {'type': 'tool_use', 'id': tid, 'name': 'Bash', 'input': {'command': f'run {i}'}}]})
        tag = 'same' if repeat_every and i % repeat_every == 0 else f'out{i}'
        msgs.append({'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': tid, 'content': big_output(tag)}]})
    return msgs


class RewriteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.blobs = tempfile.mkdtemp()
        active._memo.clear()

    def test_short_body_untouched(self) -> None:
        raw = json.dumps({'messages': conversation(10)}).encode()
        out, st = active.rewrite_body(raw, self.blobs)
        self.assertIs(out, raw)
        self.assertEqual(st.get('skipped'), 'short')

    def test_compresses_old_and_keeps_recent(self) -> None:
        msgs = conversation(60)
        orig = copy.deepcopy(msgs)
        new, st = active.rewrite_messages(msgs, self.blobs)
        w = active.watermark(len(msgs))
        self.assertGreater(w, 0)
        self.assertGreater(st['compressed'], 0)
        self.assertEqual(msgs, orig, 'input must not be mutated')
        self.assertEqual(new[w:], orig[w:], 'recent messages must be byte identical')
        changed = [i for i in range(w) if new[i] != orig[i]]
        self.assertTrue(changed)
        for i in changed:
            self.assertEqual(orig[i]['role'], 'user')
        for a, b in zip(new, orig):
            if b['role'] == 'assistant':
                self.assertEqual(a, b, 'assistant, thinking and tool_use blocks must be untouched')
            if isinstance(b['content'], list):
                self.assertEqual([x.get('tool_use_id') for x in a['content']], [x.get('tool_use_id') for x in b['content']])
        sample = new[changed[0]]['content'][0]['content']
        self.assertIn('ValueError: bad', sample, 'errors must survive compression')
        path = sample.split('full original at ')[1].split(']')[0]
        self.assertEqual(_read_text(path), orig[changed[0]]['content'][0]['content'])

    def test_deterministic_and_prefix_stable(self) -> None:
        msgs = conversation(70, repeat_every=5)
        a, _ = active.rewrite_messages(msgs[:121], self.blobs)
        active._memo.clear()
        b, _ = active.rewrite_messages(msgs[:121], self.blobs)
        self.assertEqual(json.dumps(a), json.dumps(b), 'same input must give the same bytes')
        w1, w2 = active.watermark(81), active.watermark(119)
        self.assertEqual(w1, w2)
        p1, _ = active.rewrite_messages(msgs[:81], self.blobs)
        p2, _ = active.rewrite_messages(msgs[:119], self.blobs)
        self.assertEqual(json.dumps(p1[:w1]), json.dumps(p2[:w1]), 'rewritten prefix must not change between steps')
        w3 = active.watermark(141)
        p3, _ = active.rewrite_messages(msgs[:141], self.blobs)
        self.assertGreater(w3, w1)
        self.assertEqual(json.dumps(p1[:w1]), json.dumps(p3[:w1]), 'older prefix must stay stable when the watermark moves')

    def test_dedup_first_copy_wins_and_errors_untouched(self) -> None:
        msgs = conversation(60, repeat_every=3)
        msgs[2]['content'][0]['is_error'] = True
        new, st = active.rewrite_messages(msgs, self.blobs)
        self.assertGreater(st['dups'], 0)
        self.assertEqual(new[2], msgs[2], 'error results must be untouched')
        stubs = [m['content'][0]['content'] for m in new[:active.watermark(len(msgs))]
                 if m['role'] == 'user' and isinstance(m['content'], list)
                 and m['content'][0]['content'].startswith('[cq-shadow: identical')]
        self.assertTrue(stubs)

    def test_memo_bounds_memory_and_does_not_pin_uncompressed(self) -> None:
        incompressible = 'x' * 3000  # single line: header makes candidate longer than MAX_RATIO * len(text)
        sha = active._sha(incompressible)
        res1 = active._compress(incompressible, sha, self.blobs)
        self.assertIs(res1, incompressible)
        self.assertIn(sha, active._memo)
        self.assertIsNone(active._memo[sha], 'uncompressed misses must cache None, not full text')
        self.assertEqual(active._memo_bytes, 0)
        res2 = active._compress(incompressible, sha, self.blobs)
        self.assertIs(res2, incompressible)

        orig_limit = active.MAX_MEMO_BYTES
        try:
            active.MAX_MEMO_BYTES = 1200
            active._memo.clear()
            for i in range(10):
                txt = big_output(f'cap{i}')
                active._compress(txt, active._sha(txt), self.blobs)
            self.assertLessEqual(active._memo_bytes, active.MAX_MEMO_BYTES)
        finally:
            active.MAX_MEMO_BYTES = orig_limit
            active._memo.clear()

    def test_active_r79_prefix_refs_and_disk_recovery(self) -> None:
        active._sessions.clear()
        raw_repeat = 'log entry line payload ' * 30
        msgs = [
            {'role': 'user', 'content': 'inspect logs'},
            {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 't1', 'name': 'Bash', 'input': {'command': 'a'}}]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't1', 'content': raw_repeat}]},
            {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 't2', 'name': 'Bash', 'input': {'command': 'a'}}]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't2', 'content': raw_repeat}]},
        ]
        raw = json.dumps({'messages': msgs}).encode()
        out_bytes, st = active.rewrite_body(raw, self.blobs, now_s=1000.0)
        self.assertGreater(st['refs'], 0)
        body = json.loads(out_bytes)
        self.assertEqual(body['messages'][2]['content'][0]['content'], raw_repeat)
        ref = body['messages'][4]['content'][0]['content']
        self.assertTrue(ref.startswith('[=3 blob:'))
        handle = ref.split('blob:')[1].rstrip(']')
        store = active.DiskBlobStore(self.blobs)
        self.assertEqual(_read_text(store.path_for(handle)), raw_repeat)

    def test_active_r79_near_dup_delta_and_tier2_archival(self) -> None:
        active._sessions.clear()
        store = active.DiskBlobStore(self.blobs)
        h1 = store.put('orig1')
        h2 = store.put('orig2')
        v1 = (
            f'[vmm-folded:cmd blob:{h1}]\n'
            '# batch 1\n'
            'worker 10 processed item 1\n'
            '  ... 50 similar lines L3-L52 ...\n'
            'worker 10 processed item 54\n'
            'FAILED: batch 10 mismatch\n'
            'done'
        )
        v2 = (
            f'[vmm-folded:cmd blob:{h2}]\n'
            '# batch 2\n'
            'worker 11 processed item 1\n'
            '  ... 50 similar lines L3-L52 ...\n'
            'worker 11 processed item 54\n'
            'FAILED: batch 11 mismatch\n'
            'done'
        )
        msgs = [
            {'role': 'user', 'content': 'run batches'},
            {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'b1', 'name': 'Bash', 'input': {'command': 'b1'}}]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'b1', 'content': v1}]},
            {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'b2', 'name': 'Bash', 'input': {'command': 'b2'}}]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'b2', 'content': v2}]},
        ]
        out_bytes, st = active.rewrite_body(json.dumps({'messages': msgs}).encode(), self.blobs, now_s=2000.0)
        self.assertEqual(st['refs'], 1)
        body = json.loads(out_bytes)
        ref = body['messages'][4]['content'][0]['content']
        self.assertTrue(ref.startswith('[~3 blob:'))
        self.assertIn('FAILED: batch 11 mismatch', ref)

        # Tier-2 archival produces thinner stub while retaining salient error & disk original
        long_msgs = conversation(60)
        rew, rst = active.rewrite_messages(long_msgs, self.blobs, w_override=80, w2_override=40)
        self.assertEqual(rst['w2'], 40)
        t2_sample = rew[2]['content'][0]['content']
        self.assertIn('archived tool output', t2_sample)
        self.assertIn('ValueError: bad', t2_sample)
        t2_path = t2_sample.split('full original at ')[1].split(']')[0]
        self.assertEqual(_read_text(t2_path), long_msgs[2]['content'][0]['content'])

    def test_active_r13_disk_blob_collision_widening(self) -> None:
        store = active.DiskBlobStore(self.blobs)
        txt = 'unique content for collision widening test'
        h16 = active._sha(txt)[:16]
        os.makedirs(self.blobs, exist_ok=True)
        with open(os.path.join(self.blobs, h16 + '.txt'), 'w', encoding='utf-8') as f:
            f.write('DIFFERENT EXISTING CONTENT')
        handle = store.put(txt)
        self.assertEqual(len(handle), 32)
        self.assertEqual(_read_text(store.path_for(handle)), txt)

    def test_warm_multi_turn_watermark_advance_never_deadlocks(self) -> None:
        """Regression test: warm turn with target > w calls _measure_savings -> _compress under _lock."""
        active._sessions.clear()
        msgs_t1 = conversation(25)
        raw1 = json.dumps({'messages': msgs_t1}).encode()
        out1, st1 = active.rewrite_body(raw1, self.blobs, now_s=5000.0)
        self.assertNotEqual(st1.get('skipped'), 'short')
        self.assertLess(len(out1), len(raw1))

        # Warm turn 2 (10s later < 300s TTL) with more messages -> target > w -> must NOT deadlock!
        msgs_t2 = conversation(35)
        raw2 = json.dumps({'messages': msgs_t2}).encode()
        out2, st2 = active.rewrite_body(raw2, self.blobs, now_s=5010.0)
        self.assertIn(st2.get('gov_mode'), ('warm_hold', 'warm_payback_staged', 'warm_payback_direct'))
        self.assertLessEqual(len(out2), len(raw2))

    def test_r01_cow_immutability_and_lock_striped_concurrency(self) -> None:
        """Structural CoW preserves input immutability and lock-striping isolates sessions."""
        active._sessions.clear()
        msgs = conversation(35, repeat_every=4)
        orig = copy.deepcopy(msgs)
        store = active.DiskBlobStore(self.blobs)
        cow_msgs, refs = active._reference_repeated_views(msgs, store)
        self.assertGreater(refs, 0)
        self.assertEqual(msgs, orig, '_reference_repeated_views must never mutate input via CoW')
        self.assertNotEqual(cow_msgs, orig)

        errors: list[Exception] = []
        barrier = threading.Barrier(8)

        def worker(idx: int) -> None:
            try:
                m1 = conversation(25 if idx < 2 else 12, repeat_every=5)
                m1[0]['content'] = f'distinct session {idx}'
                m2 = conversation(35 if idx < 2 else 14, repeat_every=5)
                m2[0]['content'] = f'distinct session {idx}'
                r1 = json.dumps({'messages': m1}).encode()
                r2 = json.dumps({'messages': m2}).encode()
                barrier.wait()
                o1, _ = active.rewrite_body(r1, self.blobs, now_s=6000.0)
                o2, _ = active.rewrite_body(r2, self.blobs, now_s=6010.0)
                self.assertLessEqual(len(o1), len(r1))
                self.assertLessEqual(len(o2), len(r2))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=15)
        self.assertEqual(errors, [])

    def test_r02_c99_aho_corasick_and_shape_fold_bit_exact_parity(self) -> None:
        """C99 GIL-free Aho-Corasick & shape-folder must match pure Python bit-for-bit."""
        from claude_quota_frontier import output_compressor as oc

        self.assertIsNotNone(oc._FAST_SCAN_LIB, '_fast_scan.so must load on this host')
        corpus = [
            # 1. Routine logs + mixed errors, errnos, HTTP codes, file:line, metrics, zero-errors
            "\n".join(
                [f"2026-12-14 10:00:{i%60:02d} INFO worker step {i} completed ok in {i % 7} ms" for i in range(80)]
                + [
                    "2026-12-14 10:01:01 INFO worker processed=100 errors=0 warnings=0",
                    "Traceback (most recent call last):",
                    '  File "/srv/app/run.py", line 42, in main',
                    "    raise RuntimeError('boom')",
                    "ValueError: invalid config",
                    "HTTP/1.1 503 Service Unavailable",
                    "connect failed: ECONNREFUSED on /var/run/sock",
                    "src/lib/parser.ts:128:14 TS2345 type mismatch",
                    "Makefile:19: recipe failed",
                    "  at handler (/srv/web/index.js:77:9)",
                    "p99_latency=142ms throughput=980 ops/s",
                    "exit code 0",
                    "exit code 1",
                    "  ● should reject expired tokens",
                    "not ok 7 - auth handshake",
                    "NOT  OK custom check",
                    "E   AssertionError: expected 1 == 2",
                    "SQLSTATE[42501] permission denied",
                    "https://example.com:8443/healthz ok",
                    "========================================",
                    "========================================",
                    "========================================",
                    "========================================",
                    "========================================",
                ]
                + [f"batch item {k} status ok\t\tval={k}" for k in range(12)]
            ),
            # 2. Unified diff with anchors and lockfile
            "\n".join(
                ["diff --git a/app.py b/app.py", "--- a/app.py", "+++ b/app.py", "@@ -1,3 +1,4 @@"]
                + [f" context line {i}" for i in range(30)]
                + ["+raise ValueError('bad')", "-old_call()"]
            ),
            # 3. Pytest output with passing + failing + summary
            "\n".join(
                ["=== test session starts ==="]
                + [f"tests/test_x.py::test_case_{i} PASSED" for i in range(40)]
                + ["=== FAILURES ===", "FAILED tests/test_x.py::test_boom - AssertionError", "1 failed, 40 passed in 1.2s"]
            ),
            # 4. JSONL output with summary keys and bulk records
            "\n".join(
                ["{", '  "status": "degraded",', '  "p95_ms": 420,']
                + [f'  "item_{i}": {i},' for i in range(40)]
                + ['  "error": "timeout"', "}"]
            ),
            # 5. Unicode + CRLF edge case for shape fold fallback
            "alpha 1\r\nalpha 2\r\nalpha 3\r\nalpha 4\r\nalpha 5\r\nalpha 6\r\nalpha 7\r\nalpha 8\r\n● utf8",
        ]
        saved_lib = oc._FAST_SCAN_LIB
        saved_active_lib = active._FAST_SCAN_LIB
        try:
            for idx, text in enumerate(corpus):
                c_comp = oc.compress_tool_output("auto", text)
                c_fold = active._shape_fold_text(text)

                oc._FAST_SCAN_LIB = None
                active._FAST_SCAN_LIB = None
                py_comp = oc.compress_tool_output("auto", text)
                py_fold = active._shape_fold_text(text)

                oc._FAST_SCAN_LIB = saved_lib
                active._FAST_SCAN_LIB = saved_active_lib

                self.assertEqual(c_comp, py_comp, f"compress_tool_output parity mismatch on sample {idx}")
                self.assertEqual(c_fold, py_fold, f"_shape_fold_text parity mismatch on sample {idx}")
        finally:
            oc._FAST_SCAN_LIB = saved_lib
            active._FAST_SCAN_LIB = saved_active_lib

    def test_r03_tier2_salient_c99_parity_and_prefix_cache_invalidation(self) -> None:
        """C99 _tier2_stub matches pure Python bit-for-bit & prefix cache invalidates on tamper."""
        sample = "\n".join(
            [f"2026-12-14 INFO step {i} ok exit code 0" for i in range(60)]
            + ["ValueError: bad_input", "CRITICAL_TOKEN: abc123", "exit code 2", "KPI_LATENCY=99"]
            + [f"2026-12-14 INFO tail {i} ok" for i in range(10)]
        )
        sha = active._sha(sample)
        c_stub = active._tier2_stub(sample, sha, self.blobs)
        saved = active._FAST_SCAN_LIB
        try:
            active._FAST_SCAN_LIB = None
            py_stub = active._tier2_stub(sample, sha, self.blobs)
        finally:
            active._FAST_SCAN_LIB = saved
        self.assertEqual(c_stub, py_stub)
        self.assertNotIn("exit code 0", (c_stub or "").split("omitted) ...\n")[1])
        self.assertIn("exit code 2", c_stub or "")

        # Verify warm prefix cache hit produces identical output AND invalidates if earlier block changes
        active._sessions.clear()
        m1 = conversation(60)
        raw1 = json.dumps({'messages': m1}).encode()
        out1, _ = active.rewrite_body(raw1, self.blobs, now_s=7000.0)
        m2 = conversation(62)
        raw2 = json.dumps({'messages': m2}).encode()
        out2_a, _ = active.rewrite_body(raw2, self.blobs, now_s=7005.0)
        out2_b, _ = active.rewrite_body(raw2, self.blobs, now_s=7006.0)
        self.assertEqual(out2_a, out2_b)

        # Tamper with an earlier message below watermark -> cache MUST invalidate cleanly
        m2_tampered = copy.deepcopy(m2)
        m2_tampered[2]['content'][0]['content'] = big_output('tampered_unique')
        out_tampered, _ = active.rewrite_body(json.dumps({'messages': m2_tampered}).encode(), self.blobs, now_s=7007.0)
        self.assertNotEqual(out_tampered, out2_a)
        b_tamp = json.loads(out_tampered)
        path = b_tamp['messages'][2]['content'][0]['content'].split('full original at ')[1].split(']')[0]
        self.assertEqual(_read_text(path), m2_tampered[2]['content'][0]['content'])

    def test_r04_wire_prefix_splice_parity_and_tamper(self) -> None:
        """Zero-parse wire-prefix splice matches full JSON rewrite & rejects 1-byte tamper."""
        active._sessions.clear()
        m1 = conversation(65, repeat_every=7)
        m2_hold = conversation(66, repeat_every=7)   # +1 pair -> warm_hold -> hits zero-parse wire splice
        m3_adv = conversation(71, repeat_every=7)    # +5 pairs -> warm_payback -> seamless fallback
        raw1 = json.dumps({'model': 'claude-sonnet-4-6', 'system': 'sys prompt', 'messages': m1}).encode()
        raw2 = json.dumps({'model': 'claude-sonnet-4-6', 'system': 'sys prompt', 'messages': m2_hold}).encode()
        raw3 = json.dumps({'model': 'claude-sonnet-4-6', 'system': 'sys prompt', 'messages': m3_adv}).encode()

        # Run WITH wire-prefix splice enabled
        out1_s, _ = active.rewrite_body(raw1, self.blobs, now_s=8000.0)
        out2_s, st2_s = active.rewrite_body(raw2, self.blobs, now_s=8005.0)
        self.assertEqual(st2_s['gov_mode'], 'warm_hold')
        self.assertEqual(st2_s.get('wire_splice'), 1, 'warm_hold must take zero-parse wire-splice fast path')
        out3_s, st3_s = active.rewrite_body(raw3, self.blobs, now_s=8010.0)

        # Run WITHOUT wire-prefix splice (reference full JSON parse path)
        active._sessions.clear()
        saved = active._FAST_SCAN_LIB
        try:
            active._FAST_SCAN_LIB = None
            out1_ref, _ = active.rewrite_body(raw1, self.blobs, now_s=8000.0)
            out2_ref, st2_ref = active.rewrite_body(raw2, self.blobs, now_s=8005.0)
            out3_ref, st3_ref = active.rewrite_body(raw3, self.blobs, now_s=8010.0)
        finally:
            active._FAST_SCAN_LIB = saved

        self.assertEqual(json.loads(out1_s), json.loads(out1_ref))
        self.assertEqual(json.loads(out2_s), json.loads(out2_ref))
        self.assertEqual(json.loads(out3_s), json.loads(out3_ref))
        self.assertEqual(st2_s['refs'], st2_ref['refs'])
        self.assertEqual(st2_s['w'], st2_ref['w'])
        self.assertEqual(st2_s['w2'], st2_ref['w2'])
        self.assertEqual(st3_s['w'], st3_ref['w'])
        self.assertEqual(st3_s['w2'], st3_ref['w2'])

        # Tamper 1 byte inside messages[0..w-1] -> BLAKE2b-192 MUST reject splice and re-rewrite cleanly
        active._sessions.clear()
        active.rewrite_body(raw1, self.blobs, now_s=8100.0)
        m2_mod = copy.deepcopy(m2_hold)
        m2_mod[2]['content'][0]['content'] = big_output('wire_tamper_X')
        raw2_mod = json.dumps({'model': 'claude-sonnet-4-6', 'system': 'sys prompt', 'messages': m2_mod}).encode()
        out_mod, st_mod = active.rewrite_body(raw2_mod, self.blobs, now_s=8105.0)
        self.assertNotEqual(st_mod.get('wire_splice'), 1)
        self.assertNotEqual(json.loads(out_mod), json.loads(out2_s))
        p_mod = json.loads(out_mod)['messages'][2]['content'][0]['content'].split('full original at ')[1].split(']')[0]
        self.assertEqual(_read_text(p_mod), m2_mod[2]['content'][0]['content'])

    def test_r08_structural_json_and_periodic_block_folding(self) -> None:
        """Minified/pretty JSON arrays & periodic P=2..8 blocks compress >85% while keeping errors."""
        rows = [{"id": f"r{i:04d}", "status": "ok", "v": i} for i in range(120)]
        rows[61]["status"] = "ERROR: buried_json_needle_61"
        raw_min = json.dumps({"ok": True, "total": 120, "rows": rows}, separators=(",", ":"))
        c_t1 = active._compress(raw_min, active._sha(raw_min), self.blobs, tier=1)
        c_t2 = active._compress(raw_min, active._sha(raw_min), self.blobs, tier=2)
        self.assertLess(len(c_t1), len(raw_min) * 0.20)
        self.assertLess(len(c_t2), len(raw_min) * 0.20)
        self.assertIn("buried_json_needle_61", c_t1)
        self.assertIn("buried_json_needle_61", c_t2)
        p1 = c_t1.split("full original at ")[1].split("]")[0]
        self.assertEqual(_read_text(p1), raw_min)

        # Period-4 non-log key-value block folding preserves buried salient block
        blocks = []
        for i in range(40):
            val = "CRITICAL: node_fault_22" if i == 22 else "normal"
            blocks.append(f"node_{i}\n  addr=10.0.0.{i}\n  state={val}\n  zone=a")
        kv = "\n".join(blocks)
        pf = active._periodic_block_fold(kv)
        self.assertIsNotNone(pf)
        assert pf is not None
        self.assertLess(len(pf), len(kv) * 0.35)
        self.assertIn("node_fault_22", pf)

    def test_r13_raw_near_duplicate_delta_referencing(self) -> None:
        """Raw tool_result near-duplicates (edited file / re-run pytest) emit lossless [~addr] deltas."""
        active._sessions.clear()
        f1 = "\n".join(f"def op_{i}(x): return x + {i}" for i in range(100))
        lines2 = f1.split("\n")
        lines2[42] = "def op_42(x): return x + 999  # patched"
        f2 = "\n".join(lines2)
        msgs = [
            {"role": "user", "content": "edit op_42"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "m.py"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": f1}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "Read", "input": {"file_path": "m.py"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": f2}]},
        ]
        raw = json.dumps({"model": "claude-sonnet-4-6", "messages": msgs}).encode("utf-8")
        out, st = active.rewrite_body(raw, self.blobs, now_s=9000.0)
        self.assertEqual(st["refs"], 1)
        self.assertLess(len(out), len(raw) * 0.65)
        body = json.loads(out)
        self.assertEqual(body["messages"][2]["content"][0]["content"], f1, "earlier prefix must stay byte-identical")
        delta = body["messages"][4]["content"][0]["content"]
        self.assertTrue(delta.startswith("[~3 blob:"))
        self.assertIn("L43: def op_42(x): return x + 999  # patched", delta)
        handle = delta.split("blob:")[1].split("|")[0]
        self.assertEqual(_read_text(active.DiskBlobStore(self.blobs).path_for(handle)), f2)

    def test_r14_raw_insert_delete_hunk_deltas_and_multi_file_headers(self) -> None:
        """±K line insertion/deletion/replacement hunks match across shared file headers."""
        active._sessions.clear()
        hdr = ["#!/usr/bin/env python3", "from __future__ import annotations"]
        a1 = hdr + [f"def alpha_{i}(): return {i}" for i in range(90)]
        a2 = a1[:45] + ["def alpha_inserted():", "    return 777"] + a1[45:]
        a3 = a1[:20] + a1[23:]
        b1 = hdr + [f"def beta_{i}(): return {i}" for i in range(90)]
        b2 = b1[:30] + ["# hotfix", "BETA_FLAG = True"] + b1[31:]
        msgs = [{"role": "user", "content": "edit alpha and beta"}]
        for idx, lines in enumerate([a1, b1, a2, a3, b2], 1):
            msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"h{idx}", "name": "Read", "input": {"p": f"{idx}.py"}}]})
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"h{idx}", "content": "\n".join(lines)}]})
        raw = json.dumps({"model": "claude-sonnet-4-6", "messages": msgs}).encode("utf-8")
        out, st = active.rewrite_body(raw, self.blobs, now_s=9100.0)
        self.assertEqual(st["refs"], 3)
        self.assertLess(len(out), len(raw) * 0.50)
        body = json.loads(out)
        self.assertIn("@L46 +2:", body["messages"][6]["content"][0]["content"])
        self.assertIn("return 777", body["messages"][6]["content"][0]["content"])
        self.assertIn("@L21-L23 deleted", body["messages"][8]["content"][0]["content"])
        self.assertIn("[~5 blob:", body["messages"][10]["content"][0]["content"])
        self.assertIn("BETA_FLAG = True", body["messages"][10]["content"][0]["content"])

    def test_r15_zero_parse_short_fastpath_soundness(self) -> None:
        """C99 zero-parse fast path skips distinct short sessions & NEVER skips repeats/near-dups/malformed."""
        # 1. Distinct short session (10 distinct tool outputs) -> C99 proves skip=1
        msgs = [{"role": "user", "content": "inspect cluster"}]
        for idx, topic in enumerate(["nginx", "postgres", "redis", "docker", "systemd", "caddy", "kernel", "disk"]):
            txt = "\n".join(f"{topic}_subsystem_metric line_{k} value={k * 3}" for k in range(30))
            msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"s{idx}", "name": "Bash", "input": {"c": topic}}]})
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"s{idx}", "content": txt}]})
        raw_distinct = json.dumps({"model": "claude-sonnet-4-6", "messages": msgs}).encode("utf-8")
        self.assertEqual(active._FAST_SCAN_LIB.json_short_skip_check(raw_distinct, len(raw_distinct), active.KEEP), 1)
        out_d, st_d = active.rewrite_body(raw_distinct, self.blobs)
        self.assertIs(out_d, raw_distinct)
        self.assertEqual(st_d.get("skipped"), "short")

        # 2. Exact repeat -> C99 MUST return 0 so Python deduplicates!
        msgs_rep = list(msgs) + [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "s99", "name": "Bash", "input": {"c": "nginx"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "s99", "content": msgs[2]["content"][0]["content"]}]},
        ]
        raw_rep = json.dumps({"model": "claude-sonnet-4-6", "messages": msgs_rep}).encode("utf-8")
        self.assertEqual(active._FAST_SCAN_LIB.json_short_skip_check(raw_rep, len(raw_rep), active.KEEP), 0)
        out_r, st_r = active.rewrite_body(raw_rep, self.blobs)
        self.assertEqual(st_r.get("refs"), 1)
        self.assertLess(len(out_r), len(raw_rep))

        # 3. Malformed JSON -> C99 MUST return 0 so json.loads raises cleanly
        self.assertEqual(active._FAST_SCAN_LIB.json_short_skip_check(b"{not json", 9, active.KEEP), 0)

    def test_r18_list_content_tool_result_refs_and_image_safety(self) -> None:
        """Anthropic MCP list-content tool_results get exact+delta refs while images stay untouched."""
        active._sessions.clear()
        base = [f"mcp_row_{i:04d} status=ok val={i}" for i in range(100)]
        t1 = "\n".join(base)
        t2_lines = list(base)
        t2_lines[50] = "mcp_row_0050 status=ERROR val=50"
        t2 = "\n".join(t2_lines)
        img = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
        msgs = [
            {"role": "user", "content": "check mcp rows"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "m1", "name": "mcp__q", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "m1", "content": [{"type": "text", "text": t1}, img]}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "m2", "name": "mcp__q", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "m2", "content": [{"type": "text", "text": t1}]}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "m3", "name": "mcp__q", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "m3", "content": [{"type": "text", "text": t2}]}]},
        ]
        orig = copy.deepcopy(msgs)
        raw = json.dumps({"model": "claude-sonnet-4-6", "messages": msgs}).encode("utf-8")
        out, st = active.rewrite_body(raw, self.blobs, now_s=9500.0)
        self.assertEqual(msgs, orig, "input must stay immutable")
        self.assertEqual(st["refs"], 2)
        self.assertLess(len(out), len(raw) * 0.45)
        body = json.loads(out)
        self.assertEqual(body["messages"][2]["content"][0]["content"][1], img, "image block must never be mutated")
        self.assertTrue(body["messages"][4]["content"][0]["content"][0]["text"].startswith("[=3 blob:"))
        self.assertIn("L51: mcp_row_0050 status=ERROR val=50", body["messages"][6]["content"][0]["content"][0]["text"])

    def test_r22_pigeonhole_12line_sketch_soundness_and_zero_split(self) -> None:
        """12-line Pigeonhole/prefix+suffix sketch rejects colliding distinct logs in C99 zero-parse
        while preserving 100% recall on exact boundary near-duplicates (8/12 diffs, p+s=half, escaped \\\\n)."""
        self.assertIsNotNone(active._FAST_SCAN_LIB)
        # 1. Distinct logs with identical digit-normalized 2-line header + shared last line MUST take C99 zero-parse
        msgs_dist = [{"role": "user", "content": "check workers"}]
        for i in range(6):
            lines = [f"worker{i} 2026-12-14 INFO step {k} ok in {k % 5}ms" for k in range(30)]
            lines.append("ValueError: shared_footer")
            msgs_dist.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"w{i}", "name": "Bash", "input": {}}]})
            msgs_dist.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"w{i}", "content": "\n".join(lines)}]})
        raw_dist = json.dumps({"model": "claude-sonnet-4-6", "messages": msgs_dist}).encode("utf-8")
        self.assertEqual(active._FAST_SCAN_LIB.json_short_skip_check(raw_dist, len(raw_dist), active.KEEP), 1)
        out_dist, st_dist = active.rewrite_body(raw_dist, self.blobs, now_s=9600.0)
        self.assertEqual(out_dist, raw_dist)
        self.assertEqual(st_dist, {"skipped": "short"})

        # 2. Exact Pigeonhole boundary: N=12 lines, 8 differing lines (4 matching: 0, 5, 10, 11; line 1 differs only in digits)
        base12 = [f"hdr_alpha_{k:02d} " + ("x" * 160) for k in range(12)]
        mod12 = list(base12)
        mod12[1] = "hdr_alpha_99 " + ("x" * 160)
        for k in (2, 3, 4, 6, 7, 8, 9):  # total 8 differing lines, 4 matching (0, 5, 10, 11)
            mod12[k] = f"hdr_alpha_{k:02d} D{k}"
        t_base12, t_mod12 = "\n".join(base12), "\n".join(mod12)
        msgs_b12 = [
            {"role": "user", "content": "boundary12"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "b1", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b1", "content": t_base12}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "b2", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b2", "content": t_mod12}]},
        ]
        raw_b12 = json.dumps({"model": "claude-sonnet-4-6", "messages": msgs_b12}).encode("utf-8")
        self.assertEqual(active._FAST_SCAN_LIB.json_short_skip_check(raw_b12, len(raw_b12), active.KEEP), 0)
        _, st_b12 = active.rewrite_body(raw_b12, self.blobs, now_s=9601.0)
        self.assertEqual(st_b12["refs"], 1)

        # 3. Exact prefix+suffix boundary: na=12, nb=13 with p=3, s=4 -> (3+4)*2 = 14 >= 13 -> MUST NOT skip and MUST match hunk
        h_a = [f"rec_row_{k:02d} " + ("y" * 65) for k in range(12)]
        h_b = h_a[:3] + [f"inserted_{k} " + ("z" * 10) for k in range(6)] + h_a[8:]  # 3 + 6 + 4 = 13 lines
        msgs_hk = [
            {"role": "user", "content": "hunk_boundary"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "h1", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "h1", "content": "\n".join(h_a)}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "h2", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "h2", "content": "\n".join(h_b)}]},
        ]
        raw_hk = json.dumps({"model": "claude-sonnet-4-6", "messages": msgs_hk}).encode("utf-8")
        self.assertEqual(active._FAST_SCAN_LIB.json_short_skip_check(raw_hk, len(raw_hk), active.KEEP), 0)
        _, st_hk = active.rewrite_body(raw_hk, self.blobs, now_s=9602.0)
        self.assertEqual(st_hk["refs"], 1)

        # 4. Literal backslash-n (\\n) inside lines MUST NOT confuse C99 newline counting vs Python split("\n")
        esc_a = [f"regex_line_{k:02d} = r'foo\\nbar' " + ("q" * 50) for k in range(16)]
        esc_b = list(esc_a)
        esc_b[8] = "regex_line_08 = r'foo\\nbaz' # edited"
        msgs_esc = [
            {"role": "user", "content": "escape_test"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "e1", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "e1", "content": "\n".join(esc_a)}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "e2", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "e2", "content": "\n".join(esc_b)}]},
        ]
        raw_esc = json.dumps({"model": "claude-sonnet-4-6", "messages": msgs_esc}).encode("utf-8")
        self.assertEqual(active._FAST_SCAN_LIB.json_short_skip_check(raw_esc, len(raw_esc), active.KEEP), 0)
        _, st_esc = active.rewrite_body(raw_esc, self.blobs, now_s=9603.0)
        self.assertEqual(st_esc["refs"], 1)

    def test_r23_ndjson_and_table_structural_folding(self) -> None:
        """NDJSON/JSONL and psql/Markdown/CSV tables fold 88-95% while rescuing 100% of
        compound uppercase error enums (ERROR_SYNC, CRITICAL_REGRESSION, FAILED_WEBHOOK) and disk blobs."""
        nd_rows = [
            json.dumps({
                "ts": f"2026-12-14T00:{i // 60:02d}:{i % 60:02d}Z",
                "req_id": f"req_{i:04d}_{chr(97 + i % 26)}",
                "status": 502 if i == 42 else 200,
                "error": "DEADLOCK_DETECTED" if i == 42 else None,
                "latency_ms": 10.5 + (i % 11),
            }, separators=(",", ":"))
            for i in range(60)
        ]
        nd_raw = "\n".join(nd_rows)
        nd_out = active._compress(nd_raw, active._sha(nd_raw), self.blobs, tier=1)
        self.assertLess(len(nd_out), len(nd_raw) * 0.25)
        self.assertIn("ndjson[60]", nd_out)
        self.assertIn("req_id:str", nd_out)
        self.assertIn("DEADLOCK_DETECTED", nd_out)

        psql_lines = [
            " id | slug | status ",
            "----+------+--------",
        ] + [
            f" {i:2d} | prop_{chr(97 + i % 26)}{i:02d} | {'ERROR_SYNC' if i == 31 else 'active'} "
            for i in range(50)
        ] + ["(50 rows)"]
        psql_raw = "\n".join(psql_lines)
        psql_out = active._compress(psql_raw, active._sha(psql_raw), self.blobs, tier=1)
        self.assertLess(len(psql_out), len(psql_raw) * 0.35)
        self.assertIn("table[psql, 50 rows, 3 cols]", psql_out)
        self.assertIn("ERROR_SYNC", psql_out)
        self.assertIn("(50 rows)", psql_out)

        csv_lines = ["res_id,listing,region,payout,state"] + [
            f"R{i:04d},L{chr(65 + i % 26)}{i:02d},US-{i % 5},{200 + i}.50,{'FAILED_WEBHOOK' if i == 35 else 'ok'}"
            for i in range(60)
        ]
        csv_raw = "\n".join(csv_lines)
        csv_out = active._compress(csv_raw, active._sha(csv_raw), self.blobs, tier=1)
        self.assertLess(len(csv_out), len(csv_raw) * 0.30)
        self.assertIn("table[csv, 60 rows, 5 cols]", csv_out)
        self.assertIn("FAILED_WEBHOOK", csv_out)
        # Verify compound enum also rescued directly by output_compressor (non-table log)
        log_lines = [f"2026-12-14 00:00:{i % 60:02d} INFO row {i} ok" for i in range(40)]
        log_lines[22] = "row 22 verdict=CRITICAL_REGRESSION"
        comp = active.compress_tool_output("log", "\n".join(log_lines))["compressed_text"]
        self.assertIn("CRITICAL_REGRESSION", comp)

    def test_wire_splice_tail_alignment_exact_parity(self) -> None:
        """In-splice O(1) tail alignment produces byte-identical padded output vs full path."""
        base_code = "\n".join(["# alpha mod", "from __future__ import annotations"] + [f"def fn_{i:03d}(x): return x + {i}" for i in range(90)])
        msgs = [{"role": "user", "content": "r26 parity"}]
        for i in range(55):
            tid = f"t26_{i:03d}"
            msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": "Bash", "input": {}}]})
            body = base_code if i == 52 else "\n".join(f"r26_{i} INFO step {k} ok" for k in range(180))
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": body}]})
        raw1 = json.dumps({"model": "claude-sonnet-4-6", "messages": msgs}, separators=(",", ":")).encode("utf-8")

        # Find a patch length that actually triggers padding (lost > 0 and profitable)
        chosen_raw2 = None
        for pad_try in range(1, 260, 17):
            patched = base_code.replace("def fn_045(x): return x + 45", f"def fn_045(x): return x + {pad_try}  # {'p' * pad_try}")
            msgs2 = list(msgs) + [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t26_edit", "name": "Read", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t26_edit", "content": patched}]},
            ]
            cand_raw2 = json.dumps({"model": "claude-sonnet-4-6", "messages": msgs2}, separators=(",", ":")).encode("utf-8")
            active._sessions.clear()
            active._wire_index.clear()
            active.rewrite_body(raw1, self.blobs, now_s=9700.0)
            out_sp, st_sp = active.rewrite_body(cand_raw2, self.blobs, now_s=9705.0)
            if st_sp.get("padded") == 1:
                chosen_raw2 = cand_raw2
                # Compare against full non-splice path (clearing _wire_index forces full _align_tail)
                active._sessions.clear()
                active._wire_index.clear()
                active.rewrite_body(raw1, self.blobs, now_s=9700.0)
                active._wire_index.clear()
                out_full, st_full = active.rewrite_body(chosen_raw2, self.blobs, now_s=9705.0)
                self.assertEqual(st_sp.get("wire_splice"), 1)
                self.assertEqual(st_full.get("wire_splice", 0), 0)
                self.assertEqual(st_full.get("padded"), 1)
                self.assertEqual(out_sp, out_full, "wire-spliced padded output must be byte-identical to full path")
                break
        self.assertIsNotNone(chosen_raw2, "expected at least one length to trigger alignment padding")

    def test_folding_diff_lockfile_and_vendor_traceback_folding(self) -> None:
        """Lockfile diff hunks & deep Python/Node vendor tracebacks fold while preserving app frames."""
        from cqshadow import active as _act
        _ = _act
        sys.path.insert(0, os.path.join(ROOT, 'vendor'))
        from claude_quota_frontier.output_compressor import compress_tool_output

        lock_hunk = "\n".join(
            ["diff --git a/package-lock.json b/package-lock.json", "--- a/package-lock.json", "+++ b/package-lock.json", "@@ -1,300 +1,300 @@"]
            + [f'-  "pkg-{i}": "1.0.{i}",\n+  "pkg-{i}": "1.1.{i}",' for i in range(180)]
            + ["diff --git a/src/app.ts b/src/app.ts", "--- a/src/app.ts", "+++ b/src/app.ts", "@@ -10,3 +10,3 @@", "-const v = 1;", "+const v = 2;"]
        )
        dc = compress_tool_output('Bash', lock_hunk)
        self.assertIn("lockfile diff omitted", dc["compressed_text"])
        self.assertIn("+const v = 2;", dc["compressed_text"])
        self.assertLess(len(dc["compressed_text"]), len(lock_hunk) * 0.10)

        py_tb = "\n".join(
            ["Traceback (most recent call last):"]
            + ['  File "/srv/app/api.py", line 42, in handle\n    return dispatch()']
            + [f'  File "/usr/lib/python3.12/site-packages/pkg_{i}/core.py", line {10+i}, in f{i}\n    return next_fn()' for i in range(60)]
            + ['  File "/srv/app/db.py", line 91, in query\n    raise RuntimeError("REAL_DB_ERR")', 'RuntimeError: REAL_DB_ERR']
        )
        tc = compress_tool_output('Bash', py_tb)
        self.assertIn("vendor/runtime frames omitted", tc["compressed_text"])
        self.assertIn("REAL_DB_ERR", tc["compressed_text"])
        self.assertIn("/srv/app/api.py", tc["compressed_text"])
        self.assertLess(len(tc["compressed_text"]), len(py_tb) * 0.25)

    def test_r31_grep_and_find_brace_folding(self) -> None:
        """Distinct-file grep/rg & find trees fold via braces while preserving needles & all paths."""
        grep_lines = [
            f"src/mod_{i // 15}/file_{i:03d}.py:{10 + i}:    return compute_worker_payload(ctx, {i})"
            for i in range(180)
        ]
        grep_lines[77] = "src/mod_5/file_077.py:87:    raise RuntimeError('GREP_NEEDLE_77')"
        raw_grep = "\n".join(grep_lines)
        fg = active._compress(raw_grep, active._sha(raw_grep), self.blobs, tier=1)
        self.assertIn("GREP_NEEDLE_77", fg)
        self.assertLess(len(fg), len(raw_grep) * 0.30)

        find_lines = [f"packages/svc_{i // 10}/mod_{i:03d}.py" for i in range(120)]
        raw_find = "\n".join(find_lines)
        ff = active._compress(raw_find, active._sha(raw_find), self.blobs, tier=1)
        self.assertIn("{", ff)
        self.assertIn("mod_000.py", ff)
        self.assertIn("mod_119.py", ff)
        self.assertLess(len(ff), len(raw_find) * 0.65)

    def test_markup_html_xml_markup_folding(self) -> None:
        """Minified HTML & XML sitemaps fold structurally while preserving titles & buried errors."""
        items = "".join(f'<li class="row" data-id="{i}">item-{i} ok</li>' for i in range(300))
        html = f'<!DOCTYPE html><html><head><title>Portal</title></head><body><h1>Dashboard</h1><ul>{items}</ul><div class="alert">ERROR: HTML_NEEDLE_34</div></body></html>'
        fh = active._compress(html, active._sha(html), self.blobs, tier=1)
        self.assertIn("Portal", fh)
        self.assertIn("HTML_NEEDLE_34", fh)
        self.assertLess(len(fh), len(html) * 0.15)

        urls = "".join(f"<url><loc>https://ex.com/p/{i}</loc><lastmod>2026-12-14</lastmod></url>" for i in range(120))
        xml = f'<?xml version="1.0"?><urlset>{urls}<error>XML_NEEDLE_34</error></urlset>'
        fx = active._compress(xml, active._sha(xml), self.blobs, tier=1)
        self.assertIn("XML_NEEDLE_34", fx)
        self.assertLess(len(fx), len(xml) * 0.25)

    def test_r38_stage2_delta_tail_splice_exact_parity_and_tamper(self) -> None:
        """Stage-2 O(delta_msgs) incremental tail-splice matches full rewrite byte-for-byte & rejects tamper."""
        base = conversation(55, repeat_every=7)
        raw0 = json.dumps({"model": "claude-sonnet-4-6", "system": "sys", "messages": base}, separators=(",", ":")).encode("utf-8")
        cur = copy.deepcopy(base)
        turn_raws = []
        for t in range(4):
            tid = f"t38_{t}"
            cur.append({"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": "Bash", "input": {"c": t}}]})
            cur.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": f"ok turn {t}"}]})
            turn_raws.append(json.dumps({"model": "claude-sonnet-4-6", "system": "sys", "messages": cur}, separators=(",", ":")).encode("utf-8"))

        # Reference full-parse outputs
        active._sessions.clear()
        active._wire_index.clear()
        saved = active._FAST_SCAN_LIB
        refs = []
        try:
            active._FAST_SCAN_LIB = None
            active.rewrite_body(raw0, self.blobs, now_s=21000.0)
            for t, rt in enumerate(turn_raws):
                ro, _ = active.rewrite_body(rt, self.blobs, now_s=21005.0 + t * 4.0)
                refs.append(ro)
        finally:
            active._FAST_SCAN_LIB = saved

        # Fast path must hit delta_tail_splice=1 on all 4 warm turns with byte-exact parity
        active._sessions.clear()
        active._wire_index.clear()
        active.rewrite_body(raw0, self.blobs, now_s=21000.0)
        for t, rt in enumerate(turn_raws):
            out, st = active.rewrite_body(rt, self.blobs, now_s=21005.0 + t * 4.0)
            self.assertEqual(st.get("wire_splice"), 1)
            self.assertEqual(st.get("delta_tail_splice"), 1)
            self.assertEqual(out, refs[t], f"Stage-2 delta tail splice must be byte-identical on turn {t}")

        # 1-byte tamper in previous tail MUST reject delta_tail_splice and emit tampered content cleanly
        tampered = copy.deepcopy(cur)
        tampered[-3]["content"][0]["content"] += "!"
        raw_tamp = json.dumps({"model": "claude-sonnet-4-6", "system": "sys", "messages": tampered}, separators=(",", ":")).encode("utf-8")
        out_tamp, st_tamp = active.rewrite_body(raw_tamp, self.blobs, now_s=21030.0)
        self.assertEqual(st_tamp.get("delta_tail_splice", 0), 0)
        self.assertIn(b"ok turn 2!", out_tamp)




class Upstream(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a: object) -> None:
        _ = a
        return None

    def do_POST(self) -> None:
        SEEN.append(self.rfile.read(int(self.headers.get('Content-Length') or 0)))
        msg = b'{"ok":true}'
        self.send_response(200)
        self.send_header('Content-Length', str(len(msg)))
        self.end_headers()
        self.wfile.write(msg)


def free_port() -> int:
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


class ActiveProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.up, cls.px = free_port(), free_port()
        cls.srv = ThreadingHTTPServer(('127.0.0.1', cls.up), Upstream)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.tmp = tempfile.mkdtemp()
        cls.flag = os.path.join(cls.tmp, 'active.on')
        cls.proc = subprocess.Popen(
            [sys.executable, '-m', 'cqshadow.proxy', '--port', str(cls.px), '--upstream', f'http://127.0.0.1:{cls.up}',
             '--log', os.path.join(cls.tmp, 'shadow.jsonl'), '--active-flag', cls.flag,
             '--blobs', os.path.join(cls.tmp, 'blobs'), '--active-log', os.path.join(cls.tmp, 'active.jsonl')],
            cwd=ROOT, start_new_session=True)
        for _ in range(50):
            try:
                socket.create_connection(('127.0.0.1', cls.px), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls) -> None:
        import signal
        os.killpg(cls.proc.pid, signal.SIGTERM)
        cls.proc.wait(timeout=10)
        cls.srv.shutdown()
        cls.srv.server_close()

    def post(self, body: bytes) -> bytes:
        SEEN.clear()
        c = http.client.HTTPConnection('127.0.0.1', self.px, timeout=20)
        try:
            c.request('POST', '/v1/messages', body, {'Content-Type': 'application/json'})
            self.assertEqual(c.getresponse().read(), b'{"ok":true}')
            return SEEN[0]
        finally:
            c.close()

    def test_flag_off_is_byte_identical(self) -> None:
        if os.path.exists(self.flag):
            os.remove(self.flag)
        raw = json.dumps({'model': 'm', 'messages': conversation(60)}).encode()
        self.assertEqual(self.post(raw), raw)

    def test_flag_on_rewrites_valid_smaller_json(self) -> None:
        open(self.flag, 'w').close()
        try:
            raw = json.dumps({'model': 'm', 'messages': conversation(60)}).encode()
            got = self.post(raw)
            self.assertLess(len(got), len(raw))
            body = json.loads(got)
            self.assertEqual(body['model'], 'm')
            self.assertEqual(len(body['messages']), 121)
            self.assertEqual(self.post(b'{not json'), b'{not json', 'a bad body must be forwarded unchanged')
        finally:
            os.remove(self.flag)

    def test_r05_chunked_request_and_keepalive_reuse(self) -> None:
        """Proxy handles RFC-9112 chunked POST bodies and persistent HTTP/1.1 requests."""
        open(self.flag, 'w').close()
        try:
            raw = json.dumps({'model': 'm', 'messages': conversation(60)}).encode()
            SEEN.clear()
            c = http.client.HTTPConnection('127.0.0.1', self.px, timeout=20)
            try:
                # Send Transfer-Encoding: chunked request
                c.putrequest('POST', '/v1/messages')
                c.putheader('Content-Type', 'application/json')
                c.putheader('Transfer-Encoding', 'chunked')
                c.endheaders()
                mid = len(raw) // 2
                for part in (raw[:mid], raw[mid:]):
                    c.send(f'{len(part):x}\r\n'.encode() + part + b'\r\n')
                c.send(b'0\r\n\r\n')
                self.assertEqual(c.getresponse().read(), b'{"ok":true}')
                self.assertEqual(len(SEEN), 1)
                self.assertLess(len(SEEN[0]), len(raw))
                # Reuse same persistent connection for a second request
                c.request('POST', '/v1/messages', b'{"model":"m","messages":[]}', {'Content-Type': 'application/json'})
                self.assertEqual(c.getresponse().read(), b'{"ok":true}')
            finally:
                c.close()
        finally:
            os.remove(self.flag)

    def test_r32_gzip_post_rewrite_and_health_endpoint(self) -> None:
        """Gzip-encoded POST /v1/messages is transparently rewritten & re-gzipped; /_cqshadow/health works."""
        open(self.flag, 'w').close()
        try:
            raw = json.dumps({'model': 'm', 'messages': conversation(60)}).encode()
            gz_raw = gzip.compress(raw, compresslevel=6)
            SEEN.clear()
            c = http.client.HTTPConnection('127.0.0.1', self.px, timeout=20)
            try:
                c.request('GET', '/_cqshadow/health')
                err_before = json.loads(c.getresponse().read())['errors_total']
                c.request('POST', '/v1/messages', gz_raw, {'Content-Type': 'application/json', 'Content-Encoding': 'gzip'})
                self.assertEqual(c.getresponse().read(), b'{"ok":true}')
                self.assertEqual(len(SEEN), 1)
                self.assertLess(len(SEEN[0]), len(gz_raw), 're-gzipped rewritten body should be smaller on wire')
                dec = json.loads(gzip.decompress(SEEN[0]))
                self.assertEqual(len(dec['messages']), 121)
                self.assertLess(len(gzip.decompress(SEEN[0])), len(raw))

                c.request('GET', '/_cqshadow/health')
                hr = c.getresponse()
                self.assertEqual(hr.status, 200)
                hdata = json.loads(hr.read())
                self.assertTrue(hdata['active_on'])
                self.assertGreaterEqual(hdata['gzip_requests'], 1)
                self.assertEqual(hdata['errors_total'], err_before)
                self.assertGreater(hdata['bytes_saved_total'], 0)
            finally:
                c.close()
        finally:
            os.remove(self.flag)

    def test_wire_multi_session_wire_bucket_and_ttl_memory_reclamation(self) -> None:
        """Concurrent sessions sharing raw[:256] hit wire_splice & expired wire caches are reclaimed."""
        active._sessions.clear()
        active._wire_index.clear()
        shared_sys = [{'type': 'text', 'text': 'Shared system prompt ' * 25, 'cache_control': {'type': 'ephemeral'}}]

        def _make_raw(sid: int, turns: int) -> bytes:
            msgs = [{'role': 'user', 'content': f'session-{sid} start'}]
            for t in range(1, turns):
                out = '\n'.join(f'sid={sid} turn={t} row={i} status=ok val={i}' for i in range(120))
                msgs.append({'role': 'assistant', 'content': [{'type': 'tool_use', 'id': f'u_{sid}_{t}', 'name': 'Bash', 'input': {}}]})
                msgs.append({'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': f'u_{sid}_{t}', 'content': out}]})
            return json.dumps({'model': 'claude-sonnet-4-6', 'system': shared_sys, 'messages': msgs}, separators=(',', ':')).encode()

        blobs_dir = os.path.join(self.tmp, 'grpo_blobs')
        now = 1_700_000_000.0
        for s in range(4):
            active.rewrite_body(_make_raw(s, 26), blobs_dir, now_s=now)
        # All 4 concurrent sessions share identical raw[:256] and must hit delta_tail_splice on interleaved warm turns
        for r in (27, 28):
            now += 5.0
            for s in range(4):
                _, st = active.rewrite_body(_make_raw(s, r), blobs_dir, now_s=now)
                self.assertEqual(st.get('wire_splice'), 1, f'session {s} round {r} missed wire_splice')
                self.assertEqual(st.get('delta_tail_splice'), 1, f'session {s} round {r} missed delta_tail_splice')

        # 2 hours later, a new session triggers TTL pruning of expired heavy wire caches
        active.rewrite_body(_make_raw(99, 26), blobs_dir, now_s=now + 7200.0)
        stats = active.cache_stats()
        self.assertEqual(stats['wire_sessions'], 1, f'expired wire caches should be reclaimed: {stats}')

    def test_wire_envelope_invariant_wire_splice_and_tamper_rejection(self) -> None:
        """Dynamic system/metadata/max_tokens shifts hit delta_tail_splice; 1B prefix tamper is rejected."""
        active._sessions.clear()
        active._wire_index.clear()
        blobs_dir = os.path.join(self.tmp, 'env_blobs')
        msgs = [{'role': 'user', 'content': 'envelope invariant start'}]
        for t in range(1, 28):
            out = '\n'.join(f'env turn={t} row={i} status=ok val={i}' for i in range(110))
            msgs.append({'role': 'assistant', 'content': [{'type': 'tool_use', 'id': f'e_{t}', 'name': 'Bash', 'input': {}}]})
            msgs.append({'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': f'e_{t}', 'content': out}]})
        body = {
            'model': 'claude-sonnet-4-6',
            'max_tokens': 4096,
            'system': [{'type': 'text', 'text': 'Sys v0 ' + ('A' * 600), 'cache_control': {'type': 'ephemeral'}}],
            'messages': msgs,
            'metadata': {'user_id': 'env_u1', 'turn': 0},
        }
        now = 1_710_000_000.0
        active.rewrite_body(json.dumps(body, separators=(',', ':')).encode(), blobs_dir, now_s=now)

        # Shift system prompt, max_tokens, and metadata on every warm turn
        for k in range(1, 5):
            now += 5.0
            body['system'][0]['text'] = f'Sys v{k} ' + ('B' * (600 + k * 37))
            body['max_tokens'] = 4096 + k * 128
            body['metadata'] = {'user_id': 'env_u1', 'turn': k, 'trace': f'tr_{k}'}
            body['messages'].append({'role': 'assistant', 'content': [{'type': 'text', 'text': f'ack {k}'}]})
            body['messages'].append({'role': 'user', 'content': [{'type': 'text', 'text': f'next {k}'}]})
            out_b, st = active.rewrite_body(json.dumps(body, separators=(',', ':')).encode(), blobs_dir, now_s=now)
            self.assertEqual(st.get('wire_splice'), 1, f'turn {k} missed wire_splice under envelope shift')
            self.assertEqual(st.get('delta_tail_splice'), 1, f'turn {k} missed delta_tail_splice under envelope shift')
            dec = json.loads(out_b)
            self.assertEqual(dec['max_tokens'], body['max_tokens'])
            self.assertEqual(dec['system'][0]['text'], body['system'][0]['text'])
            self.assertEqual(dec['metadata'], body['metadata'])

        # 1-byte tamper inside prefix messages[0..w-1] MUST be rejected by SHA-256 auth (no stale splice)
        tampered = json.loads(json.dumps(body))
        tampered['messages'][3]['content'] = [{'type': 'text', 'text': 'TAMPERED_PREFIX_MSG'}]
        tampered['messages'].append({'role': 'assistant', 'content': [{'type': 'text', 'text': 'after tamper'}]})
        out_t, st_t = active.rewrite_body(json.dumps(tampered, separators=(',', ':')).encode(), blobs_dir, now_s=now + 5.0)
        self.assertIsNone(st_t.get('wire_splice'), '1-byte prefix tamper must reject wire_splice')
        self.assertEqual(json.loads(out_t)['messages'][3]['content'][0]['text'], 'TAMPERED_PREFIX_MSG')

    def test_wire_rolling_cache_control_hits_stage2_delta_splice(self) -> None:
        """Rolling cache_control moves on recent user msgs still hit Stage-2 delta_tail_splice with shared chunks."""
        active._sessions.clear()
        active._wire_index.clear()
        blobs_dir = os.path.join(self.tmp, 'rcc_blobs')
        msgs = [{'role': 'user', 'content': [{'type': 'text', 'text': 'rolling cc start'}]}]
        for t in range(1, 30):
            out = '\n'.join(f'rcc turn={t} row={i} status=ok val={i}' for i in range(110))
            msgs.append({'role': 'assistant', 'content': [{'type': 'tool_use', 'id': f'r_{t}', 'name': 'Bash', 'input': {}}]})
            msgs.append({'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': f'r_{t}', 'content': out}]})
        body = {'model': 'claude-sonnet-4-6', 'system': [{'type': 'text', 'text': 'S' * 400}], 'messages': msgs}

        def _move_cc(ms: list[dict]) -> None:
            for m in ms:
                if isinstance(m.get('content'), list):
                    for b in m['content']:
                        if isinstance(b, dict):
                            b.pop('cache_control', None)
            for m in reversed(ms):
                if m.get('role') == 'user' and isinstance(m.get('content'), list) and m['content']:
                    m['content'][-1]['cache_control'] = {'type': 'ephemeral'}
                    break

        _move_cc(body['messages'])
        now = 1_720_000_000.0
        raw0 = json.dumps(body, separators=(',', ':')).encode()
        active.rewrite_body(raw0, blobs_dir, now_s=now)

        for k in range(1, 6):
            now += 5.0
            body['messages'].append({'role': 'assistant', 'content': [{'type': 'text', 'text': f'reply {k}'}]})
            body['messages'].append({'role': 'user', 'content': [{'type': 'text', 'text': f'prompt {k}'}]})
            _move_cc(body['messages'])
            raw_k = json.dumps(body, separators=(',', ':')).encode()
            out_k, st_k = active.rewrite_body(raw_k, blobs_dir, now_s=now)
            self.assertEqual(st_k.get('wire_splice'), 1, f'rolling cc turn {k} missed wire_splice')
            self.assertEqual(st_k.get('delta_tail_splice'), 1, f'rolling cc turn {k} missed delta_tail_splice')
            dec = json.loads(out_k)
            self.assertEqual(len(dec['messages']), len(body['messages']))
            self.assertEqual(dec['messages'][-1]['content'][-1].get('cache_control'), {'type': 'ephemeral'})
            self.assertNotIn('cache_control', dec['messages'][-3]['content'][-1])

        stats = active.cache_stats()
        self.assertLess(stats['wire_cache_bytes'], len(raw0) * 2, f'shared chunks should bound wire_cache_bytes: {stats}')

    def test_wire_noop_warm_hold_zero_serialization_wire_splice(self) -> None:
        """Unchanged warm_hold sessions hit zero-serialization wire_splice and return exact bytes."""
        active._sessions.clear()
        active._wire_index.clear()
        blobs_dir = os.path.join(self.tmp, 'noop_blobs')
        msgs = [{'role': 'user', 'content': f'short msg {i}'} for i in range(55)]
        body = {'model': 'claude-sonnet-4-6', 'messages': msgs}
        now = 1_730_000_000.0
        raw0 = json.dumps(body, separators=(',', ':')).encode()
        out0, st0 = active.rewrite_body(raw0, blobs_dir, now_s=now)
        self.assertEqual(out0, raw0)
        self.assertEqual(st0['compressed'], 0)
        for k in range(1, 4):
            now += 5.0
            body['messages'].append({'role': 'user', 'content': f'short followup {k}'})
            raw_k = json.dumps(body, separators=(',', ':')).encode()
            out_k, st_k = active.rewrite_body(raw_k, blobs_dir, now_s=now)
            self.assertEqual(out_k, raw_k)
            self.assertEqual(st_k.get('wire_splice'), 1)
            self.assertEqual(st_k.get('delta_tail_splice'), 1)

    def test_wire_concurrent_multi_thread_rewrite_safety(self) -> None:
        """Concurrent threads across overlapping sessions produce valid JSON with zero race errors."""
        active._sessions.clear()
        active._wire_index.clear()
        blobs_dir = os.path.join(self.tmp, 'mt_blobs')
        errors: list[BaseException] = []

        def _worker(tid: int) -> None:
            try:
                msgs = [{'role': 'user', 'content': f'mt-session-{tid % 3}'}]
                for t in range(1, 26):
                    out = '\n'.join(f'tid={tid % 3} t={t} line={i} ok=1' for i in range(95))
                    msgs.append({'role': 'assistant', 'content': [{'type': 'tool_use', 'id': f'm_{tid}_{t}', 'name': 'Bash', 'input': {}}]})
                    msgs.append({'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': f'm_{tid}_{t}', 'content': out}]})
                body = {'model': 'claude-sonnet-4-6', 'messages': msgs}
                now = 1_740_000_000.0 + tid
                for step in range(4):
                    body['messages'].append({'role': 'assistant', 'content': [{'type': 'text', 'text': f's{step}'}]})
                    body['messages'].append({'role': 'user', 'content': [{'type': 'text', 'text': f'u{step}'}]})
                    raw = json.dumps(body, separators=(',', ':')).encode()
                    res, _ = active.rewrite_body(raw, blobs_dir, now_s=now + step * 2.0)
                    dec = json.loads(res)
                    self.assertEqual(len(dec['messages']), len(body['messages']))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=30.0)
        self.assertEqual(errors, [], f'concurrent rewrite_body errors: {errors}')

    def test_optin_prose_compaction_preserves_signed_thinking_and_wire_splice(self) -> None:
        """Cache-economics-gated prose lever compacts stale assistant text, NEVER signed thinking, and keeps wire_splice."""
        active._sessions.clear()
        active._wire_index.clear()
        active._tool_sessions.clear()
        blobs_dir = os.path.join(self.tmp, 'prose_blobs')
        filler = (
            'Let me carefully review the surrounding architecture before making any edits. '
            'I am checking all the pieces to make sure everything stays consistent across the module. '
        ) * 8
        msgs: list[dict] = [{'role': 'user', 'content': [{'type': 'text', 'text': 'prose session start'}]}]
        for t in range(1, 28):
            prose = f'Step {t}:\n{filler}\nKey path: cqshadow/mod_{t}.py symbol run_step_{t}\nCONSTRAINT_KEEP_{t}\n{filler}'
            msgs.append({
                'role': 'assistant',
                'content': [
                    {'type': 'thinking', 'thinking': f'Internal chain of thought {t}. ' * 25, 'signature': f'sig_hmac_{t}'},
                    {'type': 'text', 'text': prose},
                    {'type': 'tool_use', 'id': f'p_{t}', 'name': 'Bash', 'input': {'command': f'echo {t}'}},
                ],
            })
            msgs.append({'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': f'p_{t}', 'content': f'ok {t}'}]})
        body = {'model': 'claude-sonnet-4-6', 'messages': msgs}
        raw0 = json.dumps(body, separators=(',', ':')).encode()
        now = 1_750_000_000.0

        # Default OFF: untouched assistant prose
        out_off, st_off = active.rewrite_body(raw0, blobs_dir, now_s=now)
        self.assertEqual(out_off, raw0)
        self.assertNotIn('prose_compressed', st_off)

        # Opt-in ON: compacts stale assistant text in [0..w), preserves ALL signed thinking & tool_use & recent msgs
        active._sessions.clear()
        active._wire_index.clear()
        out_on, st_on = active.rewrite_body(raw0, blobs_dir, now_s=now, enable_prose=True)
        self.assertEqual(st_on['gov_mode'], 'cold_init')
        self.assertGreater(st_on.get('prose_compressed', 0), 0)
        self.assertLess(len(out_on), len(raw0))
        dec = json.loads(out_on)
        w = st_on['w']
        for idx, (orig_m, new_m) in enumerate(zip(msgs, dec['messages'])):
            if idx >= w:
                self.assertEqual(new_m, orig_m, f'recency msg {idx} >= w={w} was mutated')
            if orig_m['role'] == 'assistant':
                # Signed thinking & tool_use MUST be 100% byte-identical!
                self.assertEqual(new_m['content'][0], orig_m['content'][0], f'signed thinking mutated at {idx}')
                self.assertEqual(new_m['content'][2], orig_m['content'][2], f'tool_use mutated at {idx}')
                if idx < w:
                    self.assertIn(f'CONSTRAINT_KEEP_{(idx + 1) // 2}', new_m['content'][1]['text'])

        # Warm follow-up with enable_prose=True MUST still hit wire_splice + delta_tail_splice!
        body['messages'].append({'role': 'assistant', 'content': [{'type': 'text', 'text': 'recent short reply'}]})
        body['messages'].append({'role': 'user', 'content': [{'type': 'text', 'text': 'next prompt'}]})
        raw1 = json.dumps(body, separators=(',', ':')).encode()
        out1, st1 = active.rewrite_body(raw1, blobs_dir, now_s=now + 10.0, enable_prose=True)
        self.assertEqual(st1.get('wire_splice'), 1)
        self.assertEqual(st1.get('delta_tail_splice'), 1)
        self.assertEqual(len(json.loads(out1)['messages']), len(body['messages']))

    def test_optin_tools_cold_prune_warm_freeze_and_monotonic_append(self) -> None:
        """Cache-economics-gated tools lever prunes cold, holds frozen warm, appends monotonically on topic shift."""
        active._sessions.clear()
        active._wire_index.clear()
        active._tool_sessions.clear()
        blobs_dir = os.path.join(self.tmp, 'tools_blobs')
        tools = [
            {'name': 'Bash', 'description': 'Run shell commands', 'input_schema': {'type': 'object'}},
            {'name': 'Read', 'description': 'Read file contents', 'input_schema': {'type': 'object'}},
        ]
        domains = [
            ('postgres', 'sql database query migration table index'),
            ('browser', 'playwright browser tab click screenshot dom html'),
            ('stripe', 'stripe payment checkout webhook invoice refund'),
            ('redis', 'redis cache key ttl stream memory pipeline'),
            ('docker', 'docker container image build compose volume'),
        ]
        for k in range(30):
            dom, kw = domains[k % len(domains)]
            tools.append({
                'name': f'mcp__{dom}__op_{k}',
                'description': f'{dom} operation {k} for {kw}. ' * 6,
                'input_schema': {'type': 'object', 'properties': {'q': {'type': 'string'}}},
            })

        # Short session (<= KEEP) with enable_tools=True
        body = {
            'model': 'claude-sonnet-4-6',
            'tools': tools,
            'messages': [{'role': 'user', 'content': 'Run postgres sql database migration query'}],
        }
        now = 1_760_000_000.0
        raw0 = json.dumps(body, separators=(',', ':')).encode()

        # Default OFF: skipped short, tools untouched
        out_off, st_off = active.rewrite_body(raw0, blobs_dir, now_s=now)
        self.assertEqual(out_off, raw0)
        self.assertEqual(st_off.get('skipped'), 'short')

        # Turn 0 (cold): prunes catalog while pinning Bash, Read, and matching postgres tools
        out0, st0 = active.rewrite_body(raw0, blobs_dir, now_s=now, enable_tools=True)
        self.assertEqual(st0.get('tools_mode'), 'cold_prune')
        dec0 = json.loads(out0)
        names0 = [t['name'] for t in dec0['tools']]
        self.assertLess(len(names0), len(tools))
        self.assertIn('Bash', names0)
        self.assertIn('Read', names0)

        # Turn 1 (warm, same topic): strictly frozen tool list (zero cache break!)
        body['messages'].append({'role': 'assistant', 'content': [{'type': 'text', 'text': 'Checked postgres.'}]})
        body['messages'].append({'role': 'user', 'content': 'Check postgres sql table index again'})
        raw1 = json.dumps(body, separators=(',', ':')).encode()
        out1, st1 = active.rewrite_body(raw1, blobs_dir, now_s=now + 15.0, enable_tools=True)
        self.assertEqual(st1.get('tools_mode'), 'warm_frozen')
        self.assertEqual([t['name'] for t in json.loads(out1)['tools']], names0)

        # Turn 2 (warm, new topic): monotonic append ONLY — prior tools never dropped!
        body['messages'].append({'role': 'assistant', 'content': [{'type': 'text', 'text': 'Done.'}]})
        body['messages'].append({'role': 'user', 'content': 'Now open playwright browser tab and capture screenshot html via mcp__browser__op_1'})
        raw2 = json.dumps(body, separators=(',', ':')).encode()
        out2, st2 = active.rewrite_body(raw2, blobs_dir, now_s=now + 30.0, enable_tools=True)
        names2 = [t['name'] for t in json.loads(out2)['tools']]
        self.assertEqual(st2.get('tools_mode'), 'warm_append')
        self.assertEqual(names2[:len(names0)], names0)
        self.assertIn('mcp__browser__op_1', names2)

        # Turn 3 (cold after >5m TTL): re-prunes freely for current topic
        out3, st3 = active.rewrite_body(raw2, blobs_dir, now_s=now + 400.0, enable_tools=True)
        self.assertEqual(st3.get('tools_mode'), 'cold_prune')
        self.assertIn('mcp__browser__op_1', [t['name'] for t in json.loads(out3)['tools']])

    def test_econ_replay_cache_model_penalizes_warm_tool_mutation(self) -> None:
        """AnthropicCacheModel bills 0.10x on frozen prefix and 1.25x full rewrite on warm tool change."""
        from cqshadow.econ_replay import AnthropicCacheModel
        m = AnthropicCacheModel()
        base_tools = [{'name': f't{i}', 'description': 'x' * 400} for i in range(10)]
        b0 = {
            'tools': base_tools,
            'system': 'sys ' * 200,
            'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'hi ' * 400, 'cache_control': {'type': 'ephemeral'}}]}],
        }
        r0 = m.bill_turn(b0, 1000.0)
        self.assertFalse(r0.warm_cache_break)
        self.assertEqual(r0.read_tok, 0.0)

        # Warm turn with IDENTICAL tools -> 0 breaks, high cache_read
        b1 = {
            'tools': base_tools,
            'system': 'sys ' * 200,
            'messages': [
                {'role': 'user', 'content': [{'type': 'text', 'text': 'hi ' * 400}]},
                {'role': 'assistant', 'content': [{'type': 'text', 'text': 'ok'}]},
                {'role': 'user', 'content': [{'type': 'text', 'text': 'next', 'cache_control': {'type': 'ephemeral'}}]},
            ],
        }
        r1 = m.bill_turn(b1, 1015.0)
        self.assertFalse(r1.warm_cache_break)
        self.assertGreater(r1.read_tok, 1000.0)

        # Warm turn with CHANGED tools -> cache break, read_tok == 0, entire prefix rewritten at 1.25x!
        b2 = dict(b1, tools=base_tools[:-1])
        r2 = m.bill_turn(b2, 1030.0)
        self.assertTrue(r2.warm_cache_break)
        self.assertEqual(r2.read_tok, 0.0)
        self.assertGreater(r2.billed_tok, r1.billed_tok * 3.0)


if __name__ == '__main__':
    unittest.main()
