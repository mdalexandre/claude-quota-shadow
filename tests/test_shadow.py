"""Selftest: the shadow proxy forwards requests and streamed responses byte for byte and logs sizes only."""
from __future__ import annotations

import gzip
import hashlib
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
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SECRET = 'TOPSECRET-CONTENT-MUST-NOT-BE-LOGGED'
SSE = [b'event: message_start\ndata: {"a":1}\n\n', b'event: content_block_delta\ndata: {"b":"\xc3\xa9"}\n\n',
       b'event: message_stop\ndata: {}\n\n']
SEEN: list[tuple[str, bytes, dict[str, str]]] = []


class Upstream(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a: object) -> None:
        _ = a
        return None

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
        SEEN.append((self.path, body, dict(self.headers.items())))
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()
        for part in SSE:
            self.wfile.write(f'{len(part):x}\r\n'.encode() + part + b'\r\n')
            self.wfile.flush()
            time.sleep(0.05)
        self.wfile.write(b'0\r\n\r\n')

    def do_GET(self) -> None:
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


class ShadowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.up_port, cls.px_port = free_port(), free_port()
        cls.srv = ThreadingHTTPServer(('127.0.0.1', cls.up_port), Upstream)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.tmp = tempfile.mkdtemp()
        cls.log = os.path.join(cls.tmp, 'shadow.jsonl')
        cls.proc = subprocess.Popen([sys.executable, '-m', 'cqshadow.proxy', '--port', str(cls.px_port),
                                     '--upstream', f'http://127.0.0.1:{cls.up_port}', '--log', cls.log,
                                     '--active-flag', os.path.join(cls.tmp, 'active.on'),
                                     '--blobs', os.path.join(cls.tmp, 'blobs'),
                                     '--active-log', os.path.join(cls.tmp, 'active.jsonl')], cwd=ROOT,
                                    start_new_session=True)
        for _ in range(50):
            try:
                socket.create_connection(('127.0.0.1', cls.px_port), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls) -> None:
        import signal
        os.killpg(cls.proc.pid, signal.SIGTERM)  # the proxy and its analysis worker
        cls.proc.wait(timeout=10)
        cls.srv.shutdown()
        cls.srv.server_close()

    def post(self, body: bytes, path: str = '/v1/messages?beta=true',
             extra_headers: dict[str, str] | None = None) -> tuple[int, bytes, list[float]]:
        c = http.client.HTTPConnection('127.0.0.1', self.px_port, timeout=10)
        try:
            hdrs = {'Content-Type': 'application/json', 'x-api-key': 'k', 'anthropic-beta': 'b1'}
            if extra_headers:
                hdrs.update(extra_headers)
            c.request('POST', path, body, hdrs)
            r = c.getresponse()
            got, times = b'', []
            while True:
                d = r.read1(65536)
                if not d:
                    break
                got += d
                times.append(time.monotonic())
            return r.status, got, times
        finally:
            c.close()

    def body(self) -> bytes:
        big = '\n'.join(f'line {i} ok' for i in range(400)) + '\nTraceback (most recent call last):\n  File "a.py", line 3\nValueError: bad'
        return json.dumps({'model': 'claude-sonnet-4-6', 'max_tokens': 10, 'stream': True,
                           'tools': [{'name': f'mcp__srv{i}__tool{i}', 'description': f'does thing {i}',
                                      'input_schema': {'type': 'object'}} for i in range(40)],
                           'messages': [{'role': 'user', 'content': SECRET + ' fix the failing test in a.py'},
                                        {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 't1', 'name': 'Bash', 'input': {}}]},
                                        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't1', 'content': big}]}]},
                          ensure_ascii=False).encode()

    def test_1_request_and_stream_identical(self) -> None:
        SEEN.clear()
        raw = self.body()
        status, got, times = self.post(raw)
        self.assertEqual(status, 200)
        self.assertEqual(got, b''.join(SSE))
        self.assertGreaterEqual(len(times), 2, 'response must stream, not arrive in one block')
        path, seen, headers = SEEN[0]
        self.assertEqual(path, '/v1/messages?beta=true')
        self.assertEqual(hashlib.sha256(seen).hexdigest(), hashlib.sha256(raw).hexdigest())
        self.assertEqual(headers.get('x-api-key'), 'k')
        self.assertEqual(headers.get('anthropic-beta'), 'b1')

    def test_2_log_has_levers_and_no_content(self) -> None:
        for _ in range(100):
            if os.path.exists(self.log) and os.path.getsize(self.log):
                break
            time.sleep(0.1)
        with open(self.log, encoding='utf-8') as fh:
            text = fh.read()
        self.assertNotIn(SECRET, text)
        rec = json.loads(text.splitlines()[0])
        for lever in ('output_compressor', 'context_compactor', 'tool_subspace'):
            self.assertIn(lever, rec['levers'])
            self.assertNotIn('error', rec['levers'][lever], rec['levers'][lever])
        self.assertGreater(rec['levers']['output_compressor']['before_chars'], 0)

    def test_3_garbage_body_still_forwarded(self) -> None:
        SEEN.clear()
        status, got, _ = self.post(b'{not json')
        self.assertEqual(status, 200)
        self.assertEqual(SEEN[0][1], b'{not json')
        self.assertEqual(got, b''.join(SSE))

    def test_4_get_passthrough(self) -> None:
        c = http.client.HTTPConnection('127.0.0.1', self.px_port, timeout=5)
        try:
            c.request('GET', '/v1/models')
            r = c.getresponse()
            self.assertEqual((r.status, r.read()), (200, b'{"ok":true}'))
        finally:
            c.close()

    def test_5_gzip_post_shadow_analysis_clean(self) -> None:
        """Gzip POST /v1/messages is transparently decompressed in shadow worker with zero errors."""
        SEEN.clear()
        before_lines = 0
        if os.path.exists(self.log):
            with open(self.log, encoding='utf-8') as fh:
                before_lines = len(fh.read().splitlines())
        gz = gzip.compress(self.body(), compresslevel=6)
        status, got, _ = self.post(gz, extra_headers={'Content-Encoding': 'gzip'})
        self.assertEqual(status, 200)
        self.assertEqual(got, b''.join(SSE))
        rec = None
        for _ in range(100):
            if os.path.exists(self.log):
                with open(self.log, encoding='utf-8') as fh:
                    lines = fh.read().splitlines()
                if len(lines) > before_lines:
                    rec = json.loads(lines[-1])
                    break
            time.sleep(0.05)
        self.assertIsNotNone(rec, 'expected shadow worker to append record for gzip POST')
        assert rec is not None
        self.assertNotIn('error', rec, f'gzip POST caused shadow worker error: {rec}')
        self.assertGreater(rec['levers']['output_compressor']['before_chars'], 0)

    def test_https_upstream_pool_uses_tls_and_port_443(self) -> None:
        from cqshadow import proxy as cq_proxy
        pool_tls = cq_proxy._UpstreamPool('api.anthropic.com', 443, scheme='https')
        conn_tls, reused_tls = pool_tls.acquire()
        try:
            self.assertFalse(reused_tls)
            self.assertIsInstance(conn_tls, cq_proxy._FastHTTPSConnection)
            self.assertEqual(conn_tls.port, 443)
        finally:
            conn_tls.close()
        pool_http = cq_proxy._UpstreamPool('127.0.0.1', 18080, scheme='http')
        conn_http, reused_http = pool_http.acquire()
        try:
            self.assertFalse(reused_http)
            self.assertIsInstance(conn_http, cq_proxy._FastHTTPConnection)
            self.assertEqual(conn_http.port, 18080)
        finally:
            conn_http.close()

    def test_connect_ipv4_first_connects_loopback(self) -> None:
        from cqshadow import proxy as cq_proxy
        sock = cq_proxy._connect_ipv4_first('127.0.0.1', self.px_port, io_timeout=30.0, connect_timeout=2.0)
        try:
            self.assertEqual(sock.family, socket.AF_INET)
            self.assertEqual(sock.gettimeout(), 30.0)
        finally:
            sock.close()

    def test_worker_timeout_recovers_and_keeps_logging(self) -> None:
        import multiprocessing as mp
        from cqshadow import analyze as cq_analyze
        from cqshadow import proxy as cq_proxy

        tmp_log = os.path.join(self.tmp, 'timeout_shadow.jsonl')
        q: mp.Queue[bytes | None] = mp.Queue(maxsize=4)
        orig_analyze = cq_analyze.analyze

        def _flaky_analyze(raw: bytes) -> dict[str, object]:
            if b'SLOW_SPIN' in raw:
                time.sleep(5.0)
            return {'ok': True, 'len': len(raw)}

        old_env = os.environ.get('CQ_SHADOW_ANALYZE_TIMEOUT_S')
        os.environ['CQ_SHADOW_ANALYZE_TIMEOUT_S'] = '1'
        cq_analyze.analyze = _flaky_analyze  # type: ignore[assignment]
        try:
            q.put(b'{"payload":"SLOW_SPIN"}')
            q.put(b'{"payload":"FAST_NEXT"}')
            q.put(None)
            t0 = time.monotonic()
            cq_proxy.worker(q, tmp_log)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 3.0)
        finally:
            cq_analyze.analyze = orig_analyze
            if old_env is None:
                os.environ.pop('CQ_SHADOW_ANALYZE_TIMEOUT_S', None)
            else:
                os.environ['CQ_SHADOW_ANALYZE_TIMEOUT_S'] = old_env

        with open(tmp_log, encoding='utf-8') as f:
            recs = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(recs), 2)
        self.assertIn('analyze_timeout', str(recs[0].get('error', '')))
        self.assertTrue(recs[1].get('ok'))

    def test_quickack_avoids_40ms_delayed_ack_and_health_reports_cache_stats(self) -> None:
        """TCP_QUICKACK avoids 40ms Nagle+Delayed-ACK stalls on chunked non-NODELAY upstreams."""
        c = http.client.HTTPConnection('127.0.0.1', self.px_port, timeout=5)
        try:
            c.request('GET', '/_cqshadow/health')
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            h = json.loads(r.read())
            for k in ('sessions_count', 'wire_sessions', 'wire_cache_bytes', 'wire_miss'):
                self.assertIn(k, h)
        finally:
            c.close()

        # Verify chunked response without intentional sleep finishes well below 40ms delayed-ACK floor
        class _FastChunked(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            def log_message(self, *a: object) -> None:
                return None
            def do_GET(self) -> None:
                p = b'{"ok":true}'
                self.send_response(200)
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                self.wfile.write(f'{len(p):x}\r\n'.encode() + p + b'\r\n')
                self.wfile.flush()
                self.wfile.write(b'0\r\n\r\n')
                self.wfile.flush()

        up_p, px_p = free_port(), free_port()
        srv = ThreadingHTTPServer(('127.0.0.1', up_p), _FastChunked)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        from cqshadow import proxy as cq_proxy
        import queue as _q
        px_srv = cq_proxy.ProxyServer(('127.0.0.1', px_p), cq_proxy.make_handler(f'http://127.0.0.1:{up_p}', _q.Queue(4)))
        threading.Thread(target=px_srv.serve_forever, daemon=True).start()
        try:
            times = []
            for _ in range(10):
                cc = http.client.HTTPConnection('127.0.0.1', px_p, timeout=5)
                t0 = time.perf_counter()
                cc.request('GET', '/v1/models')
                resp = cc.getresponse()
                body = resp.read()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                cc.close()
                self.assertEqual((resp.status, body), (200, b'{"ok":true}'))
                times.append(dt_ms)
            times.sort()
            self.assertLess(times[len(times) // 2], 15.0, f'median chunked latency hit delayed-ACK: {times}')
        finally:
            px_srv.shutdown()
            px_srv.server_close()
            srv.shutdown()
            srv.server_close()

    def test_perf_incremental_analyze_parity_and_dup_invalidation(self) -> None:
        """Incremental analyze() matches fresh compact_history bit-exact, including rolling cc & dup invalidation."""
        from cqshadow import analyze as cq_analyze
        from claude_quota_frontier.context_compactor import compact_history

        cq_analyze._HIST_PREFIX_CACHE.clear()
        cq_analyze._HIST_WIRE_CACHE.clear()
        dup_payload = '\n'.join(f'2026-12-28T12:00:{i:02d}Z INFO worker=7 seq={i} status=ok' for i in range(40))
        msgs: list[dict[str, object]] = []
        for i in range(18):
            if i == 2:
                msgs.append({'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't2', 'content': dup_payload}]})
            elif i % 2 == 0:
                txt = '\n'.join(f'2026-12-28T12:{i:02d}:{j:02d}Z INFO idx={i} row={j} ok=1' for j in range(30))
                msgs.append({'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': f't{i}', 'content': txt}]})
            else:
                msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': f'Checked step {i} invariants cleanly.'}]})
        msgs[-2]['content'][-1]['cache_control'] = {'type': 'ephemeral'}  # type: ignore[index]

        tools = [{'name': f'mcp__srv{i%3}__op_{i}', 'description': f'run op {i} query', 'input_schema': {'type': 'object'}} for i in range(16)]
        body = {'model': 'claude-sonnet-4-6', 'tools': tools, 'messages': msgs, 'metadata': {'user_id': 'inc_u'}}

        # Turn 0 (cold)
        r0 = cq_analyze.analyze(json.dumps(body, separators=(',', ':')).encode())
        fresh0 = sum(len(json.dumps(m, ensure_ascii=False)) for m in compact_history(msgs))  # type: ignore[arg-type]
        self.assertEqual(r0['levers']['context_compactor']['after_chars'], fresh0)

        # Turn 1 (rolling cache_control move -> safe checkpoint hit)
        msgs[-2]['content'][-1].pop('cache_control', None)  # type: ignore[index]
        msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': 'Next step reply.'}]})
        msgs.append({'role': 'user', 'content': [{'type': 'text', 'text': 'Check query op 1', 'cache_control': {'type': 'ephemeral'}}]})
        r1 = cq_analyze.analyze(json.dumps(body, separators=(',', ':')).encode())
        fresh1 = sum(len(json.dumps(m, ensure_ascii=False)) for m in compact_history(msgs))  # type: ignore[arg-type]
        self.assertEqual(r1['levers']['context_compactor']['after_chars'], fresh1)

        # Turn 2 (duplicate of msg[2] appears in suffix -> MUST invalidate prefix cache so msg[2] becomes [dup:...])
        msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': 'Re-reading payload.'}]})
        msgs.append({'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't_dup', 'content': dup_payload}]})
        r2 = cq_analyze.analyze(json.dumps(body, separators=(',', ':')).encode())
        fresh2 = sum(len(json.dumps(m, ensure_ascii=False)) for m in compact_history(msgs))  # type: ignore[arg-type]
        self.assertEqual(r2['levers']['context_compactor']['after_chars'], fresh2)

    def test_perf_c99_detect_kind_and_anchor_mask_exact_parity(self) -> None:
        """C99 detect_kind_scan, scan_anchor_mask, and scan_compactor_lines match pure-Python fallback bit-exact."""
        from cqshadow import analyze as _cq_analyze  # ensures vendor/ is on sys.path
        _ = _cq_analyze
        from claude_quota_frontier import context_compactor as cc
        from claude_quota_frontier import output_compressor as oc

        self.assertIsNotNone(oc._FAST_SCAN_LIB, 'expected compiled _fast_scan.so to be loaded')
        samples = [
            'diff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n@@ -1,3 +1,3 @@\n-old\n+new\n',
            '=== test session starts ===\ntests/test_a.py::test_001 PASSED [ 50%]\ntests/test_a.py::test_002 PASSED [100%]\n2 passed in 0.12s\n',
            'Traceback (most recent call last):\n  File "app/main.py", line 42, in run\n    raise ValueError("boom")\nValueError: boom\n',
            '\n'.join(f'2026-12-28T12:00:{i:02d}Z INFO worker=1 errors=0 status=ok' for i in range(25)) + '\n2026-12-28T12:01:00Z ERROR worker=1 connection refused\n',
            'import os\nfrom sys import argv\ndef foo(x):\n    return x + 1\nclass Bar:\n    pass\n',
            '{\n  "ok": true,\n  "items": [\n    1,\n    2,\n    3,\n    4,\n    5\n  ]\n}\n',
            'I verified all invariants and existing tests cleanly without regressions.\nChecking timeout boundaries and socket cleanup.\nHTTP 503 Service Unavailable\n',
        ]
        saved_oc_lib = oc._FAST_SCAN_LIB
        saved_cc_lib = getattr(cc, '_FAST_SCAN_LIB', None)
        try:
            c_outputs = [oc.compress_tool_output('auto', s)['compressed_text'] for s in samples]
            c_kinds = [oc._detect_kind('auto', s.splitlines(), raw_bytes=s.encode()) for s in samples]
            msgs = [
                {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': f'p{i}', 'content': s}]}
                for i, s in enumerate(samples)
            ] + [{'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': samples[-1] * 3}, {'type': 'text', 'text': samples[-1] * 2}]}]
            c_comp = cc.compact_history(msgs)

            # Force pure-Python fallback
            oc._FAST_SCAN_LIB = None
            py_outputs = [oc.compress_tool_output('auto', s)['compressed_text'] for s in samples]
            py_kinds = [oc._detect_kind('auto', s.splitlines()) for s in samples]
            py_comp = cc.compact_history(msgs)
        finally:
            oc._FAST_SCAN_LIB = saved_oc_lib
            if saved_cc_lib is not None:
                cc._FAST_SCAN_LIB = saved_cc_lib

        self.assertEqual(c_kinds, py_kinds)
        self.assertEqual(c_outputs, py_outputs)
        self.assertEqual(c_comp, py_comp)


if __name__ == '__main__':
    unittest.main()
