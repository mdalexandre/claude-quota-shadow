"""Shadow passthrough proxy for Anthropic /v1/messages clients (active cache-priced history governance).

Claude Code -> this proxy -> upstream (configured HTTP/HTTPS upstream endpoint). Every request and response is forwarded
byte for byte, responses are streamed chunk by chunk with TCP_NODELAY, HTTP/1.1 upstream keep-alive pooling,
RFC-9112 chunked request support, and non-blocking active.jsonl telemetry. A copy of each POST /v1/messages body
goes to a separate, low priority process that runs the research levers and appends one size-only record to
state/shadow.jsonl. The analysis queue is bounded and never blocks: when full, the copy is dropped and forwarding
continues.
"""
from __future__ import annotations

from collections import deque
import argparse
import ctypes
import gzip
import http.client
import json
import multiprocessing as mp
import os
import queue
import select
import signal
import socket
import ssl
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOP = {'connection', 'keep-alive', 'proxy-connection', 'transfer-encoding', 'te', 'trailer', 'upgrade'}
HOP_AND_HOST = HOP | {'host'}

# Active mode: enabled only while the flag file exists; deleting it is the kill switch.
# Opt-in cache-economics-gated levers (prose_flag / tools_flag) default OFF until explicitly enabled.
ACTIVE = {
    'flag': os.path.join(ROOT, 'state', 'active.on'),
    'prose_flag': os.path.join(ROOT, 'state', 'active_prose.on'),
    'tools_flag': os.path.join(ROOT, 'state', 'active_tools.on'),
    'blobs': os.path.join(ROOT, 'state', 'blobs'),
    'log': os.path.join(ROOT, 'state', 'active.jsonl'),
}

_rewrite_body_fn: Any = None
_rewrite_lock = threading.Lock()


def _get_rewrite_body() -> Any:
    global _rewrite_body_fn
    fn = _rewrite_body_fn
    if fn is not None:
        return fn
    with _rewrite_lock:
        if _rewrite_body_fn is None:
            from cqshadow.active import rewrite_body
            _rewrite_body_fn = rewrite_body
        return _rewrite_body_fn


class _AsyncJsonlLogger:
    """Non-blocking persistent JSONL writer; removes strftime/json.dumps/open/write/close from request hot path."""

    def __init__(self, maxsize: int = 2048) -> None:
        self._q: queue.Queue[tuple[str, dict[str, Any], float]] = queue.Queue(maxsize=maxsize)
        self._started = False
        self._start_lock = threading.Lock()

    def _ensure_started(self) -> None:
        if self._started:
            return
        with self._start_lock:
            if not self._started:
                t = threading.Thread(target=self._run, name='cq-active-logger', daemon=True)
                t.start()
                self._started = True

    @staticmethod
    def _format_rec(rec: dict[str, Any], ts_epoch: float) -> str:
        if 'ts' not in rec:
            rec = dict(rec, ts=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(ts_epoch)))
        return json.dumps(rec) + '\n'

    def _run(self) -> None:
        cur_path: str | None = None
        fh: Any = None
        try:
            while True:
                path, rec, ts_epoch = self._q.get()
                try:
                    if path != cur_path or fh is None:
                        if fh is not None:
                            try:
                                fh.close()
                            except OSError:
                                fh = None
                        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
                        fh = open(path, 'a', encoding='utf-8')
                        cur_path = path
                    fh.write(self._format_rec(rec, ts_epoch))
                    # Drain any immediately queued records before flushing once
                    while True:
                        try:
                            npath, nrec, nts = self._q.get_nowait()
                        except queue.Empty:
                            break
                        if npath != cur_path:
                            fh.flush()
                            fh.close()
                            os.makedirs(os.path.dirname(npath) or '.', exist_ok=True)
                            fh = open(npath, 'a', encoding='utf-8')
                            cur_path = npath
                        fh.write(self._format_rec(nrec, nts))
                    fh.flush()
                except OSError:
                    if fh is not None:
                        try:
                            fh.close()
                        except OSError:
                            pass
                    fh = None
                    cur_path = None
        finally:
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass

    def emit(self, path: str, rec: dict[str, Any]) -> None:
        self._ensure_started()
        try:
            self._q.put_nowait((path, rec, time.time()))
        except queue.Full:
            return None

    def flush(self, timeout_s: float = 0.5) -> None:
        deadline = time.monotonic() + timeout_s
        while not self._q.empty() and time.monotonic() < deadline:
            time.sleep(0.005)


_active_logger = _AsyncJsonlLogger()

_STATS_LOCK = threading.Lock()
_STATS: dict[str, Any] = {
    'started_ts': time.time(),
    'requests_total': 0,
    'rewritten_total': 0,
    'wire_splices': 0,
    'gzip_requests': 0,
    'errors_total': 0,
    'bytes_in_total': 0,
    'bytes_out_total': 0,
}
_ACTIVE_MS_RING: deque[float] = deque(maxlen=128)
_UPSTREAM_MS_RING: deque[float] = deque(maxlen=128)


def _record_stat(bytes_in: int, bytes_out: int, st: dict[str, Any], was_gzip: bool, ms: float = 0.0) -> None:
    with _STATS_LOCK:
        _STATS['requests_total'] += 1
        _STATS['bytes_in_total'] += bytes_in
        _STATS['bytes_out_total'] += bytes_out
        if bytes_out < bytes_in:
            _STATS['rewritten_total'] += 1
        if st.get('wire_splice'):
            _STATS['wire_splices'] += 1
        if was_gzip:
            _STATS['gzip_requests'] += 1
        if 'error' in st:
            _STATS['errors_total'] += 1
        if ms >= 0.0:
            _ACTIVE_MS_RING.append(ms)


_TCP_QUICKACK = getattr(socket, 'TCP_QUICKACK', None)


def _set_quickack(sock: socket.socket | None) -> None:
    """Re-arm Linux TCP_QUICKACK to eliminate 40ms Nagle+Delayed-ACK stalls against non-NODELAY peers."""
    if sock is not None and _TCP_QUICKACK is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, _TCP_QUICKACK, 1)
        except OSError:
            pass


def _sock_is_stale_idle(sock: socket.socket | None) -> bool:
    """Return True if an idle pooled socket is readable (peer sent FIN/RST/unexpected data)."""
    if sock is None:
        return True
    try:
        rlist, _, _ = select.select([sock], [], [], 0.0)
        return bool(rlist)
    except (OSError, ValueError):
        return True


def _connect_ipv4_first(host: str, port: int, io_timeout: float, connect_timeout: float = 10.0) -> socket.socket:
    """Connect with IPv4 preference and bounded TCP SYN timeout, then restore io_timeout for streaming reads."""
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    # Prefer AF_INET over AF_INET6 to avoid multi-minute hangs on blackholed IPv6 routes (still supports IPv6-only).
    infos.sort(key=lambda item: 0 if item[0] == socket.AF_INET else 1)
    ct = min(io_timeout, connect_timeout) if io_timeout is not None else connect_timeout
    last_err: OSError | None = None
    for family, socktype, proto, _canon, sockaddr in infos:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(family, socktype, proto)
            sock.settimeout(ct)
            sock.connect(sockaddr)
            sock.settimeout(io_timeout)
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            _set_quickack(sock)
            return sock
        except OSError as err:
            last_err = err
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    if last_err is not None:
        raise last_err
    raise OSError(f'getaddrinfo returned no addresses for {host}:{port}')


class _FastHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 connection with IPv4-first fast connect and TCP_NODELAY enabled immediately."""

    def connect(self) -> None:
        self.sock = _connect_ipv4_first(self.host, self.port, float(self.timeout or 600.0))


class _FastHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS/1.1 connection with IPv4-first fast connect, bounded TLS handshake, and TCP_NODELAY."""

    def connect(self) -> None:
        io_timeout = float(self.timeout or 600.0)
        raw = _connect_ipv4_first(self.host, self.port, io_timeout)
        try:
            raw.settimeout(min(io_timeout, 10.0))
            server_hostname = self._tunnel_host if self._tunnel_host else self.host
            tls_sock = self._context.wrap_socket(raw, server_hostname=server_hostname)
            tls_sock.settimeout(io_timeout)
            self.sock = tls_sock
        except BaseException:
            try:
                raw.close()
            except OSError:
                pass
            raise


class _UpstreamPool:
    """Thread-safe HTTP/1.1 & HTTPS/1.1 keep-alive connection pool to upstream with idle TTL eviction."""

    def __init__(
        self,
        host: str,
        port: int,
        timeout: float = 600.0,
        max_idle: int = 16,
        idle_ttl: float = 45.0,
        scheme: str = 'http',
    ) -> None:
        self._host = host
        self._port = port
        self._timeout = timeout
        self._max_idle = max_idle
        self._idle_ttl = idle_ttl
        self._scheme = scheme.lower()
        self._ssl_ctx = ssl.create_default_context() if self._scheme == 'https' else None
        self._idle: list[tuple[float, http.client.HTTPConnection]] = []
        self._lock = threading.Lock()

    def new_connection(self) -> http.client.HTTPConnection:
        if self._scheme == 'https':
            return _FastHTTPSConnection(self._host, self._port, timeout=self._timeout, context=self._ssl_ctx)
        return _FastHTTPConnection(self._host, self._port, timeout=self._timeout)

    def acquire(self) -> tuple[http.client.HTTPConnection, bool]:
        now = time.monotonic()
        stale: list[http.client.HTTPConnection] = []
        chosen: http.client.HTTPConnection | None = None
        with self._lock:
            while self._idle:
                ts, conn = self._idle.pop()
                if now - ts <= self._idle_ttl and conn.sock is not None and not _sock_is_stale_idle(conn.sock):
                    chosen = conn
                    break
                stale.append(conn)
        for s in stale:
            try:
                s.close()
            except OSError:
                pass
        if chosen is not None:
            _set_quickack(chosen.sock)
            return chosen, True
        return self.new_connection(), False

    def release(self, conn: http.client.HTTPConnection) -> None:
        if conn.sock is None:
            return
        evicted: http.client.HTTPConnection | None = None
        with self._lock:
            if len(self._idle) >= self._max_idle:
                _, evicted = self._idle.pop(0)
            self._idle.append((time.monotonic(), conn))
        if evicted is not None:
            try:
                evicted.close()
            except OSError:
                pass

    def discard(self, conn: http.client.HTTPConnection) -> None:
        try:
            conn.close()
        except OSError:
            pass


def active_on() -> bool:
    return os.path.exists(ACTIVE['flag'])


def active_prose_on() -> bool:
    return os.environ.get('CQ_ACTIVE_PROSE', '0') == '1' or os.path.exists(ACTIVE['prose_flag'])


def active_tools_on() -> bool:
    return os.environ.get('CQ_ACTIVE_TOOLS', '0') == '1' or os.path.exists(ACTIVE['tools_flag'])


def active_rewrite(body: bytes, headers: list[tuple[str, str]]) -> tuple[bytes, list[tuple[str, str]]]:
    """Rewrite old tool output (including gzip-encoded POST bodies); any failure forwards original bytes unchanged."""
    t0 = time.perf_counter()
    ce = next((v.lower() for k, v in headers if k.lower() == 'content-encoding'), '')
    was_gzip = ('gzip' in ce) or (len(body) >= 2 and body[:2] == b'\x1f\x8b')
    plain = body
    if was_gzip:
        try:
            plain = gzip.decompress(body)
        except OSError:
            was_gzip = False
            plain = body
    try:
        rewrite_body = _get_rewrite_body()
        new_plain, st = rewrite_body(
            plain,
            ACTIVE['blobs'],
            enable_prose=active_prose_on(),
            enable_tools=active_tools_on(),
        )
    except Exception as err:  # noqa: BLE001  never let a lever break a request
        new_plain, st = plain, {'error': f'{type(err).__name__}: {str(err)[:120]}'}
    if new_plain is plain:
        new = body
    elif was_gzip:
        gz_new = gzip.compress(new_plain, compresslevel=1)
        new = gz_new if len(gz_new) < len(body) else body
    else:
        new = new_plain
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    _record_stat(len(plain), len(new_plain), st, was_gzip, elapsed_ms)
    rec = dict(st, bytes_in=len(body), bytes_out=len(new), ms=elapsed_ms)
    if was_gzip:
        rec['gzip'] = 1
    _active_logger.emit(ACTIVE['log'], rec)
    if new is body:
        return body, headers
    has_cl = False
    out_headers: list[tuple[str, str]] = []
    for k, v in headers:
        if k.lower() == 'content-length':
            out_headers.append((k, str(len(new))))
            has_cl = True
        else:
            out_headers.append((k, v))
    if not has_cl:
        out_headers.append(('Content-Length', str(len(new))))
    return new, out_headers


def _read_chunked(rfile: Any) -> bytes:
    """Read an RFC-9112 Transfer-Encoding: chunked request body."""
    chunks: list[bytes] = []
    while True:
        line = rfile.readline(65536)
        if not line:
            break
        size_str = line.split(b';', 1)[0].strip()
        if not size_str:
            continue
        size = int(size_str, 16)
        if size == 0:
            while True:
                trailer = rfile.readline(65536)
                if not trailer or trailer in (b'\r\n', b'\n'):
                    break
            break
        data = rfile.read(size)
        chunks.append(data)
        _ = rfile.readline(4)  # trailing CRLF
    return b''.join(chunks)


class _AnalyzeTimeout(Exception):
    """Raised by SIGALRM when a pathological payload stalls shadow analysis."""


def _arm_worker_pdeathsig() -> None:
    if sys.platform != 'linux':
        return
    try:
        libc = ctypes.CDLL('libc.so.6', use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        libc.prctl(1, int(signal.SIGTERM), 0, 0, 0)  # PR_SET_PDEATHSIG
    except OSError:
        pass


def worker(q: Any, log_path: str) -> None:
    _arm_worker_pdeathsig()
    try:
        os.nice(19)
    except OSError:
        pass
    timeout_s = max(1, int(os.environ.get('CQ_SHADOW_ANALYZE_TIMEOUT_S', '15')))

    def _on_alarm(_signum: int, _frame: Any) -> None:
        raise _AnalyzeTimeout(f'analyze exceeded {timeout_s}s')

    if hasattr(signal, 'SIGALRM'):
        signal.signal(signal.SIGALRM, _on_alarm)
    sys.path.insert(0, ROOT)
    from cqshadow.analyze import analyze
    os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)
    fh: Any = None
    try:
        while True:
            raw = q.get()
            if raw is None:
                return
            plain = raw
            if len(raw) >= 2 and raw[:2] == b'\x1f\x8b':
                try:
                    plain = gzip.decompress(raw)
                except OSError:
                    plain = raw
            try:
                if hasattr(signal, 'alarm'):
                    signal.alarm(timeout_s)
                rec = analyze(plain)
            except _AnalyzeTimeout as err:
                rec = {
                    'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'error': f'analyze_timeout: {err}',
                    'request_chars': len(plain),
                }
            except Exception as err:  # noqa: BLE001
                rec = {'error': f'{type(err).__name__}: {str(err)[:120]}', 'request_chars': len(plain)}
            finally:
                if hasattr(signal, 'alarm'):
                    signal.alarm(0)
            try:
                if fh is None:
                    fh = open(log_path, 'a', encoding='utf-8')
                fh.write(json.dumps(rec) + '\n')
                fh.flush()
            except OSError:
                if fh is not None:
                    try:
                        fh.close()
                    except OSError:
                        pass
                fh = None
    finally:
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass


class ProxyServer(ThreadingHTTPServer):
    request_queue_size = 128
    allow_reuse_address = True
    daemon_threads = True

    def get_request(self) -> tuple[socket.socket, Any]:
        conn, addr = super().get_request()
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        _set_quickack(conn)
        return conn, addr


def make_handler(upstream: str, q: Any) -> type[BaseHTTPRequestHandler]:
    u = urllib.parse.urlsplit(upstream)
    scheme = (u.scheme or 'http').lower()
    default_port = 443 if scheme == 'https' else 80
    pool = _UpstreamPool(u.hostname or '127.0.0.1', u.port or default_port, timeout=600.0, scheme=scheme)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        timeout = 120
        rbufsize = 65536

        def log_message(self, *a: Any) -> None:  # quiet
            _ = a
            return None

        def _read_request_body(self) -> tuple[bytes, bool]:
            te = (self.headers.get('Transfer-Encoding') or '').lower()
            if 'chunked' in te:
                return _read_chunked(self.rfile), True
            n = int(self.headers.get('Content-Length') or 0)
            return (self.rfile.read(n) if n else b''), False

        def _send_upstream(
            self,
            headers: list[tuple[str, str]],
            body: bytes,
        ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
            conn, reused = pool.acquire()
            for attempt in range(2):
                t_send = time.monotonic()
                try:
                    conn.putrequest(self.command, self.path, skip_host=True, skip_accept_encoding=True)
                    conn.putheader('Host', u.netloc)
                    for k, v in headers:
                        conn.putheader(k, v)
                    conn.endheaders(body if body else None)
                    _set_quickack(conn.sock)
                    resp = conn.getresponse()
                    _set_quickack(conn.sock)
                    return conn, resp
                except (http.client.RemoteDisconnected, http.client.BadStatusLine, BrokenPipeError, ConnectionResetError, OSError) as err:
                    pool.discard(conn)
                    # Retry ONLY immediate stale keep-alive disconnects (<1s, never slow timeouts -> zero double-billing!)
                    if (
                        reused
                        and attempt == 0
                        and not isinstance(err, (TimeoutError, socket.timeout))
                        and (time.monotonic() - t_send) < 1.0
                    ):
                        conn = pool.new_connection()
                        reused = False
                        continue
                    raise
            raise OSError('upstream retry exhausted')

        def _forward(self) -> None:
            if self.command == 'GET' and self.path == '/_cqshadow/health':
                with _STATS_LOCK:
                    snap = dict(_STATS)
                    ams = sorted(_ACTIVE_MS_RING)
                    ums = sorted(_UPSTREAM_MS_RING)
                snap['active_on'] = active_on()
                snap['active_prose_on'] = active_prose_on()
                snap['active_tools_on'] = active_tools_on()
                snap['uptime_s'] = round(time.time() - float(snap['started_ts']), 1)
                snap['bytes_saved_total'] = max(0, int(snap['bytes_in_total']) - int(snap['bytes_out_total']))
                if ams:
                    snap['active_p50_ms'] = ams[len(ams) // 2]
                    snap['active_p95_ms'] = ams[min(len(ams) - 1, int(len(ams) * 0.95))]
                if ums:
                    snap['upstream_p50_ms'] = ums[len(ums) // 2]
                    snap['upstream_p95_ms'] = ums[min(len(ums) - 1, int(len(ums) * 0.95))]
                with pool._lock:
                    snap['pool_idle'] = len(pool._idle)
                try:
                    from cqshadow.active import cache_stats
                    snap.update(cache_stats())
                except Exception:  # noqa: BLE001
                    pass
                msg = json.dumps(snap, separators=(',', ':')).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                self.wfile.flush()
                return
            body, was_chunked = self._read_request_body()
            is_messages = self.command == 'POST' and self.path.split('?')[0].endswith('/v1/messages')
            if is_messages and body:
                try:
                    q.put_nowait(body)
                except (queue.Full, Exception):  # noqa: BLE001  analysis never blocks forwarding
                    pass
            headers = [(k, v) for k, v in self.headers.items() if k.lower() not in HOP_AND_HOST]
            if was_chunked and body and not any(k.lower() == 'content-length' for k, _ in headers):
                headers.append(('Content-Length', str(len(body))))
            if body and is_messages and active_on():
                body, headers = active_rewrite(body, headers)

            conn: http.client.HTTPConnection | None = None
            reusable = False
            try:
                t_up = time.perf_counter()
                try:
                    conn, resp = self._send_upstream(headers, body)
                    body = b''  # release large request payload before streaming response
                except OSError as err:
                    msg = json.dumps({'type': 'error', 'error': {'type': 'api_error',
                                      'message': f'cq-shadow: upstream unreachable: {err}'}}).encode()
                    self.send_response(502)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                    self.wfile.flush()
                    return
                up_ms = round((time.perf_counter() - t_up) * 1000.0, 1)
                with _STATS_LOCK:
                    _UPSTREAM_MS_RING.append(up_ms)

                try:
                    self.send_response_only(resp.status, resp.reason)
                    length = resp.getheader('Content-Length')
                    for k, v in resp.getheaders():
                        if k.lower() not in HOP:
                            self.send_header(k, v)
                    chunked = length is None and self.command != 'HEAD' and resp.status not in (204, 304)
                    if chunked:
                        self.send_header('Transfer-Encoding', 'chunked')

                    sock_sendall = self.connection.sendall
                    self._headers_buffer.append(b'\r\n')
                    hdr_bytes = b''.join(self._headers_buffer)
                    self._headers_buffer = []

                    if not chunked and length is not None and int(length) <= 65536:
                        data = resp.read()
                        _set_quickack(conn.sock)
                        # Coalesce status + headers + small body into a single sendall syscall
                        sock_sendall(hdr_bytes + data if data else hdr_bytes)
                    else:
                        sock_sendall(hdr_bytes)
                        while True:
                            data = resp.read1(65536)
                            _set_quickack(conn.sock)
                            if not data:
                                break
                            if chunked:
                                sock_sendall(f'{len(data):x}\r\n'.encode() + data + b'\r\n')
                            else:
                                sock_sendall(data)
                        if chunked:
                            sock_sendall(b'0\r\n\r\n')
                    # Safe to pool ONLY when response is fully drained and HTTP/1.1 keep-alive holds
                    if resp.version == 11 and not resp.will_close:
                        reusable = True
                except (BrokenPipeError, ConnectionResetError, OSError):
                    self.close_connection = True
                    return
            finally:
                if conn is not None:
                    if reusable:
                        pool.release(conn)
                    else:
                        pool.discard(conn)

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _forward

    return Handler


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=int(os.environ.get('CQ_SHADOW_PORT', '8743')))
    ap.add_argument('--upstream', default=os.environ.get('CQ_SHADOW_UPSTREAM', 'https://api.anthropic.com'))
    ap.add_argument('--log', default=os.path.join(ROOT, 'state', 'shadow.jsonl'))
    ap.add_argument('--active-flag', default=ACTIVE['flag'])
    ap.add_argument('--blobs', default=ACTIVE['blobs'])
    ap.add_argument('--active-log', default=ACTIVE['log'])
    a = ap.parse_args(argv)
    ACTIVE.update(flag=a.active_flag, blobs=a.blobs, log=a.active_log)
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    q: Any = mp.Queue(maxsize=4)
    wp = mp.Process(target=worker, args=(q, a.log), daemon=True)
    wp.start()
    srv = ProxyServer(('127.0.0.1', a.port), make_handler(a.upstream, q))

    def _handle_stop(signum: int, _frame: Any) -> None:
        _ = signum
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        _active_logger.flush(0.2)
        q.cancel_join_thread()
        if wp.is_alive():
            try:
                q.put_nowait(None)
            except Exception:  # noqa: BLE001
                pass
            wp.join(timeout=0.3)
            if wp.is_alive():
                wp.terminate()
        q.close()


if __name__ == '__main__':
    main()
