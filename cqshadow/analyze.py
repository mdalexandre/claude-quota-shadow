"""Shadow analysis of one /v1/messages request body: what each research lever WOULD remove.

Never returns or logs message content, only sizes. Every lever is isolated: an error in one is recorded and the
others still run. Token figures are estimates (characters / 4), not billed tokens.
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import hashlib
import json
import os
import sys
import time
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vendor'))

from claude_quota_frontier.context_compactor import compact_history  # noqa: E402
from claude_quota_frontier.output_compressor import _FAST_SCAN_LIB, compress_tool_output  # noqa: E402
from claude_quota_frontier.tool_subspace import select_tools  # noqa: E402

_OUT_LEN_CACHE: OrderedDict[bytes, int] = OrderedDict()
_TOOL_CAT_CACHE: OrderedDict[bytes, tuple[list[dict[str, Any]], dict[str, int], int]] = OrderedDict()
_TOOL_EQ_CACHE: list[tuple[list[Any], list[dict[str, Any]], dict[str, int], int]] = []
_HIST_PREFIX_CACHE: OrderedDict[bytes, dict[str, Any]] = OrderedDict()
_HIST_WIRE_CACHE: OrderedDict[bytes, dict[str, Any]] = OrderedDict()
_MAX_OUT_CACHE = 4096
_MAX_TOOL_CACHE = 16
_MAX_HIST_CACHE = 8


def _msg_digest_and_len(m: Any) -> tuple[bytes, int]:
    s = json.dumps(m, ensure_ascii=False)
    return hashlib.sha256(s.encode('utf-8', 'surrogatepass')).digest()[:16], len(s)


def _suffix_tool_shas(msgs: list[Any]) -> set[str]:
    shas: set[str] = set()
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get('role', '')).lower()
        c = m.get('content')
        if role == 'tool' and isinstance(c, str) and len(c) > 200:
            shas.add(hashlib.sha256(c.encode('utf-8')).hexdigest())
        elif isinstance(c, list):
            for blk in c:
                if isinstance(blk, dict) and str(blk.get('type', '')).lower() == 'tool_result':
                    tr = blk.get('content')
                    if isinstance(tr, str) and len(tr) > 200:
                        shas.add(hashlib.sha256(tr.encode('utf-8')).hexdigest())
                    elif isinstance(tr, list):
                        for sub in tr:
                            if isinstance(sub, dict) and str(sub.get('type', '')).lower() == 'text':
                                stxt = sub.get('text')
                                if isinstance(stxt, str) and len(stxt) > 200:
                                    shas.add(hashlib.sha256(stxt.encode('utf-8')).hexdigest())
    return shas


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(_text(c.get('text', c.get('content', ''))) if isinstance(c, dict) else str(c)
                         for c in content)
    return '' if content is None else json.dumps(content, ensure_ascii=False)


def _user_texts(messages: list[dict[str, Any]]) -> list[str]:
    out = []
    for m in messages:
        if m.get('role') != 'user':
            continue
        c = m.get('content')
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, list):
            t = ' '.join(b.get('text', '') for b in c if isinstance(b, dict) and b.get('type') == 'text')
            if t.strip():
                out.append(t)
    return out


def _lever(fn: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        before, after = fn()
        rec: dict[str, Any] = {'before_chars': before, 'after_chars': after,
                               'saved_pct': round(100.0 * (before - after) / before, 2) if before else 0.0}
    except Exception as err:  # noqa: BLE001  one lever failing never stops the others
        rec = {'error': f'{type(err).__name__}: {str(err)[:120]}'}
    rec['ms'] = round((time.perf_counter() - t0) * 1000, 1)
    return rec


def analyze(raw: bytes) -> dict[str, Any]:
    body = json.loads(raw)
    messages = body.get('messages') or []
    tools = body.get('tools') or []
    total = len(raw)
    mv = memoryview(raw)

    def _locate_raw_prefix_end(k_at: int) -> tuple[int, int]:
        if _FAST_SCAN_LIB is None or k_at <= 0 or k_at >= len(messages):
            return -1, -1
        a_s = ctypes.c_size_t(0)
        a_e = ctypes.c_size_t(0)
        p_e = ctypes.c_size_t(0)
        n_m = ctypes.c_size_t(0)
        if _FAST_SCAN_LIB.json_locate_messages(
            raw, len(raw), k_at,
            ctypes.byref(a_s), ctypes.byref(a_e), ctypes.byref(p_e), ctypes.byref(n_m),
        ) and p_e.value > a_s.value and n_m.value == len(messages):
            return int(a_s.value), int(p_e.value)
        return -1, -1

    def outputs() -> tuple[int, int]:
        before = after = 0
        for m in messages:
            c = m.get('content')
            if not isinstance(c, list):
                continue
            for b in c:
                if isinstance(b, dict) and b.get('type') == 'tool_result':
                    t = _text(b.get('content'))
                    before += len(t)
                    fp = hashlib.sha256(t.encode('utf-8', 'surrogatepass')).digest()[:16]
                    cached = _OUT_LEN_CACHE.get(fp)
                    if cached is not None:
                        _OUT_LEN_CACHE.move_to_end(fp)
                        after += cached
                    else:
                        clen = len(compress_tool_output('auto', t)['compressed_text'])
                        _OUT_LEN_CACHE[fp] = clen
                        if len(_OUT_LEN_CACHE) > _MAX_OUT_CACHE:
                            _OUT_LEN_CACHE.popitem(last=False)
                        after += clen
        return before, after

    def history() -> tuple[int, int]:
        n = len(messages)
        if n <= 4:
            before = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
            after = sum(len(json.dumps(m, ensure_ascii=False)) for m in compact_history(messages))
            return before, after

        # Find longest matching cached stale prefix (2-slot ladder: tight n-2 + rolling-cache_control safe n-6)
        stale_cutoff = max(0, n - 2)
        safe_cutoff = max(0, n - 6) if n >= 10 else 0
        matched_ckpt: dict[str, Any] | None = None
        best_k = 0
        wire_hit = False
        cur_arr_start = -1
        if _FAST_SCAN_LIB is not None and hasattr(_FAST_SCAN_LIB, 'json_find_messages_start'):
            cur_arr_start = int(_FAST_SCAN_LIB.json_find_messages_start(raw, len(raw)))
        wire_head_key = raw[cur_arr_start:cur_arr_start + 256] if cur_arr_start > 0 else b''

        # Fast path 1: Zero-serialize C99 wire-offset + hardware SHA-NI prefix authentication!
        matched_h_pref: Any = None
        matched_pref_end = -1
        if wire_head_key:
            w_slot = _HIST_WIRE_CACHE.get(wire_head_key)
            if w_slot is not None:
                for ckpt in w_slot['ladder']:
                    k = ckpt['k']
                    rlen = ckpt.get('raw_pref_len', 0)
                    if not (0 < k <= stale_cutoff and rlen > 0):
                        continue
                    c_end = cur_arr_start + rlen
                    if c_end >= len(raw) or raw[c_end] != 44:  # ','
                        continue
                    esig = ckpt.get('raw_end_sig')
                    if esig is not None and raw[c_end - len(esig):c_end] != esig:
                        continue
                    h_p = hashlib.sha256(mv[cur_arr_start:c_end])
                    if h_p.digest() == ckpt['raw_pref_sha']:
                        suf_shas = _suffix_tool_shas(messages[k:])
                        if not (suf_shas & ckpt['prefix_shas']):
                            matched_ckpt = ckpt
                            best_k = k
                            wire_hit = True
                            matched_h_pref = h_p
                            matched_pref_end = c_end
                            _HIST_WIRE_CACHE.move_to_end(wire_head_key)
                            break

        if wire_hit and matched_ckpt is not None:
            suf_lens = [len(json.dumps(m, ensure_ascii=False)) for m in messages[best_k:]]
            before = matched_ckpt['before_prefix_chars'] + sum(suf_lens)
            snap_w: dict[str, Any] = {}
            snap2_w: dict[str, Any] = {}
            want_s1 = stale_cutoff > best_k
            want_s2 = safe_cutoff > best_k and safe_cutoff < stale_cutoff
            tail_comp = compact_history(
                messages,
                start_idx=best_k,
                seed_state=matched_ckpt['state'],
                snapshot_at=stale_cutoff if want_s1 else None,
                snapshot_out=snap_w if want_s1 else None,
                snapshot_at2=safe_cutoff if want_s2 else None,
                snapshot_out2=snap2_w if want_s2 else None,
            )
            tail_after_lens = [len(json.dumps(m, ensure_ascii=False)) for m in tail_comp]
            after = matched_ckpt['after_chars'] + sum(tail_after_lens)
            if want_s1 and 'global_seen_lines' in snap_w:
                def _make_wire_ckpt(k_at: int, snap_d: dict[str, Any]) -> dict[str, Any] | None:
                    a_s, p_e = _locate_raw_prefix_end(k_at)
                    if a_s != cur_arr_start or p_e <= matched_pref_end:
                        return None
                    h_n = matched_h_pref.copy()
                    h_n.update(mv[matched_pref_end:p_e])
                    pref_locs = {k_s: loc for k_s, loc in snap_d['tool_payload_last_loc'].items() if loc[0] < k_at}
                    return {
                        'k': k_at,
                        'raw_pref_len': p_e - a_s,
                        'raw_end_sig': raw[max(a_s, p_e - 64):p_e],
                        'raw_pref_sha': h_n.digest(),
                        'before_prefix_chars': matched_ckpt['before_prefix_chars'] + sum(suf_lens[:k_at - best_k]),
                        'after_chars': matched_ckpt['after_chars'] + sum(tail_after_lens[:snap_d['prefix_result_count']]),
                        'prefix_shas': set(pref_locs.keys()),
                        'state': {
                            'global_seen_lines': snap_d['global_seen_lines'],
                            'global_seen_refs': snap_d['global_seen_refs'],
                            'tool_use_meta': snap_d['tool_use_meta'],
                            'tool_payload_last_loc': pref_locs,
                        },
                    }
                w_tight = _make_wire_ckpt(stale_cutoff, snap_w)
                if w_tight is not None:
                    w_ladder = [w_tight]
                    w_safe = _make_wire_ckpt(safe_cutoff, snap2_w) if (want_s2 and 'global_seen_lines' in snap2_w) else None
                    if w_safe is not None:
                        w_ladder.append(w_safe)
                    # Retain one older verified anchor slot (~10-20 msgs back) for deeper rolling edits
                    prev_ladder = w_slot['ladder']
                    for old_c in prev_ladder:
                        if old_c['k'] < w_ladder[-1]['k'] and len(w_ladder) < 3:
                            w_ladder.append(old_c)
                            break
                    _HIST_WIRE_CACHE[wire_head_key] = {'ladder': w_ladder}
            return before, after

        head_fp, head_len = _msg_digest_and_len(messages[0])
        entry_slot = _HIST_PREFIX_CACHE.get(head_fp)
        msg_meta: list[tuple[bytes, int]] | None = None
        if entry_slot is not None:
            ckpts = entry_slot.get('ladder') or [entry_slot]
            hashed_meta: list[tuple[bytes, int]] = [(head_fp, head_len)]
            for ckpt in ckpts:
                k = ckpt['k']
                if not (0 < k <= stale_cutoff):
                    continue
                ok_pref = True
                for i in range(1, k):
                    if i >= len(hashed_meta):
                        hashed_meta.append(_msg_digest_and_len(messages[i]))
                    if hashed_meta[i][0] != ckpt['fps'][i]:
                        ok_pref = False
                        break
                if ok_pref:
                    suf_shas = _suffix_tool_shas(messages[k:])
                    if not (suf_shas & ckpt['prefix_shas']):
                        matched_ckpt = ckpt
                        best_k = k
                        _HIST_PREFIX_CACHE.move_to_end(head_fp)
                        for i in range(len(hashed_meta), n):
                            hashed_meta.append(_msg_digest_and_len(messages[i]))
                        msg_meta = hashed_meta
                        break
            if msg_meta is None:
                for i in range(len(hashed_meta), n):
                    hashed_meta.append(_msg_digest_and_len(messages[i]))
                msg_meta = hashed_meta
        if msg_meta is None:
            msg_meta = [(head_fp, head_len)] + [_msg_digest_and_len(m) for m in messages[1:]]
        before = sum(ln for _, ln in msg_meta)

        def _make_ckpt(k_at: int, snap_d: dict[str, Any], base_after: int, lens_tail: list[int]) -> dict[str, Any]:
            pref_locs = {k_s: loc for k_s, loc in snap_d['tool_payload_last_loc'].items() if loc[0] < k_at}
            return {
                'k': k_at,
                'fps': [d for d, _ in msg_meta[:k_at]],
                'after_chars': base_after + sum(lens_tail[:snap_d['prefix_result_count']]),
                'prefix_shas': set(pref_locs.keys()),
                'state': {
                    'global_seen_lines': snap_d['global_seen_lines'],
                    'global_seen_refs': snap_d['global_seen_refs'],
                    'tool_use_meta': snap_d['tool_use_meta'],
                    'tool_payload_last_loc': pref_locs,
                },
            }

        def _store_wire_ladder(ladder_src: list[dict[str, Any]]) -> None:
            if not wire_head_key:
                return
            w_ladder_new: list[dict[str, Any]] = []
            for item in ladder_src:
                k_at = item['k']
                a_s, p_e = _locate_raw_prefix_end(k_at)
                if a_s == cur_arr_start and p_e > a_s:
                    w_ladder_new.append({
                        'k': k_at,
                        'raw_pref_len': p_e - a_s,
                        'raw_end_sig': raw[max(a_s, p_e - 64):p_e],
                        'raw_pref_sha': hashlib.sha256(mv[a_s:p_e]).digest(),
                        'before_prefix_chars': sum(ln for _, ln in msg_meta[:k_at]),
                        'after_chars': item['after_chars'],
                        'prefix_shas': item['prefix_shas'],
                        'state': item['state'],
                    })
            if w_ladder_new:
                _HIST_WIRE_CACHE[wire_head_key] = {'ladder': w_ladder_new}
                _HIST_WIRE_CACHE.move_to_end(wire_head_key)
                while len(_HIST_WIRE_CACHE) > _MAX_HIST_CACHE:
                    _HIST_WIRE_CACHE.popitem(last=False)

        snap: dict[str, Any] = {}
        snap2: dict[str, Any] = {}
        if matched_ckpt is not None:
            want_s1 = stale_cutoff > best_k
            want_s2 = safe_cutoff > best_k and safe_cutoff < stale_cutoff
            tail_comp = compact_history(
                messages,
                start_idx=best_k,
                seed_state=matched_ckpt['state'],
                snapshot_at=stale_cutoff if want_s1 else None,
                snapshot_out=snap if want_s1 else None,
                snapshot_at2=safe_cutoff if want_s2 else None,
                snapshot_out2=snap2 if want_s2 else None,
            )
            tail_after_lens = [len(json.dumps(m, ensure_ascii=False)) for m in tail_comp]
            after = matched_ckpt['after_chars'] + sum(tail_after_lens)
            if want_s1 and 'global_seen_lines' in snap:
                new_tight = _make_ckpt(stale_cutoff, snap, matched_ckpt['after_chars'], tail_after_lens)
                ladder = [new_tight]
                if want_s2 and 'global_seen_lines' in snap2:
                    ladder.append(_make_ckpt(safe_cutoff, snap2, matched_ckpt['after_chars'], tail_after_lens))
                elif best_k < stale_cutoff:
                    ladder.append(matched_ckpt)
                _HIST_PREFIX_CACHE[head_fp] = {'ladder': ladder}
                _store_wire_ladder(ladder)
            return before, after

        want_s2_c = 0 < safe_cutoff < stale_cutoff
        comp = compact_history(
            messages,
            snapshot_at=stale_cutoff,
            snapshot_out=snap,
            snapshot_at2=safe_cutoff if want_s2_c else None,
            snapshot_out2=snap2 if want_s2_c else None,
        )
        after_lens = [len(json.dumps(m, ensure_ascii=False)) for m in comp]
        after = sum(after_lens)
        if 'global_seen_lines' in snap and stale_cutoff > 0:
            ladder = [_make_ckpt(stale_cutoff, snap, 0, after_lens)]
            if want_s2_c and 'global_seen_lines' in snap2:
                ladder.append(_make_ckpt(safe_cutoff, snap2, 0, after_lens))
            _HIST_PREFIX_CACHE[head_fp] = {'ladder': ladder}
            _HIST_PREFIX_CACHE.move_to_end(head_fp)
            while len(_HIST_PREFIX_CACHE) > _MAX_HIST_CACHE:
                _HIST_PREFIX_CACHE.popitem(last=False)
            _store_wire_ladder(ladder)
        return before, after

    def tool_list() -> tuple[int, int]:
        if not tools:
            return 0, 0
        catalog = None
        size = None
        total_sz = 0
        for idx_t, (prev_tools, c_cat, c_sz, c_tot) in enumerate(_TOOL_EQ_CACHE):
            if tools == prev_tools:
                catalog, size, total_sz = c_cat, c_sz, c_tot
                if idx_t > 0:
                    _TOOL_EQ_CACHE.insert(0, _TOOL_EQ_CACHE.pop(idx_t))
                break
        if catalog is None:
            t_raw = json.dumps(tools, ensure_ascii=False, separators=(',', ':')).encode('utf-8', 'surrogatepass')
            tfp = hashlib.sha256(t_raw).digest()[:16]
            entry = _TOOL_CAT_CACHE.get(tfp)
            if entry is not None:
                _TOOL_CAT_CACHE.move_to_end(tfp)
                catalog, size, total_sz = entry
            else:
                catalog = [{'name': t.get('name', ''), 'description': t.get('description', ''),
                            'server': t.get('name', '').split('__')[1] if t.get('name', '').startswith('mcp__') else 'core',
                            'input_schema': t.get('input_schema', {})} for t in tools if isinstance(t, dict)]
                size = {t['name']: len(json.dumps(t, ensure_ascii=False)) for t in tools if isinstance(t, dict)}
                total_sz = sum(size.values())
                _TOOL_CAT_CACHE[tfp] = (catalog, size, total_sz)
                if len(_TOOL_CAT_CACHE) > _MAX_TOOL_CACHE:
                    _TOOL_CAT_CACHE.popitem(last=False)
            _TOOL_EQ_CACHE.insert(0, (tools, catalog, size, total_sz))
            if len(_TOOL_EQ_CACHE) > 4:
                _TOOL_EQ_CACHE.pop()
        users = _user_texts(messages)
        picked = select_tools(catalog, users[-1] if users else '', users[:-1])['selected_tools']
        names = [p['name'] if isinstance(p, dict) else str(p) for p in picked]
        return total_sz, sum(size.get(n, 0) for n in names)

    meta = body.get('metadata') or {}
    return {
        'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'user': hashlib.sha256(str(meta.get('user_id', '')).encode()).hexdigest()[:12],
        'model': body.get('model'),
        'request_chars': total,
        'est_request_tokens': total // 4,
        'messages': len(messages),
        'tools': len(tools),
        'levers': {'output_compressor': _lever(outputs),
                   'context_compactor': _lever(history),
                   'tool_subspace': _lever(tool_list)},
    }
