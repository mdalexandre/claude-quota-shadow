# Security Policy

## Scope & Design Guarantees

- `claude-quota-shadow` binds exclusively to loopback (`127.0.0.1`) by default.
- Shadow and active JSONL telemetry logs record only byte counts, token estimates, timings, and opaque counters — never prompt text, API keys, or response payloads.
- Lossless blob storage (`state/blobs/`) writes only local files inside the configured state directory with SHA-256 content addressing.
- Signed `thinking` blocks, `tool_use` blocks, and `is_error` tool results are never modified by active compaction levers.

## Reporting a Vulnerability

If you discover a security issue (such as credential leakage in logs, path traversal in blob storage, or C99 scanner memory safety issues in `vendor/claude_quota_frontier/_fast_scan.c`), please open a private security advisory on GitHub rather than a public issue.
