"""Streaming HTTP helpers for short-lived PAR URLs without leaking secrets."""

from __future__ import annotations

import http.client
from pathlib import Path
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks
TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_OCI_PAR_SEGMENT = re.compile(r"(/p/)[^/]+(/)")


class TransferError(RuntimeError):
    """Raised when downloading an input video or uploading result.tar fails."""


def redact_url(url: str) -> str:
    """Remove PAR tokens, query signatures, and credentials before logging."""
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port else host
    path = _OCI_PAR_SEGMENT.sub(r"\1<REDACTED>\2", parsed.path)
    query = "<REDACTED>" if parsed.query else ""
    return urllib.parse.urlunsplit((parsed.scheme, netloc, path, query, ""))


def validate_par_url(url: str, *, allow_http: bool = False) -> urllib.parse.SplitResult:
    """Validate that a PAR URL uses HTTPS (or HTTP only for loopback/tests)."""
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid PAR URL: {redact_url(url)!r}")
    if parsed.scheme == "http" and not allow_http and parsed.hostname not in LOOPBACK_HOSTS:
        raise ValueError(f"PAR URL must use HTTPS for non-loopback hosts: {redact_url(url)}")
    return parsed


def _sleep_backoff(attempt: int, base_s: float) -> None:
    if base_s > 0:
        time.sleep(base_s * (2 ** attempt))


def download_file(
    url: str,
    dest: Path,
    *,
    timeout_s: float = 120.0,
    max_attempts: int = 3,
    backoff_s: float = 2.0,
    max_bytes: int | None = None,
    allow_http: bool = False,
) -> int:
    """Stream an input file from a read PAR URL to `dest`, returning byte count."""
    validate_par_url(url, allow_http=allow_http)
    safe_url = redact_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None

    for attempt in range(max_attempts):
        written = 0
        try:
            req = urllib.request.Request(url, method="GET", headers={"User-Agent": "highlight-worker/1"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = getattr(resp, "status", 200)
                if not 200 <= status < 300:
                    raise TransferError(f"Download failed with HTTP {status} from {safe_url}")
                content_length = resp.headers.get("Content-Length")
                if max_bytes is not None and content_length is not None:
                    try:
                        expected = int(content_length)
                    except ValueError:
                        expected = None
                    if expected is not None and expected > max_bytes:
                        raise TransferError(
                            f"Input exceeds max size ({expected} > {max_bytes} bytes) from {safe_url}"
                        )
                with part_path.open("wb") as out:
                    while True:
                        chunk = resp.read(CHUNK_BYTES)
                        if not chunk:
                            break
                        written += len(chunk)
                        if max_bytes is not None and written > max_bytes:
                            raise TransferError(
                                f"Input exceeded max size ({max_bytes} bytes) while downloading {safe_url}"
                            )
                        out.write(chunk)
            if written == 0:
                raise TransferError(f"Downloaded empty file from {safe_url}")
            part_path.replace(dest)
            return written
        except urllib.error.HTTPError as exc:
            part_path.unlink(missing_ok=True)
            last_error = TransferError(f"Download failed with HTTP {exc.code} from {safe_url}")
            if exc.code not in TRANSIENT_HTTP_CODES or attempt + 1 >= max_attempts:
                raise last_error from None
        except (urllib.error.URLError, TimeoutError, socket.timeout, http.client.HTTPException, OSError) as exc:
            part_path.unlink(missing_ok=True)
            last_error = TransferError(f"Download error from {safe_url}: {type(exc).__name__}")
            if attempt + 1 >= max_attempts:
                raise last_error from None
        except TransferError:
            part_path.unlink(missing_ok=True)
            raise
        _sleep_backoff(attempt, backoff_s)

    raise last_error or TransferError(f"Download failed from {safe_url}")


def _resolve_chunk_bytes(parsed: urllib.parse.SplitResult, chunk_bytes: int | None) -> int | None:
    if chunk_bytes is not None:
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        return chunk_bytes
    if not parsed.query:
        return None
    raw = urllib.parse.parse_qs(parsed.query).get("chunk_bytes", [""])[0].strip()
    if not raw:
        return None
    try:
        parsed_size = int(raw)
    except ValueError:
        return None
    return parsed_size if parsed_size > 0 else None


def _upload_put_slice(
    src: Path,
    parsed: urllib.parse.SplitResult,
    target_path: str,
    safe_url: str,
    *,
    offset: int,
    length: int,
    total_size: int,
    content_type: str,
    content_range: str | None,
    timeout_s: float,
    max_attempts: int,
    backoff_s: float,
) -> None:
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        conn: http.client.HTTPConnection | None = None
        try:
            if parsed.scheme == "https":
                conn = http.client.HTTPSConnection(
                    parsed.hostname,
                    parsed.port or 443,
                    timeout=timeout_s,
                    context=ssl.create_default_context(),
                )
            else:
                conn = http.client.HTTPConnection(
                    parsed.hostname,
                    parsed.port or 80,
                    timeout=timeout_s,
                )
            conn.putrequest("PUT", target_path)
            conn.putheader("Content-Length", str(length))
            conn.putheader("Content-Type", content_type)
            if content_range is not None:
                conn.putheader("Content-Range", content_range)
            conn.putheader("User-Agent", "highlight-worker/1")
            conn.endheaders()

            remaining = length
            with src.open("rb") as fh:
                fh.seek(offset)
                while remaining > 0:
                    chunk = fh.read(min(CHUNK_BYTES, remaining))
                    if not chunk:
                        raise TransferError(f"Unexpected EOF while uploading {src.name} (expected {total_size} bytes)")
                    conn.send(chunk)
                    remaining -= len(chunk)

            resp = conn.getresponse()
            resp.read()  # drain response body cleanly before closing
            if 200 <= resp.status < 300:
                return
            last_error = TransferError(f"Upload failed with HTTP {resp.status} to {safe_url}")
            if resp.status not in TRANSIENT_HTTP_CODES or attempt + 1 >= max_attempts:
                raise last_error
        except (TimeoutError, socket.timeout, http.client.HTTPException, OSError) as exc:
            last_error = TransferError(f"Upload error to {safe_url}: {type(exc).__name__}")
            if attempt + 1 >= max_attempts:
                raise last_error from None
        finally:
            if conn is not None:
                conn.close()
        _sleep_backoff(attempt, backoff_s)

    raise last_error or TransferError(f"Upload failed to {safe_url}")


def upload_file(
    src: Path,
    url: str,
    *,
    content_type: str = "application/x-tar",
    timeout_s: float = 180.0,
    max_attempts: int = 3,
    backoff_s: float = 2.0,
    allow_http: bool = False,
    chunk_bytes: int | None = None,
) -> int:
    """Stream `src` to a single-object write PAR URL via HTTP PUT with Content-Length.

    When `chunk_bytes` (argument or URL query hint) is smaller than the file size,
    uploads sequential `Content-Range` slices so large results stay under proxy body caps.
    """
    parsed = validate_par_url(url, allow_http=allow_http)
    if not src.is_file():
        raise FileNotFoundError(f"Upload source does not exist: {src}")
    size = src.stat().st_size
    safe_url = redact_url(url)
    target_path = parsed.path or "/"
    if parsed.query:
        target_path = f"{target_path}?{parsed.query}"

    effective_chunk_bytes = _resolve_chunk_bytes(parsed, chunk_bytes)
    if effective_chunk_bytes is not None and size > effective_chunk_bytes:
        offset = 0
        while offset < size:
            length = min(effective_chunk_bytes, size - offset)
            end = offset + length - 1
            _upload_put_slice(
                src,
                parsed,
                target_path,
                safe_url,
                offset=offset,
                length=length,
                total_size=size,
                content_type=content_type,
                content_range=f"bytes {offset}-{end}/{size}",
                timeout_s=timeout_s,
                max_attempts=max_attempts,
                backoff_s=backoff_s,
            )
            offset += length
        return size

    _upload_put_slice(
        src,
        parsed,
        target_path,
        safe_url,
        offset=0,
        length=size,
        total_size=size,
        content_type=content_type,
        content_range=None,
        timeout_s=timeout_s,
        max_attempts=max_attempts,
        backoff_s=backoff_s,
    )
    return size
