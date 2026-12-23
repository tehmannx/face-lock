"""Hardened localhost-only stdlib HTTP server for FaceLock's local dashboard.

Security invariants:
- Strictly bound to ``127.0.0.1`` (never ``0.0.0.0``).
- DNS-rebinding guard: rejects any ``Host`` not equal to ``127.0.0.1:<port>``
  or ``localhost:<port>`` with ``403``.
- Per-launch 256-bit CSRF token exposed via ``<meta name="facelock-csrf">``
  (never in URLs) and verified with ``hmac.compare_digest`` + same-origin
  ``Origin``/``Referer`` validation on all mutating requests.
- Strict CSP (zero ``'unsafe-inline'``) and security headers on every response.
- 64 KiB JSON body cap (``413``) and strict ``application/json`` enforcement (``415``).
"""

from __future__ import annotations

import contextlib
import hmac
import importlib.resources
import json
import logging
import secrets
import socket
import socketserver
import sys
import time
import urllib.parse
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from face_lock.config import ConfigError
from face_lock.i18n import LANGUAGE_LABELS, load_translations, normalize_language
from face_lock.runtime import resolve_bundled_resource
from face_lock.web.controller import ControllerError, FaceLockController

logger = logging.getLogger(__name__)

MAX_JSON_BODY_BYTES = 64 * 1024  # 64 KiB
_MAX_CONTENT_LENGTH_DIGITS = 16
_CLOSE_DRAIN_MAX_BYTES = 64 * 1024  # 64 KiB max unread bytes drained before closing
_CLOSE_DRAIN_CHUNK_BYTES = 4096
_CLOSE_DRAIN_POLL_TIMEOUT = 0.05  # 50 ms per recv()
_CLOSE_DRAIN_DEADLINE_SECONDS = 0.10  # 100 ms total wall-clock drain budget
CSRF_PLACEHOLDER = "__FACELOCK_CSRF_TOKEN__"

CSP_HEADER = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "style-src 'self'; "
    "script-src 'self'; "
    "frame-ancestors 'none'"
)


def _load_static_asset(filename: str) -> bytes:
    """Load packaged static assets via ``_MEIPASS`` (when frozen) or ``importlib.resources``."""
    if not filename or filename in (".", "..") or "/" in filename or "\\" in filename:
        raise ValueError(f"Invalid static asset filename: {filename!r}")
    bundled = resolve_bundled_resource("face_lock", "web", "static", filename)
    if bundled is not None and bundled.is_file():
        return bundled.read_bytes()
    try:
        return importlib.resources.files("face_lock.web").joinpath("static", filename).read_bytes()
    except (FileNotFoundError, ModuleNotFoundError, NotADirectoryError, OSError):
        fallback_path = Path(__file__).resolve().parent / "static" / filename
        return fallback_path.read_bytes()


class FaceLockHTTPServer(ThreadingHTTPServer):
    """Threaded localhost-only HTTP server carrying CSRF state and controller reference."""

    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self) -> None:
        """Bind exclusively on Windows and skip ``HTTPServer``'s slow ``getfqdn()`` call."""
        is_windows = sys.platform == "win32"
        # Re-evaluate at bind time so cross-platform tests monkeypatching sys.platform
        # exercise the Windows exclusive-bind socket options without module reload.
        self.allow_reuse_address = not is_windows
        if is_windows and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)

    def __init__(
        self,
        server_address: tuple[str, int],
        controller: FaceLockController,
        *,
        csrf_token: str | None = None,
    ) -> None:
        host, _ = server_address
        if host != "127.0.0.1":
            raise ValueError(f"FaceLockHTTPServer must bind strictly to 127.0.0.1, got {host!r}")
        super().__init__(server_address, FaceLockRequestHandler)
        self.controller = controller
        self.csrf_token: str = csrf_token or secrets.token_urlsafe(32)
        self.session_token: str = secrets.token_urlsafe(32)
        self.bound_port: int = int(self.server_address[1])
        self.base_url: str = f"http://127.0.0.1:{self.bound_port}"
        self.allowed_hosts: frozenset[str] = frozenset(
            {
                f"127.0.0.1:{self.bound_port}",
                f"localhost:{self.bound_port}",
            }
        )
        self.allowed_origins: frozenset[str] = frozenset(
            {
                f"http://127.0.0.1:{self.bound_port}",
                f"http://localhost:{self.bound_port}",
            }
        )


def create_web_server(
    controller: FaceLockController,
    *,
    port: int = 8765,
    csrf_token: str | None = None,
) -> FaceLockHTTPServer:
    """Bind strictly to ``127.0.0.1:port`` (use ``port=0`` for an ephemeral port)."""
    if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"port must be an integer in 0..65535, got {port!r}")
    return FaceLockHTTPServer(("127.0.0.1", port), controller, csrf_token=csrf_token)


class FaceLockRequestHandler(BaseHTTPRequestHandler):
    """Hardened HTTP request handler for FaceLock's local UI and REST API."""

    server: FaceLockHTTPServer
    protocol_version = "HTTP/1.1"
    timeout = 15.0

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug("HTTP %s - %s", self.address_string(), format % args)

    def _graceful_half_close_and_drain(self) -> None:
        """Half-close write side and bounded-drain unread bytes so OS sends FIN, not RST.

        When rejecting a request early (e.g. 400/403/413/415 with ``Connection: close``),
        unread request-body bytes left in the kernel receive buffer can cause Winsock or
        BSD sockets to emit a TCP RST on ``close()``, aborting the client before it reads
        the error response. Calling ``shutdown(SHUT_WR)`` and draining within strict byte
        and wall-clock bounds ensures a clean FIN without enabling slow-loris stalls.
        """
        conn = getattr(self, "connection", None)
        if conn is None:
            return

        with contextlib.suppress(OSError):
            conn.shutdown(socket.SHUT_WR)

        try:
            prev_timeout = conn.gettimeout()
        except OSError:
            return

        deadline = time.monotonic() + _CLOSE_DRAIN_DEADLINE_SECONDS
        drained = 0
        try:
            while drained < _CLOSE_DRAIN_MAX_BYTES:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                conn.settimeout(min(_CLOSE_DRAIN_POLL_TIMEOUT, remaining))
                chunk = conn.recv(min(_CLOSE_DRAIN_CHUNK_BYTES, _CLOSE_DRAIN_MAX_BYTES - drained))
                if not chunk:
                    break
                drained += len(chunk)
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                conn.settimeout(prev_timeout)

    def finish(self) -> None:
        if not self.wfile.closed:
            with contextlib.suppress(OSError):
                self.wfile.flush()
        if self.close_connection:
            self._graceful_half_close_and_drain()
        super().finish()

    # ------------------------------------------------------------------
    # Response helpers
    # ------------------------------------------------------------------

    def _write_security_headers(self) -> None:
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", CSP_HEADER)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self._write_security_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if int(status) >= 400:
            # Close socket on error responses so any unread request body cannot
            # desync HTTP/1.1 keep-alive framing on subsequent requests.
            self.close_connection = True
            self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)
        self.wfile.flush()

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_no_content(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._write_security_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()
        self.wfile.flush()

    def send_error(
        self,
        code: int,
        message: str | None = None,
        explain: str | None = None,
    ) -> None:
        """Ensure stdlib-generated error/unsupported-method responses enforce all guards."""
        headers = getattr(self, "headers", None)
        if headers is not None and code == HTTPStatus.NOT_IMPLEMENTED:
            host = (headers.get("Host") or "").strip().lower()
            if host not in self.server.allowed_hosts:
                code = HTTPStatus.FORBIDDEN
                message = "Forbidden: invalid Host header."
            else:
                code = HTTPStatus.METHOD_NOT_ALLOWED
                message = "Method not allowed."
        elif headers is not None:
            host = (headers.get("Host") or "").strip().lower()
            if host and host not in self.server.allowed_hosts:
                code = HTTPStatus.FORBIDDEN
                message = "Forbidden: invalid Host header."

        if getattr(self, "request_version", "") == "HTTP/0.9":
            self.request_version = "HTTP/1.1"

        try:
            shortmsg = HTTPStatus(int(code)).phrase
        except ValueError:
            shortmsg = "Error"
        err_text = message or shortmsg
        payload = json.dumps({"error": err_text}, separators=(",", ":")).encode("utf-8")
        is_head = getattr(self, "command", None) == "HEAD"

        self.close_connection = True
        self.send_response(int(code), shortmsg)
        self._write_security_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        if int(code) == HTTPStatus.METHOD_NOT_ALLOWED:
            self.send_header("Allow", "GET, POST, PUT, DELETE")
        self.end_headers()
        if not is_head and payload:
            self.wfile.write(payload)
        self.wfile.flush()

    # ------------------------------------------------------------------
    # Security guards
    # ------------------------------------------------------------------

    def _check_host(self) -> bool:
        """DNS-rebinding guard: accept ONLY 127.0.0.1:<port> or localhost:<port>."""
        host = (self.headers.get("Host") or "").strip().lower()
        if host not in self.server.allowed_hosts:
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden: invalid Host header."},
            )
            return False
        return True

    def _check_api_get_origin(self) -> bool:
        """Reject cross-site / same-site / foreign-origin simple GETs to ``/api/*``."""
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden: cross-site API request rejected."},
            )
            return False

        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin and origin not in self.server.allowed_origins:
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden: cross-origin API request rejected."},
            )
            return False

        return True

    def _parse_content_length(self) -> tuple[bool, int]:
        """Validate ``Content-Length`` strictly per RFC 9112 §6.3 (single ASCII-digits header)."""
        cl_headers = self.headers.get_all("Content-Length") or []
        if not cl_headers:
            return True, 0
        if len(cl_headers) > 1:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Invalid Content-Length header."},
            )
            return False, 0

        raw_cl = cl_headers[0]
        stripped = raw_cl.strip()
        if (
            "," in raw_cl
            or not stripped
            or len(stripped) > _MAX_CONTENT_LENGTH_DIGITS
            or not (stripped.isascii() and stripped.isdigit())
        ):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Invalid Content-Length header."},
            )
            return False, 0

        try:
            content_length = int(stripped)
        except ValueError:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Invalid Content-Length header."},
            )
            return False, 0

        return True, content_length

    def _reject_unexpected_body(self) -> bool:
        """Reject unexpected request bodies on GET/DELETE to prevent keep-alive desync."""
        if self.headers.get_all("Transfer-Encoding"):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"Request body is not allowed on {self.command}."},
            )
            return False

        ok, content_length = self._parse_content_length()
        if not ok:
            return False
        if content_length > 0:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"Request body is not allowed on {self.command}."},
            )
            return False
        return True

    def _get_session_cookie(self) -> str:
        raw_cookie = self.headers.get("Cookie") or ""
        if not raw_cookie:
            return ""
        jar: SimpleCookie = SimpleCookie()
        try:
            jar.load(raw_cookie)
        except Exception:
            return ""
        morsel = jar.get("facelock_session")
        return morsel.value.strip() if morsel is not None else ""

    def _check_mutating_origin_and_csrf(self) -> bool:
        """Enforce session cookie, X-FaceLock-Token (constant-time), and same-origin headers."""
        session_cookie = self._get_session_cookie()
        if not session_cookie or not hmac.compare_digest(
            session_cookie, self.server.session_token
        ):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden: missing or invalid session cookie."},
            )
            return False

        token = (self.headers.get("X-FaceLock-Token") or "").strip()
        if not token or not hmac.compare_digest(token, self.server.csrf_token):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden: missing or invalid CSRF token."},
            )
            return False

        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin:
            if origin not in self.server.allowed_origins:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Forbidden: cross-origin request rejected."},
                )
                return False
            return True

        referer = (self.headers.get("Referer") or "").strip()
        if referer:
            parsed = urllib.parse.urlsplit(referer)
            ref_origin = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
            if ref_origin in self.server.allowed_origins:
                return True
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden: cross-origin Referer rejected."},
            )
            return False

        self._send_json(
            HTTPStatus.FORBIDDEN,
            {"error": "Forbidden: missing same-origin Origin/Referer header."},
        )
        return False

    def _read_json_body(self, *, required: bool = True) -> dict[str, Any] | None:
        """Enforce application/json Content-Type and 64 KiB body cap."""
        if self.headers.get_all("Transfer-Encoding"):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Chunked transfer encoding is not supported."},
            )
            return None

        ok, content_length = self._parse_content_length()
        if not ok:
            return None

        if content_length > MAX_JSON_BODY_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"Request body exceeds {MAX_JSON_BODY_BYTES} byte limit."},
            )
            return None

        if required or content_length > 0:
            raw_ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if raw_ct != "application/json":
                self._send_json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {"error": "Content-Type must be application/json."},
                )
                return None

        if content_length == 0:
            return {}

        raw_body = self.rfile.read(content_length)
        if len(raw_body) > MAX_JSON_BODY_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"Request body exceeds {MAX_JSON_BODY_BYTES} byte limit."},
            )
            return None

        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Malformed JSON request body."})
            return None

        if not isinstance(parsed, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object."})
            return None
        return parsed

    # ------------------------------------------------------------------
    # Route dispatching
    # ------------------------------------------------------------------

    def _clean_path(self) -> str:
        return urllib.parse.urlsplit(self.path).path

    def do_GET(self) -> None:  # noqa: N802
        if not self._check_host():
            return
        if not self._reject_unexpected_body():
            return

        path = self._clean_path()
        if (path.startswith("/api/") or path == "/api") and not self._check_api_get_origin():
            return
        try:
            if path == "/":
                html_bytes = _load_static_asset("index.html").replace(
                    CSRF_PLACEHOLDER.encode("ascii"),
                    self.server.csrf_token.encode("ascii"),
                )
                cookie = (
                    f"facelock_session={self.server.session_token}; "
                    "Path=/; HttpOnly; SameSite=Strict"
                )
                self._send_bytes(
                    HTTPStatus.OK,
                    html_bytes,
                    "text/html; charset=utf-8",
                    extra_headers={"Set-Cookie": cookie},
                )
                return

            if path == "/static/styles.css":
                self._send_bytes(
                    HTTPStatus.OK,
                    _load_static_asset("styles.css"),
                    "text/css; charset=utf-8",
                )
                return

            if path == "/static/app.js":
                self._send_bytes(
                    HTTPStatus.OK,
                    _load_static_asset("app.js"),
                    "application/javascript; charset=utf-8",
                )
                return

            if path == "/api/i18n":
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                req_lang = (qs.get("lang") or [""])[0].strip()
                if not req_lang or req_lang.lower() == "auto":
                    resolved = self.server.controller.get_resolved_language()
                else:
                    resolved = normalize_language(req_lang)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "language": resolved,
                        "supported": dict(LANGUAGE_LABELS),
                        "translations": load_translations(resolved),
                    },
                )
                return

            if path == "/api/status":
                self._send_json(HTTPStatus.OK, self.server.controller.get_status())
                return

            if path in ("/api/config", "/api/settings"):
                self._send_json(HTTPStatus.OK, self.server.controller.get_public_config())
                return

            if path == "/api/cameras":
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                refresh_raw = (qs.get("refresh") or [""])[0].strip().lower()
                refresh = refresh_raw in ("1", "true", "yes")
                self._send_json(
                    HTTPStatus.OK,
                    self.server.controller.get_cameras(refresh=refresh),
                )
                return

            if path == "/api/preview.jpg":
                jpeg = self.server.controller.get_preview_jpeg()
                if jpeg is None:
                    self._send_no_content()
                else:
                    self._send_bytes(HTTPStatus.OK, jpeg, "image/jpeg")
                return

            if path == "/api/snapshots":
                self._send_json(
                    HTTPStatus.OK,
                    {"snapshots": self.server.controller.list_snapshots()},
                )
                return

            if path.startswith("/api/snapshots/"):
                raw_name = path[len("/api/snapshots/") :]
                decoded_name = urllib.parse.unquote(raw_name)
                jpeg = self.server.controller.read_snapshot_bytes(decoded_name)
                self._send_bytes(HTTPStatus.OK, jpeg, "image/jpeg")
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
        except ControllerError as exc:
            self._send_json(exc.status_code, {"error": str(exc)})
        except Exception:
            logger.exception("Unhandled error on GET %s", path)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Internal server error."},
            )

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_host():
            return
        if not self._check_mutating_origin_and_csrf():
            return

        path = self._clean_path()
        try:
            if path == "/api/arm":
                if self._read_json_body(required=False) is None:
                    return
                self._send_json(HTTPStatus.OK, self.server.controller.arm())
                return

            if path == "/api/disarm":
                if self._read_json_body(required=False) is None:
                    return
                self._send_json(HTTPStatus.OK, self.server.controller.disarm())
                return

            if path in ("/api/config", "/api/settings"):
                body = self._read_json_body(required=True)
                if body is None:
                    return
                updated = self.server.controller.update_config(body)
                self._send_json(HTTPStatus.OK, updated)
                return

            if path == "/api/telegram/detect":
                body = self._read_json_body(required=False)
                if body is None:
                    return
                raw_token = body.get("tg_token", body.get("telegram_token"))
                if raw_token is not None and not isinstance(raw_token, str):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Field 'tg_token' must be a string."},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    self.server.controller.detect_telegram_chat(raw_token),
                )
                return

            if path == "/api/telegram/test":
                body = self._read_json_body(required=False)
                if body is None:
                    return
                raw_token = body.get("tg_token", body.get("telegram_token"))
                raw_chat_id = body.get("tg_chat_id", body.get("telegram_chat_id"))
                if raw_token is not None and not isinstance(raw_token, str):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Field 'tg_token' must be a string."},
                    )
                    return
                if raw_chat_id is not None and not isinstance(raw_chat_id, str):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Field 'tg_chat_id' must be a string."},
                    )
                    return
                res = self.server.controller.send_telegram_test(
                    token_override=raw_token,
                    chat_id_override=raw_chat_id,
                )
                status = HTTPStatus.OK if res.sent else HTTPStatus.BAD_GATEWAY
                self._send_json(
                    status,
                    {"sent": res.sent, "error": res.error, "error_code": res.error_code},
                )
                return

            if path == "/api/enrollment/start":
                if self._read_json_body(required=False) is None:
                    return
                self._send_json(HTTPStatus.OK, self.server.controller.start_enrollment())
                return

            if path == "/api/enrollment/capture":
                body = self._read_json_body(required=False)
                if body is None:
                    return
                angle = body.get("angle")
                if angle is not None and not isinstance(angle, str):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Field 'angle' must be 'center', 'left', or 'right'."},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    self.server.controller.capture_enrollment_angle(angle),
                )
                return

            if path == "/api/enrollment/complete":
                if self._read_json_body(required=False) is None:
                    return
                self._send_json(HTTPStatus.OK, self.server.controller.complete_enrollment())
                return

            if path == "/api/enrollment/cancel":
                if self._read_json_body(required=False) is None:
                    return
                self._send_json(HTTPStatus.OK, self.server.controller.cancel_enrollment())
                return

            if path == "/api/snapshots/delete":
                body = self._read_json_body(required=True)
                if body is None:
                    return
                filenames = body.get("filenames")
                if not isinstance(filenames, list):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Field 'filenames' must be a non-empty list of strings."},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    self.server.controller.delete_snapshots(filenames),
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
        except ConfigError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except ControllerError as exc:
            self._send_json(exc.status_code, {"error": str(exc)})
        except Exception:
            logger.exception("Unhandled error on POST %s", path)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Internal server error."},
            )

    def do_PUT(self) -> None:  # noqa: N802
        if not self._check_host():
            return
        if not self._check_mutating_origin_and_csrf():
            return

        path = self._clean_path()
        try:
            if path in ("/api/config", "/api/settings"):
                body = self._read_json_body(required=True)
                if body is None:
                    return
                updated = self.server.controller.update_config(body)
                self._send_json(HTTPStatus.OK, updated)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
        except ConfigError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except ControllerError as exc:
            self._send_json(exc.status_code, {"error": str(exc)})
        except Exception:
            logger.exception("Unhandled error on PUT %s", path)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Internal server error."},
            )

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._check_host():
            return
        if not self._check_mutating_origin_and_csrf():
            return
        if not self._reject_unexpected_body():
            return

        path = self._clean_path()
        try:
            if path == "/api/enrollment":
                self._send_json(HTTPStatus.OK, self.server.controller.reset_enrollment())
                return

            if path == "/api/snapshots":
                deleted = self.server.controller.clear_snapshots()
                self._send_json(HTTPStatus.OK, {"deleted": deleted})
                return

            if path.startswith("/api/snapshots/"):
                raw_name = path[len("/api/snapshots/") :]
                decoded_name = urllib.parse.unquote(raw_name)
                result = self.server.controller.delete_snapshot(decoded_name)
                self._send_json(HTTPStatus.OK, result)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
        except ControllerError as exc:
            self._send_json(exc.status_code, {"error": str(exc)})
        except Exception:
            logger.exception("Unhandled error on DELETE %s", path)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Internal server error."},
            )
