"""The request gate: Host (DNS rebinding) and Origin checks, CORS, the API key."""
import hmac
import http.client
import io
import ipaddress
import json
import re
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler

import mk_limits
from mk_anthropic import ANTHROPIC_ERRORS
from mk_log import log, one_line, plural


# ---- the request gate: Host (DNS rebinding) and Origin (other sites' web pages) checks, CORS for listed origins ----
HOST_NAME = r"(?:\[[0-9A-Za-z:._~%-]+\]|[0-9A-Za-z._~%!$&'()*+,;=-]+)"  # (a reg-name or a bracketed IPv6 address)
AUTHORITY_RE = re.compile(rf"({HOST_NAME})(?::([0-9]{{0,5}}))?")
ORIGIN_RE = re.compile(rf"([A-Za-z][A-Za-z0-9+.-]*)://({HOST_NAME})(?::([0-9]{{0,5}}))?/?")
DEFAULT_PORTS = {"http": 80, "https": 443}
CORS_METHODS = "GET, POST, OPTIONS"
CORS_MAX_AGE = 86400  # seconds a browser may keep a preflight's answer (every request is still checked)
# on every answer: only the server's own pages may embed one (no-cors loads: <img>, <script>, frames), and the browser
# takes its Content-Type as given
NO_EMBED_HEADERS = (("Cross-Origin-Resource-Policy", "same-origin"), ("X-Content-Type-Options", "nosniff"))
HEADER_LIST_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+(?:[ \t]*,[ \t]*[!#$%&'*+.^_`|~0-9A-Za-z-]+)*")


def is_ip(host):
    """host (as in a URL: IPv6 in brackets) is an IP address literal"""
    try:
        ipaddress.ip_address(host[1:-1] if host.startswith("[") and host.endswith("]") else host)
        return True
    except ValueError:
        return False


def parse_origin(origin):
    """(scheme, host, port) of an Origin header / --cors-origin value, lower case, port None for a scheme without a
    default one; None if it is not an origin ("null" -> ("null", "", None): only a listed "null" matches it)"""
    o = origin.strip()
    if o == "null":
        return "null", "", None
    m = ORIGIN_RE.fullmatch(o)
    if not m or (m.group(3) and int(m.group(3)) > 65535):
        return None
    scheme, host = m.group(1).lower(), m.group(2).lower()
    return scheme, host, int(m.group(3)) if m.group(3) else DEFAULT_PORTS.get(scheme)


def origin_key(origin):
    """the origin as browsers serialize it (scheme://host[:port], without the scheme's default port), or None"""
    p = parse_origin(origin)
    if p is None or p[0] == "null":
        return p and "null"
    scheme, host, port = p
    return f"{scheme}://{host}" + (f":{port}" if port is not None and port != DEFAULT_PORTS.get(scheme) else "")


class Gate:
    """Which requests the server answers (main sets HTTPServer.gate; without one, every request).
    Host: localhost, an IP address, the --host name or an --allow-host one (any port), or none (HTTP/1.0; an HTTP/1.1
    request without one is a 400 before the gate: GatedHandler.admit). A web page
    that points its own site's name at this machine (DNS rebinding) is refused: it would be same-origin with the server
    and could read the replies, /props and /metrics.
    Origin (browsers send it with every POST and every cross-site request): the server's own (Origin's host and port ==
    Host's, 80 without a port) or an --cors-origin one; pages of any other origin (other sites, another program's port
    on this machine, file: pages) get a 403, including the simple requests (a text/plain POST) a page may send without a
    preflight. Requests without an Origin are not from a web page (curl, the SDKs, agents) and are answered. An
    admitted origin gets CORS headers (GatedHandler).
    API key (--api-key): every request but a GET / HEAD of /health (/v1/health) and an OPTIONS (CORS preflight) must
    carry it (authorized)."""

    def __init__(self, host="127.0.0.1", allow_hosts=(), cors_origins=(), api_key=None):
        # (stripped as a client's is, so `set MK_API_KEY=abc ` in a .bat matches abc; a key of spaces only matches none)
        self.api_key = (api_key.strip() or api_key).encode() if api_key else None
        if api_key and not api_key.isascii():  # (header values arrive as latin-1, when a client sends them at all)
            raise ValueError("--api-key / MK_API_KEY: the key has a character that is not ASCII, which clients "
                             "cannot send in a header reliably (no request would match it): choose an ASCII key")
        names = [h.strip().lower().rstrip(".") for h in allow_hosts if h.strip()]
        self.any_host = "*" in names
        self.hosts = {"localhost"} | {h for h in names if h != "*"}
        host = (host or "").strip().lower().rstrip(".")
        if host and not is_ip(host):
            self.hosts.add(host)
        self.origins = set()
        for o in cors_origins:
            if not o.strip():
                continue
            if o.strip() == "*":
                raise ValueError("--cors-origin / MK_CORS_ORIGINS: list the origins to allow (any origin is not supported)")
            key = origin_key(o)
            if key is None:
                raise ValueError(f"--cors-origin / MK_CORS_ORIGINS: {o.strip()[:100]!r} is not an origin "
                                 f"(scheme://host[:port], e.g. http://localhost:5173)")
            self.origins.add(key)

    def check(self, headers):
        """(None, the origin to send CORS headers to, or None) for a request to answer; (the 403's message, None) for
        one to refuse"""
        hosts, auth = headers.get_all("Host") or [], None
        if len(hosts) > 1:
            return "more than one Host header", None
        if hosts:  # (its spaces and tabs only, as Transfer-Encoding's and Content-Length's: a VT or a NBSP is no Host)
            value = hosts[0].strip(" \t")
            m = AUTHORITY_RE.fullmatch(value)
            if not m:
                return f"bad Host header {value[:100]!r}", None
            name = m.group(1).lower().rstrip(".")
            auth = name, int(m.group(2)) if m.group(2) else None
            if not (self.any_host or is_ip(name) or name in self.hosts):
                return (f"Host {name[:100]} is not allowed (web pages must not reach the server under other names): "
                        f"start the server with --allow-host {name[:100]} (env MK_ALLOW_HOSTS) to accept it"), None
        origins = headers.get_all("Origin") or []
        if not origins:
            return None, None
        if len(origins) > 1:
            return "more than one Origin header", None
        origin, p = origins[0].strip(), parse_origin(origins[0])
        if p is not None and (origin_key(origin) in self.origins or self.same(p, auth)):
            return None, origin
        shown = origin_key(origin) if p is not None else repr(origin[:100])
        return (f"Origin {shown} is not allowed (requests from web pages of other origins are refused): start the server "
                f"with --cors-origin {shown} (env MK_CORS_ORIGINS) to accept it"), None

    def authorized(self, command, path, headers):
        """the request may be answered: no API key set, a GET / HEAD of /health or a CORS preflight (browsers send no
        credentials with those), or the key as `Authorization: Bearer <key>` (OpenAI's clients) or `x-api-key: <key>`
        (Anthropic's). Any other method on /health needs the key: a POST's body would be read for a 404"""
        if (self.api_key is None or command == "OPTIONS"
                or command in ("GET", "HEAD") and path.split("?")[0] in ("/health", "/v1/health")):
            return True
        auth = (headers.get("Authorization") or "").strip()
        given = [auth[7:].strip()] if auth[:7].lower() == "bearer " else []
        given.append((headers.get("x-api-key") or "").strip())
        return any(hmac.compare_digest(g.encode(), self.api_key) for g in given if g)

    @staticmethod
    def same(p, auth):
        """the origin p is the server's own: Host's name and port (80 when Host has none). The scheme does not matter:
        nothing else can serve pages on the server's port."""
        return auth is not None and p[2] is not None and p[1] == auth[0] and p[2] == (auth[1] or 80)


def error_object(path, code, message, kind, req_id=None):
    """the body of an error answered before a request's body is read (the gate's, the size and framing limits', the 503
    while the model loads), in the shape of the API it was sent to: Anthropic's for a request that has a req_id (its
    request_id; its type for the status where it has one: 413 request_too_large, 503 overloaded_error), the OpenAI
    Responses API's on /v1/responses (code a string or null), else llama-server's"""
    if req_id:
        return {"type": "error", "error": {"type": ANTHROPIC_ERRORS.get(code, kind), "message": message},
                "request_id": req_id}
    if path.startswith(("/v1/responses", "/responses")):
        return {"error": {"message": message, "type": kind, "param": None, "code": None}}
    return {"error": {"code": code, "message": message, "type": kind}}


def exposure_warning(host, api_key):
    """the startup warning for a listener other machines may reach with no API key; None when it is not one"""
    name = host.lower().rstrip(".").strip("[]")
    if api_key or name == "localhost":
        return None
    try:
        if ipaddress.ip_address(name).is_loopback:
            return None
    except ValueError:
        pass
    return (f"listening on {host} with no API key: anyone who can reach this port can use the model and read its "
            "replies. Set --api-key / MK_API_KEY, or listen on 127.0.0.1 only")


def any_host_warning(gate):
    """the startup warning for --allow-host '*' with no API key (the Host check is off, and nothing else stops a web
    page that rebinds its own name to this machine); None when it is not that"""
    if not gate.any_host or gate.api_key:
        return None
    return ("--allow-host '*' with no API key: any web page open in a browser that reaches this port can point its own "
            "name at it (DNS rebinding), then use the model and read its replies as a page of the server's own. Set "
            "--api-key / MK_API_KEY too, or list the host names to accept instead of '*'")


class BodyBudget:
    """the bytes of request bodies in memory, over all connections (MK_MAX_INFLIGHT_MB): a body counts as it arrives, not
    by the size it declares, until its request ends, and so does the reasoning a Responses request's encrypted_content
    inflates to and what the routes without generation make of theirs. It bounds the JSON parsed from them too (44 times
    the bytes at worst, measured: one-element arrays nested to JSON_DEPTH)"""

    def __init__(self, cap):
        self.cap, self.used, self.lock = cap, 0, threading.Lock()

    def charge(self, n, held=None):
        """True if n more bytes fit; they count from now. held: the bytes the caller holds already; one that holds all
        that is charged gets n past the cap too (a request alone is bounded by its own limits)"""
        with self.lock:
            if self.used + n > self.cap and self.used != held:
                return False
            self.used += n
            return True

    def release(self, n):
        with self.lock:
            self.used -= n


class RefusalLines:
    """the console lines of refused requests (HTTPServer.refusals): the first mk_limits.REFUSAL_LINES of every
    mk_limits.REFUSAL_WINDOW_S seconds are logged, then one line says the rest are counted; the first refusal after the
    window logs their number. A client looping refused requests cannot flood the console, its log file or the view's
    last 2,000 lines."""

    def __init__(self):
        self.lock, self.start, self.seen, self.hidden = threading.Lock(), None, 0, 0

    def __call__(self, text):
        most, window, now = mk_limits.REFUSAL_LINES, mk_limits.REFUSAL_WINDOW_S, time.monotonic()
        with self.lock:
            hidden = 0
            if self.start is None or now - self.start >= window:
                hidden, self.start, self.seen, self.hidden = self.hidden, now, 0, 0
            self.seen += 1
            if self.seen > most:
                self.hidden += 1
            seen = self.seen
        if hidden:
            log(f"{plural(hidden, 'more refused request')} not shown (over {most} in {window} s)")
        if seen <= most:
            log(text)
        if seen == most:
            log(f"{most} refused requests in {window} s: the next ones in this time are counted, not shown")


class RequestReader(io.RawIOBase):
    """a connection's reads, under the handler's rfile. MK_TIMEOUT_S limits each read, which a client sending a byte at a
    time never hits; this limits the whole arrival too: from a request's first byte until done(), at most `limit` seconds
    (0: no limit). Past it a TimeoutError, on which BaseHTTPRequestHandler closes the connection."""

    def __init__(self, sock, limit):
        self.sock, self.raw, self.limit = sock, sock.makefile("rb", 0), limit
        self.idle, self.deadline = sock.gettimeout(), None

    def readable(self):
        return True

    def readinto(self, b):
        try:
            if self.deadline is not None:
                left = self.deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("the request's deadline")
                self.sock.settimeout(left if self.idle is None else min(left, self.idle))
            n = self.raw.readinto(b)
        except TimeoutError:
            if self.deadline is not None:  # (not an idle keep-alive connection: that is routine)
                log("a request stalled or took too long to arrive (MK_TIMEOUT_S, MK_REQUEST_TIMEOUT_S): closing it")
            raise
        if n and self.limit and self.deadline is None:
            self.deadline = time.monotonic() + self.limit
        return n

    def done(self):
        """the request has arrived: the answer's writes and the next read have the plain timeout again"""
        if self.deadline is not None:
            self.deadline = None
            self.sock.settimeout(self.idle)

    def close(self):
        self.raw.close()
        super().close()


# a header field line (RFC 9112 5): a token, a colon, a value without CR, LF or NUL; LF alone ends a line too
FIELD_LINE = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+:[^\r\n\x00]*\r?\n")


class HeaderSectionTooLarge(Exception):
    """a request's header section is over mk_limits.HEADER_MAX_BYTES (GatedHandler.parse_request answers a 431)"""


class HeaderLines:
    """the handler's rfile while the stdlib parses a request's header section (http.client.parse_headers reads it by
    lines): keeps the lines for malformed(), and reads at most mk_limits.HEADER_MAX_BYTES of them in all (the stdlib
    bounds each line and their number only), then raises HeaderSectionTooLarge"""

    def __init__(self, f, lines):
        self.f, self.lines, self.left = f, lines, mk_limits.HEADER_MAX_BYTES

    def readline(self, size=-1):
        n = self.left + 1 if size is None or size < 0 else min(size, self.left + 1)
        line = self.f.readline(n)
        self.left -= len(line)
        if self.left < 0:
            raise HeaderSectionTooLarge()
        self.lines.append(line)
        return line


def malformed(lines):
    """a request's header section (its lines as read, the empty one that ends it last) has a line that is no field
    line. The stdlib parser drops such a line and every line after it (a Content-Length or an Origin there goes
    unseen), splits a line at a bare CR (`X: a<CR>Content-Length: 5` is two fields), joins a folded one (obs-fold),
    skips a "From " line: a reverse proxy in front may read any of them otherwise (request smuggling)"""
    return any(not FIELD_LINE.fullmatch(ln) for ln in lines[:-1])


class Fields(http.client.HTTPMessage):
    """a request's header fields. The stdlib parses them as an e-mail's, and at a multipart Content-Type goes on to its
    MIME parameters, before the gate has seen the request: some raise, and 64 KiB of them take a second. A header section
    has no body parts: to the parser every one is plain text (nothing here reads the type; the field itself stays)"""

    def get_content_type(self):
        return "text/plain"


class GatedHandler(BaseHTTPRequestHandler):
    """the handlers' base: the server's Gate decides on each request before it is handled (and before a 100 Continue);
    a refused one gets a 403 and the connection closes (its body is not read). An admitted browser origin gets
    Access-Control-Allow-Origin + Vary: Origin on every response (errors and event streams too), and its CORS preflights
    (OPTIONS) are answered. A request with a body its handler does not read (any method but POST: a GET, an OPTIONS)
    is answered with Connection: close and the connection closes, so that the body is not taken for the next request
    (behind a proxy: a smuggled one)."""
    protocol_version = "HTTP/1.1"
    server_version = "mk-server"  # (the Server header, without the stdlib's Python version: version_string)
    MessageClass = Fields
    cors = None  # the request's admitted Origin: CORS headers on the response
    admitted = None  # the gate's verdict on the request (None: not asked yet)
    BODY_METHODS = ("POST",)  # the methods whose handlers read the request body
    # the request's body may be read otherwise by a proxy in front (one its handler does not read; a Transfer-Encoding
    # in an HTTP/1.0 request, RFC 9112 6.1: faulty framing to an HTTP/1.0 proxy): the response closes the connection
    unread = False
    path = ""  # the request's target ("" until its request line is parsed)
    headers = None  # its header fields (None until they are parsed)
    req_id = None  # the request's id, once an answer in Anthropic's shape needs it (anthropic_id)

    def log_message(self, *a):
        pass

    def refused(self, text):
        """a refused request's console line: through the server's RefusalLines (HTTPServer.refusals) when it has them"""
        (getattr(getattr(self, "server", None), "refusals", None) or log)(text)

    def version_string(self):
        return self.server_version

    def anthropic_api(self):
        """the request is one to Anthropic's API, whose answers have a request-id: a /v1/messages path, or a GET of
        /v1/models with the anthropic-version header, which Anthropic's clients send"""
        return self.path.startswith("/v1/messages") or (
            self.path.startswith("/v1/models") and self.command in ("GET", "HEAD")
            and bool(self.headers and self.headers.get("anthropic-version")))

    def anthropic_id(self):
        """the request's id as Anthropic's API gives it: the request-id header (end_headers), an error's request_id"""
        if self.req_id is None:
            self.req_id = "req_" + uuid.uuid4().hex
        return self.req_id

    def early_error(self, path, code, message, kind):
        """error_object with the request's id where its shape has one"""
        return error_object(path, code, message, kind, self.anthropic_id() if self.anthropic_api() else None)

    def send_error(self, code, message=None, explain=None):
        """the stdlib's own errors (a malformed request line 400, one over 64 KiB 414, a header line over 64 KiB or more
        than 100 of them 431, a method without a handler 501, HTTP/2 or later 505) as the server's other refusals:
        JSON (refuse), not Python's HTML page. A request line refused before its version was read (a bad or HTTP/2+
        version, a malformed line) gets a status line and headers as on Python 3.13+: 3.12 still takes it for HTTP/0.9
        then, whose answers have neither"""
        # (parse_request sets command once the request line has passed its checks)
        if getattr(self, "command", None) is None and getattr(self, "request_version", "") == "HTTP/0.9":
            self.request_version = ""
        code, text = int(code), message or self.responses.get(code, ("error",))[0]  # (code: an HTTPStatus)
        self.refuse(code, f"{text}: {explain}" if explain else text,
                    "invalid_request_error" if code < 500 else "not_supported")

    def setup(self):
        super().setup()
        try:  # (a stream's small events go out as they are written, not held for the client's delayed ACK: Nagle)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for name, v in (("TCP_KEEPIDLE", mk_limits.KEEPALIVE_IDLE_S), ("TCP_KEEPINTVL", mk_limits.KEEPALIVE_EVERY_S),
                            ("TCP_KEEPCNT", mk_limits.KEEPALIVE_PROBES)):
                if hasattr(socket, name):
                    self.connection.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), v)
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except OSError:  # (not a TCP socket)
            pass
        self.rfile.close()
        self.reader = RequestReader(self.connection, mk_limits.REQUEST_TIMEOUT_S)
        self.rfile = io.BufferedReader(self.reader)

    def handle_one_request(self):
        self.cors = self.admitted = self.req_id = self.headers = None
        self.unread, self.path = False, ""
        super().handle_one_request()
        self.reader.done()

    header_lines = ()  # the request's header section as read (parse_request)

    def parse_request(self):
        self.header_lines = []
        rfile, self.rfile = self.rfile, HeaderLines(self.rfile, self.header_lines)
        try:  # (super() reads the header section, and may call handle_expect_100 -> admit)
            parsed = super().parse_request()
        except HeaderSectionTooLarge:  # (before the gate: none of it was parsed)
            self.refuse(431, f"the request's header section is over {mk_limits.HEADER_MAX_BYTES:,} bytes")
            return False
        finally:
            self.rfile = rfile
        # (Python 3.13+ leaves an HTTP/0.9 request's headers a dict, none read: 3.12's empty header block instead)
        if parsed and not hasattr(self.headers, "get_all"):
            self.headers = self.MessageClass()
        if not (parsed and self.admit()):
            return False
        self.unread = (self.command not in self.BODY_METHODS and self.has_body()
                       or self.request_version == "HTTP/1.0" and bool(self.headers.get_all("Transfer-Encoding")))
        if self.command not in self.BODY_METHODS:
            self.reader.done()
        return True

    def has_body(self):
        """the request declares a body: a Transfer-Encoding, or a Content-Length other than 0 (each one: "0" then "80"
        is a body)"""
        cl = [v.strip(" \t") for v in self.headers.get_all("Content-Length") or []]
        return bool(self.headers.get_all("Transfer-Encoding") or any(v != "0" for v in cl))

    def admit(self):
        """True if the gate lets the request through (asked once per request); else it is answered with a 400 (a
        malformed header section, an HTTP/1.1 request without a Host header: RFC 9112 3.2), a 403 (host, origin) or a
        401 (API key)"""
        if self.admitted is None:
            gate = getattr(self.server, "gate", None)
            why, self.cors = gate.check(self.headers) if gate else (None, None)
            code, kind = 403, "permission_error"
            if malformed(self.header_lines):
                why, self.cors = "malformed header section (a line that is not a header field, or a folded one)", None
                code, kind = 400, "invalid_request_error"
            # (HTTP/1.1 and later as the stdlib compares versions: parse_request has checked the version's form)
            elif (not self.headers.get_all("Host")
                  and tuple(int(n) for n in self.request_version.partition("/")[2].split(".")) >= (1, 1)):
                why, self.cors = "an HTTP/1.1 request needs a Host header (RFC 9112 3.2)", None
                code, kind = 400, "invalid_request_error"
            elif why is None and gate and not gate.authorized(self.command, self.path, self.headers):
                why = "invalid or missing API key (the server was started with --api-key / MK_API_KEY)"
                code, kind = 401, "authentication_error"
            self.admitted = why is None
            if why:
                self.refuse(code, why, kind, [("WWW-Authenticate", "Bearer")] if code == 401 else ())
        return self.admitted

    def refuse(self, code, message, kind="invalid_request_error", headers=()):
        """answers the request with an error before its body is read and closes the connection: logged, the body in the
        shape of the API of its path (error_object: the path is known from the request line), none for a HEAD"""
        path = self.path.split("?")[0]
        self.refused(f"{one_line(self.command or '', 40)} {one_line(path, 200)} -> {code}: {one_line(message)}")
        data = json.dumps(self.early_error(path, code, message, kind)).encode()
        self.send_response(code)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    sent_code = 0  # the status of the response being sent (send_response_only)

    def send_response_only(self, code, message=None):
        self.sent_code = int(code)
        super().send_response_only(code, message)

    def end_headers(self):
        if self.sent_code >= 200:  # (not on a 100 Continue: the answer follows it)
            if self.anthropic_api():
                self.send_header("request-id", self.anthropic_id())
            # (a web page of another origin cannot load an answer as an image, a script or a frame, nor tell its status
            # from such a load (is the model busy?); the listed origins' CORS fetches are not such loads)
            for k, v in NO_EMBED_HEADERS:
                self.send_header(k, v)
        if self.cors:
            self.send_header("Access-Control-Allow-Origin", self.cors)
            self.send_header("Vary", "Origin")
        if self.unread and not self.close_connection:  # (send_header sets close_connection: once)
            self.send_header("Connection", "close")
        super().end_headers()

    def do_OPTIONS(self):
        """a CORS preflight of an admitted origin (the others got the gate's 403): the methods, the headers it asked for
        and how long it may keep the answer; any other OPTIONS: the methods"""
        headers = [("Allow", CORS_METHODS)]
        if self.cors and self.headers.get("Access-Control-Request-Method"):
            headers += [("Access-Control-Allow-Methods", CORS_METHODS), ("Access-Control-Max-Age", str(CORS_MAX_AGE))]
            want = (self.headers.get("Access-Control-Request-Headers") or "").strip()
            if want and HEADER_LIST_RE.fullmatch(want):
                headers.append(("Access-Control-Allow-Headers", want))
            if (self.headers.get("Access-Control-Request-Private-Network") or "").strip().lower() == "true":
                headers.append(("Access-Control-Allow-Private-Network", "true"))  # (Chrome: a public page to this machine)
        self.send_response(200)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", "0")
        self.end_headers()
