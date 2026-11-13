"""chat.deepseek.com, the consumer web chat, as a resume provider.

Drives the private API the site's own frontend uses, signed in as the user
through the `userToken` the site keeps in localStorage. One reply is:

  1. POST /api/v0/chat_session/create        a fresh chat session
  2. POST /api/v0/chat/create_pow_challenge  a proof-of-work challenge
  3. POST /api/v0/chat/completion            the reply, an SSE stream of JSON
     patches, carrying the solved challenge in x-ds-pow-response
  4. POST /api/v0/chat/continue              only when the reply stopped
     INCOMPLETE (the output-length cut); same session and PoW
  5. POST /api/v0/chat_session/delete        keeps the user's history clean

None of it is a documented API, and the account is the user's own: a ban
costs them their chat history. So every reply goes through one process-wide
RateGovernor that allows a single request in flight, spaces replies apart,
caps them per hour and per day, and stops calling altogether after any sign
of throttling, a WAF challenge, or a rejected token.

The API paths answer JSON without a WAF cookie (probed 2026-09-27: an
unauthenticated create returns HTTP 200 {"code":40002,"msg":"Missing Token"});
only the HTML pages sit behind the AWS WAF challenge. curl_cffi's Chrome
fingerprint is kept anyway so the TLS handshake matches the browser headers.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Iterator, Protocol, cast

from .deepseek_pow import PowChallenge, pow_response_header

if TYPE_CHECKING:
    from curl_cffi.requests import BrowserTypeLiteral

#: What a build reports as the model: the web chat picks its own (model_type
#: "default"), so there is no model id to name.
MODEL_LABEL = "deepseek-web"

BASE_URL = "https://chat.deepseek.com"
CREATE_SESSION_PATH = "/api/v0/chat_session/create"
POW_CHALLENGE_PATH = "/api/v0/chat/create_pow_challenge"
COMPLETION_PATH = "/api/v0/chat/completion"
CONTINUE_PATH = "/api/v0/chat/continue"
DELETE_SESSION_PATH = "/api/v0/chat_session/delete"

# The web frontend's own client headers. The user agent is left to curl_cffi's
# impersonation so it agrees with the TLS fingerprint.
CLIENT_HEADERS = {
    "accept": "*/*",
    "accept-language": "en-US,en;q=0.9",
    "content-type": "application/json",
    "origin": BASE_URL,
    "referer": f"{BASE_URL}/",
    "x-app-version": "20241129.1",
    "x-client-locale": "en_US",
    "x-client-platform": "web",
    "x-client-version": "1.7.0",
}

#: Continue rounds allowed after an INCOMPLETE reply. A resume reply is a few
#: thousand tokens; needing more than this means something else is wrong.
MAX_CONTINUE_ROUNDS = 3

# --- pacing -----------------------------------------------------------------
# DeepSeek publishes no limits for the web chat (the API docs call its own
# limiting "dynamic"), so these sit well inside what one person typing does.
#: Seconds between the starts of two replies.
MIN_INTERVAL_SECONDS = 10.0
#: Replies (continue rounds included) per rolling hour and rolling day.
HOURLY_CAP = 30
DAILY_CAP = 200
#: How long a call may queue for the in-flight slot before the chain moves on.
MAX_QUEUE_WAIT_SECONDS = 45.0
#: Pauses after the server pushes back. Nothing is sent while paused.
THROTTLE_PAUSE_SECONDS = 15 * 60
WAF_PAUSE_SECONDS = 30 * 60
#: Consecutive plain failures back off from the second one: 60s, 120s, ... 15m.
FAILURE_BACKOFF_BASE_SECONDS = 60.0
FAILURE_BACKOFF_MAX_SECONDS = 15 * 60

AUTH_ERROR_CODES = frozenset({40001, 40002, 40003})
_THROTTLE_HINT = re.compile(r"rate.?limit|too many|too frequent|frequen|频繁|过多|限流", re.IGNORECASE)
_BUSY_HINT = re.compile(r"busy|繁忙", re.IGNORECASE)
_AUTH_HINT = re.compile(r"token|unauthori[sz]ed|not login|login required|expired|jwt|未登录|令牌", re.IGNORECASE)


class DeepSeekWebError(RuntimeError):
    """Any failed reply. Subclasses say how the governor should react."""


class DeepSeekWebAuthError(DeepSeekWebError):
    """The token was refused; nothing more is sent until it changes."""


class DeepSeekWebRateLimited(DeepSeekWebError):
    """The server pushed back. The message always contains "rate limit", which
    is what listing._provider_pass keys its own cooldown on."""


class DeepSeekWebBlocked(DeepSeekWebError):
    """A WAF challenge page came back instead of JSON."""


class DeepSeekWebContentFilter(DeepSeekWebError):
    """The reply was withheld by DeepSeek's content filter. Not the account's
    fault, so it costs no backoff."""


class DeepSeekWebRefused(DeepSeekWebError):
    """The governor declined to send anything (paused, capped, or busy)."""


def normalize_token(raw: str | None) -> str:
    """The bearer token from whatever the user pasted.

    localStorage.userToken is JSON ({"value": "...", "__version": "0"}); both
    the whole JSON and its bare value are accepted, with or without "Bearer".
    """
    token = (raw or "").strip()
    if token.startswith("{"):
        try:
            token = str(json.loads(token).get("value") or "").strip()
        except (ValueError, AttributeError):
            token = ""
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    return token


def _fingerprint(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()[:16]


# --- the reply stream ---------------------------------------------------------


class ReplyStream:
    """Folds the completion SSE stream into the reply it describes.

    Data lines are JSON patches against one `response` object:

        {"v": {"response": {...}}}                              a whole snapshot
        {"p": "response/fragments/-1/content", "o": "APPEND", "v": "tok"}
        {"v": "tok"}                              same path and op as the line before
        {"p": "response", "o": "BATCH", "v": [{"p": "status", "v": "FINISHED"}]}

    Omitted `p` and `o` carry over from the previous patch (most token lines are
    a bare {"v": "..."}), `-1` is a list's last element, and BATCH items are
    SETs relative to the batch path. Named events (ready, update_session,
    title, close, finish) are metadata; `ready` carries the
    response_message_id that continue needs. A continue stream opens with a
    fresh snapshot restating everything so far, so replacing the root on a
    snapshot keeps rounds consistent.
    """

    def __init__(self) -> None:
        self.root: dict[str, Any] = {}
        self.response_message_id: int | None = None
        self.error: dict[str, Any] | None = None
        self._event: str | None = None
        self._path: str | None = None
        self._op: str | None = None

    def start_round(self) -> None:
        """Forget the carried-over path/op before a continue stream."""
        self._event = self._path = self._op = None

    def feed(self, line: str) -> None:
        line = line.rstrip("\r")
        if not line:
            self._event = None
            return
        if line.startswith(":"):
            return
        if line.startswith("event:"):
            self._event = line[6:].strip()
            return
        if not line.startswith("data:"):
            return
        data = line[5:].strip()
        if not data or data == "[DONE]":
            return
        try:
            payload = json.loads(data)
        except ValueError:
            return
        if not isinstance(payload, dict):
            return
        if self._event and self._event != "message":
            if self._event == "ready":
                self._note_message_id(payload.get("response_message_id"))
            return
        if "v" not in payload:
            if payload.get("code") or payload.get("msg") or payload.get("error"):
                self.error = payload
            return
        self._apply(payload)

    # -- reading the folded state --

    @property
    def response(self) -> dict[str, Any]:
        response = self.root.get("response")
        return response if isinstance(response, dict) else {}

    @property
    def status(self) -> str:
        return str(self.response.get("status") or "")

    @property
    def text(self) -> str:
        return self._fragment_text({"RESPONSE"}, fallback_key="content")

    @property
    def tip_text(self) -> str:
        return self._fragment_text({"TIP", "NOTICE", "ERROR"})

    @property
    def needs_continue(self) -> bool:
        status = self.status.upper()
        if status in {"FINISHED", "CONTENT_FILTER"}:
            return False
        return status in {"INCOMPLETE", "AUTO_CONTINUE"} or self.response.get("auto_continue") is True

    def _fragment_text(self, kinds: set[str], fallback_key: str | None = None) -> str:
        fragments = self.response.get("fragments")
        if isinstance(fragments, list):
            return "".join(
                str(f.get("content") or "")
                for f in fragments
                if isinstance(f, dict) and str(f.get("type") or "").upper() in kinds
            )
        value = self.response.get(fallback_key) if fallback_key else None
        return value if isinstance(value, str) else ""

    def _note_message_id(self, value: Any) -> None:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            self.response_message_id = value

    # -- applying patches --

    def _apply(self, patch: dict[str, Any]) -> None:
        value = patch["v"]
        if "p" not in patch and isinstance(value, dict) and "response" in value:
            self.root = value
            self._path, self._op = None, "SET"
            self._note_message_id(self.response.get("message_id"))
            return
        path = patch["p"] if "p" in patch else self._path
        op = patch.get("o") or self._op
        if path is None:
            return
        path = str(path).strip("/")
        is_batch = op == "BATCH" or (
            isinstance(value, list)
            and bool(value)
            and all(isinstance(item, dict) and "p" in item and "v" in item for item in value)
        )
        if is_batch:
            for item in value if isinstance(value, list) else []:
                if isinstance(item, dict) and "p" in item:
                    sub_path = f"{path}/{str(item['p']).strip('/')}" if path else str(item["p"])
                    self._write(sub_path, str(item.get("o") or "SET"), item.get("v"))
            self._path, self._op = path, "BATCH"
            return
        if op not in {"SET", "APPEND"}:
            op = "SET"
        self._write(path, op, value)
        self._path, self._op = path, op

    def _write(self, path: str, op: str, value: Any) -> None:
        parts = [part for part in path.split("/") if part]
        if not parts:
            if op == "SET" and isinstance(value, dict):
                self.root = value
            return
        node: Any = self.root
        for part in parts[:-1]:
            node = _child(node, part)
            if node is None:
                return
        key = parts[-1]
        if op == "APPEND":
            current = _get(node, key)
            if isinstance(current, str) and isinstance(value, str):
                _set(node, key, current + value)
                return
            if isinstance(current, list):
                current.extend(value if isinstance(value, list) else [value])
                return
        _set(node, key, value)


def _index(items: list, part: str) -> int | None:
    try:
        index = int(part)
    except ValueError:
        return None
    if index < 0:
        index += len(items)
    return index if 0 <= index < len(items) else None


def _child(node: Any, part: str) -> Any:
    if isinstance(node, dict):
        child = node.get(part)
        if not isinstance(child, (dict, list)):
            child = node[part] = {}
        return child
    if isinstance(node, list):
        index = _index(node, part)
        return node[index] if index is not None else None
    return None


def _get(node: Any, key: str) -> Any:
    if isinstance(node, dict):
        return node.get(key)
    if isinstance(node, list):
        index = _index(node, key)
        return node[index] if index is not None else None
    return None


def _set(node: Any, key: str, value: Any) -> None:
    if isinstance(node, dict):
        node[key] = value
    elif isinstance(node, list):
        index = _index(node, key)
        if index is not None:
            node[index] = value


# --- pacing -----------------------------------------------------------------


class RateGovernor:
    """Process-wide pacing for one DeepSeek account.

    A single request is in flight at a time, reply starts are MIN_INTERVAL
    apart, and a rolling hour/day may hold at most HOURLY_CAP/DAILY_CAP starts.
    When the server pushes back (a throttle message, a 429, a WAF page) every
    call is refused locally for the pause, so no request reaches DeepSeek
    until it is over; a refused token is refused until the token changes.
    Refusals are instant, so the provider chain moves straight on to the next
    provider instead of waiting.
    """

    def __init__(
        self,
        *,
        min_interval: float = MIN_INTERVAL_SECONDS,
        hourly_cap: int = HOURLY_CAP,
        daily_cap: int = DAILY_CAP,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval = min_interval
        self.hourly_cap = hourly_cap
        self.daily_cap = daily_cap
        self._clock = clock
        self._sleep = sleep
        self._in_flight = threading.Lock()
        self._state = threading.Lock()
        self._starts: deque[float] = deque()
        self._last_start: float | None = None
        self._paused_until = 0.0
        self._pause_reason = ""
        self._failures = 0
        self._rejected_token: str | None = None

    @contextmanager
    def slot(self, token: str, max_wait: float) -> Iterator[None]:
        """Hold the in-flight slot for one reply, or raise DeepSeekWebRefused."""
        self._check_open(token)
        if not self._in_flight.acquire(timeout=max(0.0, max_wait)):
            raise DeepSeekWebRefused(f"another deepseek-web reply still in flight after {max_wait:.0f}s")
        try:
            self._check_open(token)
            if self._last_start is not None:
                wait = self._last_start + self.min_interval - self._clock()
                if wait > max_wait:
                    raise DeepSeekWebRefused(f"next deepseek-web slot is {wait:.0f}s away")
                if wait > 0:
                    self._sleep(wait)
            self.record_start()
            yield
        finally:
            self._in_flight.release()

    def record_start(self) -> None:
        """Count one reply against the caps (the slot counts its own; continue
        rounds call this for theirs)."""
        with self._state:
            now = self._clock()
            self._last_start = now
            self._starts.append(now)

    def _check_open(self, token: str) -> None:
        with self._state:
            now = self._clock()
            if self._rejected_token is not None and self._rejected_token == _fingerprint(token):
                raise DeepSeekWebRefused("deepseek-web token was rejected; update DEEPSEEK_WEB_TOKEN")
            if now < self._paused_until:
                raise DeepSeekWebRefused(
                    f"deepseek-web paused {self._paused_until - now:.0f}s more after {self._pause_reason}"
                )
            while self._starts and now - self._starts[0] >= 86_400:
                self._starts.popleft()
            last_hour = sum(1 for start in self._starts if now - start < 3_600)
            if last_hour >= self.hourly_cap:
                raise DeepSeekWebRefused(f"deepseek-web local cap of {self.hourly_cap} replies/hour reached")
            if len(self._starts) >= self.daily_cap:
                raise DeepSeekWebRefused(f"deepseek-web local cap of {self.daily_cap} replies/day reached")

    def note_success(self) -> None:
        with self._state:
            self._failures = 0

    def note_failure(self) -> None:
        with self._state:
            self._failures += 1
            if self._failures >= 2:
                pause = min(
                    FAILURE_BACKOFF_BASE_SECONDS * 2 ** (self._failures - 2),
                    FAILURE_BACKOFF_MAX_SECONDS,
                )
                self._pause(pause, f"{self._failures} failures in a row")

    def note_throttled(self) -> None:
        with self._state:
            self._pause(THROTTLE_PAUSE_SECONDS, "a rate limit")

    def note_blocked(self) -> None:
        with self._state:
            self._pause(WAF_PAUSE_SECONDS, "a WAF challenge")

    def note_token_rejected(self, token: str) -> None:
        with self._state:
            self._rejected_token = _fingerprint(token)

    def _pause(self, seconds: float, reason: str) -> None:
        until = self._clock() + seconds
        if until > self._paused_until:
            self._paused_until = until
            self._pause_reason = reason


# --- transport ----------------------------------------------------------------


class HttpResponse(Protocol):
    status_code: int
    headers: Any

    def iter_content(self, chunk_size: int | None = None) -> Iterator[bytes]: ...

    def close(self) -> None: ...


class CurlTransport:
    """POSTs through one curl_cffi session with Chrome's TLS fingerprint.

    The session keeps cookies between calls like a browser tab would. It is not
    thread-safe, which the governor's single in-flight slot makes moot.
    """

    def __init__(self, base_url: str = BASE_URL, impersonate: str = "chrome") -> None:
        from curl_cffi import requests as curl_requests

        self.base_url = base_url.rstrip("/")
        self._session = curl_requests.Session(impersonate=cast("BrowserTypeLiteral", impersonate))

    def post(self, path: str, headers: dict[str, str], body: dict[str, Any], *, timeout: float) -> HttpResponse:
        return self._session.post(
            self.base_url + path, headers=headers, json=body, timeout=timeout, stream=True
        )


def _read_body(response: HttpResponse, deadline: float, clock: Callable[[], float]) -> bytes:
    chunks = []
    for chunk in response.iter_content():
        chunks.append(chunk)
        if clock() > deadline:
            raise DeepSeekWebError("deepseek-web response did not finish before the deadline")
    return b"".join(chunks)


def _raise_for_envelope(op: str, status: int, raw: bytes) -> dict[str, Any]:
    """biz_data from a {"code","msg","data":{"biz_code","biz_msg","biz_data"}}
    envelope, or the error the envelope describes."""
    if status == 429:
        raise DeepSeekWebRateLimited(f"{op}: HTTP 429 rate limit")
    text = raw.decode("utf-8", "replace")
    try:
        payload = json.loads(text)
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        if status in {202, 403, 405} or "<html" in text[:2000].lower():
            raise DeepSeekWebBlocked(f"{op}: HTTP {status} WAF challenge page instead of JSON")
        raise DeepSeekWebError(f"{op}: HTTP {status} non-JSON response {text[:120]!r}")
    return _raise_for_payload(op, status, payload)


def _raise_for_payload(op: str, status: int, payload: dict[str, Any]) -> dict[str, Any]:
    data = _got if isinstance(_got := payload.get("data"), dict) else {}
    code = payload.get("code")
    biz_code = data.get("biz_code")
    msg = str(payload.get("msg") or "")
    biz_msg = str(data.get("biz_msg") or "")
    error = payload.get("error")
    error_msg = str((error.get("message") if isinstance(error, dict) else error) or "")
    detail = (biz_msg or msg or error_msg or f"HTTP {status}").strip()
    if status == 401 or code in AUTH_ERROR_CODES or biz_code in AUTH_ERROR_CODES:
        raise DeepSeekWebAuthError(f"{op}: token rejected ({code or biz_code or status} {detail}); refresh DEEPSEEK_WEB_TOKEN")
    failed = status >= 400 or bool(code) or bool(biz_code) or bool(error)
    if not failed:
        biz_data = data.get("biz_data")
        return biz_data if isinstance(biz_data, dict) else {}
    where = f"{op}: {code or biz_code or status} {detail}"
    if code == 429 or biz_code == 429 or _THROTTLE_HINT.search(detail):
        raise DeepSeekWebRateLimited(f"{where} (rate limit)")
    if _AUTH_HINT.search(detail):
        raise DeepSeekWebAuthError(f"{where}; refresh DEEPSEEK_WEB_TOKEN")
    if _BUSY_HINT.search(detail) or status in {502, 503, 504}:
        raise DeepSeekWebError(f"{where} (overloaded)")
    raise DeepSeekWebError(where)


# --- the client ---------------------------------------------------------------


class DeepSeekWebClient:
    def __init__(
        self,
        transport: Any | None = None,
        governor: RateGovernor | None = None,
        *,
        solve_pow: Callable[[PowChallenge], str] = pow_response_header,
        clock: Callable[[], float] = time.monotonic,
        max_queue_wait: float = MAX_QUEUE_WAIT_SECONDS,
    ) -> None:
        self._transport = transport
        self.governor = governor or RateGovernor(clock=clock)
        self._solve_pow = solve_pow
        self._clock = clock
        self._max_queue_wait = max_queue_wait

    @property
    def transport(self) -> Any:
        if self._transport is None:
            self._transport = CurlTransport()
        return self._transport

    def complete(self, token: str | None, prompt: str, timeout_seconds: float) -> str:
        """The reply to `prompt` in a fresh chat, within `timeout_seconds` overall."""
        token = normalize_token(token)
        if not token:
            raise DeepSeekWebAuthError("deepseek-web: no token configured (DEEPSEEK_WEB_TOKEN)")
        deadline = self._clock() + float(timeout_seconds)
        with self.governor.slot(token, min(self._max_queue_wait, max(0.0, deadline - self._clock()) / 4)):
            try:
                text = self._exchange(token, prompt, deadline)
            except DeepSeekWebAuthError:
                self.governor.note_token_rejected(token)
                raise
            except DeepSeekWebRateLimited:
                self.governor.note_throttled()
                raise
            except DeepSeekWebBlocked:
                self.governor.note_blocked()
                raise
            except DeepSeekWebContentFilter:
                raise
            except Exception:
                self.governor.note_failure()
                raise
            self.governor.note_success()
            return text

    def _headers(self, token: str) -> dict[str, str]:
        return {**CLIENT_HEADERS, "authorization": f"Bearer {token}"}

    def _remaining(self, deadline: float, op: str) -> float:
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise DeepSeekWebError(f"{op}: deadline passed before the request was sent")
        return remaining

    def _post_json(self, op: str, path: str, headers: dict[str, str], body: dict[str, Any], deadline: float) -> dict[str, Any]:
        response = self.transport.post(path, headers, body, timeout=self._remaining(deadline, op))
        try:
            raw = _read_body(response, deadline, self._clock)
        finally:
            response.close()
        return _raise_for_envelope(op, response.status_code, raw)

    def _exchange(self, token: str, prompt: str, deadline: float) -> str:
        headers = self._headers(token)
        created = self._post_json("create session", CREATE_SESSION_PATH, headers, {"character_id": None}, deadline)
        session_id = created.get("id") or (created.get("chat_session") or {}).get("id")
        if not isinstance(session_id, str) or not session_id:
            raise DeepSeekWebError("create session: no session id in the response")
        try:
            return self._reply(headers, session_id, prompt, deadline)
        finally:
            self._delete_session(headers, session_id)

    def _reply(self, headers: dict[str, str], session_id: str, prompt: str, deadline: float) -> str:
        challenge = self._post_json(
            "pow challenge", POW_CHALLENGE_PATH, headers, {"target_path": COMPLETION_PATH}, deadline
        ).get("challenge")
        if not isinstance(challenge, dict):
            raise DeepSeekWebError("pow challenge: no challenge in the response")
        signed = {**headers, "x-ds-pow-response": self._solve_pow(PowChallenge.from_payload(challenge))}

        state = ReplyStream()
        self._stream("completion", COMPLETION_PATH, signed, {
            "chat_session_id": session_id,
            "parent_message_id": None,
            "model_type": "default",
            "prompt": prompt,
            "ref_file_ids": [],
            "thinking_enabled": False,
            "search_enabled": False,
            "preempt": False,
        }, state, deadline)

        rounds = 0
        while state.needs_continue:
            if rounds >= MAX_CONTINUE_ROUNDS:
                raise DeepSeekWebError(f"completion: still {state.status} after {rounds} continue rounds")
            if state.response_message_id is None:
                raise DeepSeekWebError("completion: INCOMPLETE reply without a response_message_id to continue")
            rounds += 1
            self.governor.record_start()
            state.start_round()
            self._stream("continue", CONTINUE_PATH, signed, {
                "chat_session_id": session_id,
                "message_id": state.response_message_id,
                "fallback_to_resume": True,
            }, state, deadline)

        status = state.status.upper()
        if status == "CONTENT_FILTER":
            raise DeepSeekWebContentFilter("completion: reply withheld by DeepSeek's content filter")
        text = state.text.strip()
        if status != "FINISHED":
            raise DeepSeekWebError(f"completion: stream ended with status {status or 'unknown'} ({len(text)} chars)")
        if not text:
            tip = state.tip_text.strip()
            if tip:
                _raise_for_payload("completion", 200, {"code": -1, "msg": tip})
            raise DeepSeekWebError("completion: FINISHED with an empty reply")
        return text

    def _stream(
        self, op: str, path: str, headers: dict[str, str], body: dict[str, Any],
        state: ReplyStream, deadline: float,
    ) -> None:
        response = self.transport.post(path, headers, body, timeout=self._remaining(deadline, op))
        try:
            content_type = str(response.headers.get("content-type") or "")
            if response.status_code != 200 or "text/event-stream" not in content_type:
                # Refusals (bad token, bad PoW, throttling) come back as a JSON
                # envelope, usually with HTTP 200.
                _raise_for_envelope(op, response.status_code, _read_body(response, deadline, self._clock))
                raise DeepSeekWebError(f"{op}: expected an event stream, got {content_type or 'no content type'}")
            buffer = b""
            for chunk in response.iter_content():
                buffer += chunk
                *lines, buffer = buffer.split(b"\n")
                for line in lines:
                    state.feed(line.decode("utf-8", "replace"))
                if self._clock() > deadline:
                    raise DeepSeekWebError(f"{op}: reply not finished before the deadline ({len(state.text)} chars so far)")
            if buffer:
                state.feed(buffer.decode("utf-8", "replace"))
        finally:
            response.close()
        if state.error is not None and not state.text:
            _raise_for_payload(op, 200, {"code": -1, **state.error})

    def _delete_session(self, headers: dict[str, str], session_id: str) -> None:
        """Best effort: a leftover chat in the user's sidebar is not worth a failure."""
        try:
            response = self.transport.post(
                DELETE_SESSION_PATH, headers, {"chat_session_id": session_id}, timeout=10
            )
            response.close()
        except Exception:
            pass


_DEFAULT_CLIENT: DeepSeekWebClient | None = None
_DEFAULT_CLIENT_LOCK = threading.Lock()


def default_client() -> DeepSeekWebClient:
    """The one client (and so the one governor) every caller in the process shares."""
    global _DEFAULT_CLIENT
    with _DEFAULT_CLIENT_LOCK:
        if _DEFAULT_CLIENT is None:
            _DEFAULT_CLIENT = DeepSeekWebClient()
        return _DEFAULT_CLIENT


def generate(token: str | None, prompt: str, timeout_seconds: float) -> str:
    return default_client().complete(token, prompt, timeout_seconds)
