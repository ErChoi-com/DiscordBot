"""chat.deepseek.com provider: stream folding, error mapping, pacing, and the
whole exchange over real HTTP.

The end-to-end tests run the production CurlTransport (curl_cffi, Chrome
impersonation) against a local server that plays DeepSeek's API: it issues
real PoW challenges and rejects any answer that does not hash to them, checks
the bearer token and session ids, and streams SSE in small flushed chunks.
The stream shapes -- bare {"v": ...} token lines, op/path carry-over, BATCH
under "response", named events, an INCOMPLETE round followed by a continue
stream that restates the reply in a snapshot -- are the ones observed in
captured 2026 web-chat traffic.
"""
from __future__ import annotations

import base64
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from services.resumes import deepseek_web as dsw
from services.resumes import listing
from services.resumes.configkey import GeminiSettings
from services.resumes.deepseek_pow import sha3_256_variant
from services.resumes.deepseek_web import (
    DeepSeekWebAuthError,
    DeepSeekWebBlocked,
    DeepSeekWebClient,
    DeepSeekWebContentFilter,
    DeepSeekWebError,
    DeepSeekWebRateLimited,
    DeepSeekWebRefused,
    RateGovernor,
    ReplyStream,
)

TOKEN = "tok-abc123"


def data(obj) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False)


def snapshot(fragments, status="WIP", **extra) -> str:
    response = {"message_id": 2, "parent_id": 1, "status": status, "fragments": fragments,
                "auto_continue": False, **extra}
    return data({"v": {"response": response}})


def ready(message_id=2) -> list[str]:
    return ["event: ready", data({"request_message_id": 1, "response_message_id": message_id,
                                  "model_type": "default"}), ""]


def tail(status="FINISHED") -> list[str]:
    return [
        data({"p": "response", "o": "BATCH", "v": [
            {"p": "accumulated_token_usage", "v": 321}, {"p": "quasi_status", "v": status}]}),
        data({"p": "response/status", "o": "SET", "v": status}),
        "", "event: title", data({"content": "Some title"}), "",
        "event: close", data({"click_behavior": "none", "auto_resume": False}), "",
    ]


def reply_stream(text_tokens, think_tokens=("Let me think", " about it.")) -> list[str]:
    """A thinking reply: THINK fragment first, then the RESPONSE fragment."""
    lines = ready() + [
        snapshot([{"id": 2, "type": "THINK", "content": think_tokens[0]}]),
    ]
    if len(think_tokens) > 1:
        lines += [data({"p": "response/fragments/-1/content", "o": "APPEND", "v": think_tokens[1]})]
        lines += [data({"v": t}) for t in think_tokens[2:]]
    lines += [data({"p": "response/fragments/-1/elapsed_secs", "o": "SET", "v": 1.5})]
    lines += [data({"p": "response/fragments", "o": "APPEND",
                    "v": [{"id": 3, "type": "RESPONSE", "content": text_tokens[0]}]})]
    lines += [data({"p": "response/fragments/-1/content", "o": "APPEND", "v": text_tokens[1]})]
    lines += [data({"v": t}) for t in text_tokens[2:]]
    lines += [data({"p": "response/fragments", "v": [
        {"id": 4, "type": "TIP", "content": "AI-generated, for reference only.", "style": "WARNING"}]})]
    return lines + tail()


def fold(lines) -> ReplyStream:
    state = ReplyStream()
    for line in lines:
        state.feed(line)
    return state


# --- ReplyStream ----------------------------------------------------------------


def test_folds_a_thinking_reply_to_the_response_fragment_only():
    state = fold(reply_stream(["{\"a\"", ": 1", ", \"b\": ", "[2]}"]))
    assert state.text == '{"a": 1, "b": [2]}'
    assert state.status == "FINISHED"
    assert state.response_message_id == 2
    assert not state.needs_continue
    assert [f["type"] for f in state.response["fragments"]] == ["THINK", "RESPONSE", "TIP"]
    assert state.response["fragments"][0]["content"] == "Let me think about it."
    assert state.response["accumulated_token_usage"] == 321
    assert state.response["quasi_status"] == "FINISHED"


def test_omitted_op_carries_over_from_the_previous_patch():
    state = fold([
        snapshot([{"id": 1, "type": "RESPONSE", "content": "a"}]),
        data({"p": "response/fragments/-1/content", "o": "APPEND", "v": "b"}),
        # same path, no op: still APPEND
        data({"p": "response/fragments/-1/content", "v": "c"}),
        data({"p": "response/status", "o": "SET", "v": "WIP"}),
        # new path, no op: carries SET
        data({"p": "response/status", "v": "INCOMPLETE"}),
    ])
    assert state.text == "abc"
    assert state.status == "INCOMPLETE"


def test_a_bare_value_after_a_set_replaces_rather_than_appends():
    state = fold([
        snapshot([{"id": 1, "type": "RESPONSE", "content": "x"}]),
        data({"p": "response/status", "o": "SET", "v": "WIP"}),
        data({"v": "FINISHED"}),
    ])
    assert state.status == "FINISHED"
    assert state.text == "x"


def test_a_batch_without_an_op_is_recognised_by_shape():
    state = fold([snapshot([]), data({"p": "response", "v": [
        {"p": "status", "v": "CONTENT_FILTER"}, {"p": "accumulated_token_usage", "v": 77}]})])
    assert state.status == "CONTENT_FILTER"
    assert state.response["accumulated_token_usage"] == 77


def test_appending_fragment_objects_is_not_mistaken_for_a_batch():
    state = fold([snapshot([]), data({"p": "response/fragments", "o": "APPEND", "v": [
        {"type": "THINK", "content": "hmm"}, {"type": "RESPONSE", "content": "done"}]})])
    assert state.text == "done"


def test_event_payloads_are_metadata_not_patches():
    state = fold([
        snapshot([{"id": 1, "type": "RESPONSE", "content": "keep"}]),
        "event: update_session", data({"updated_at": 1.0}), "",
        "event: title", data({"v": "not a patch", "content": "Title"}), "",
        "event: ready", data({"request_message_id": 5, "response_message_id": 6}), "",
    ])
    assert state.text == "keep"
    assert state.response_message_id == 6


def test_noise_lines_are_ignored():
    state = fold([
        ": keep-alive", "", "data: [DONE]", "data: not json", "data: [1,2]", "retry: 100",
        snapshot([{"id": 1, "type": "RESPONSE", "content": "ok"}], status="FINISHED"),
        data({"p": "response/fragments/9/content", "o": "APPEND", "v": "out of range"}),
    ])
    assert state.text == "ok" and state.status == "FINISHED"


def test_the_older_flat_content_format_still_reads():
    state = fold([data({"v": {"response": {"status": "WIP", "content": ""}}}),
                  data({"p": "response/content", "o": "APPEND", "v": "hi"}),
                  data({"v": " there"}),
                  data({"p": "response/status", "o": "SET", "v": "FINISHED"})])
    assert state.text == "hi there"


def test_a_continue_round_restates_the_reply_in_a_snapshot_without_duplicating_it():
    state = fold(ready() + [
        snapshot([{"id": 3, "type": "RESPONSE", "content": "first "}]),
        data({"p": "response/fragments/-1/content", "o": "APPEND", "v": "half"}),
        data({"p": "response/status", "o": "SET", "v": "INCOMPLETE"}),
    ])
    assert state.needs_continue and state.text == "first half"
    state.start_round()
    for line in ready() + [
        snapshot([{"id": 3, "type": "RESPONSE", "content": "first half"}]),
        data({"p": "response/fragments/-1/content", "o": "APPEND", "v": " second"}),
        data({"v": " half"}),
    ] + tail():
        state.feed(line)
    assert state.text == "first half second half"
    assert not state.needs_continue


def test_auto_continue_flag_asks_for_a_continue_until_finished():
    state = fold([snapshot([{"type": "RESPONSE", "content": "x"}], auto_continue=True)])
    assert state.needs_continue
    state.feed(data({"p": "response/status", "o": "SET", "v": "FINISHED"}))
    assert not state.needs_continue


def test_an_in_stream_error_payload_is_kept():
    state = fold([data({"code": 40003, "msg": "Authorization Failed", "data": None})])
    assert state.error == {"code": 40003, "msg": "Authorization Failed", "data": None}


# --- envelope errors -------------------------------------------------------------


def envelope(code=0, msg="", biz_code=0, biz_msg="", biz_data=None) -> bytes:
    return json.dumps({"code": code, "msg": msg, "data": {
        "biz_code": biz_code, "biz_msg": biz_msg, "biz_data": biz_data}}).encode()


def test_envelope_success_returns_biz_data():
    assert dsw._raise_for_envelope("op", 200, envelope(biz_data={"id": "s1"})) == {"id": "s1"}


@pytest.mark.parametrize("status,body", [
    (200, b'{"code":40002,"msg":"Missing Token","data":null}'),
    (200, b'{"code":40003,"msg":"Authorization Failed (invalid token)","data":null}'),
    (401, b'{"error":"unauthorized"}'),
    (200, envelope(biz_code=1, biz_msg="token expired, please login")),
])
def test_token_rejections_are_auth_errors(status, body):
    with pytest.raises(DeepSeekWebAuthError, match="DEEPSEEK_WEB_TOKEN"):
        dsw._raise_for_envelope("op", status, body)


@pytest.mark.parametrize("status,body", [
    (429, b""),
    (200, envelope(biz_code=3, biz_msg="Messages sent too frequently, please try later")),
    (200, envelope(code=429, msg="Too Many Requests")),
    (200, envelope(biz_code=9, biz_msg="发送过于频繁")),
])
def test_throttling_says_rate_limit_so_the_chain_cools_down(status, body):
    with pytest.raises(DeepSeekWebRateLimited) as caught:
        dsw._raise_for_envelope("op", status, body)
    assert "rate limit" in str(caught.value).lower()


def test_a_waf_challenge_page_is_blocked_not_a_parse_error():
    with pytest.raises(DeepSeekWebBlocked):
        dsw._raise_for_envelope("op", 202, b"<!DOCTYPE html><html><head><script>challenge</script>")


def test_server_busy_reads_as_transient_to_the_chain():
    with pytest.raises(DeepSeekWebError) as caught:
        dsw._raise_for_envelope("op", 200, envelope(biz_code=2, biz_msg="Server busy, please try again later"))
    assert listing._TRANSIENT_PROVIDER_ERROR.search(str(caught.value))
    assert not isinstance(caught.value, (DeepSeekWebRateLimited, DeepSeekWebAuthError))


@pytest.mark.parametrize("raw,expected", [
    ("abc", "abc"),
    ("  Bearer abc  ", "abc"),
    ('{"value":"abc","__version":"0"}', "abc"),
    ('{"value":null}', ""),
    ("{broken", ""),
    (None, ""),
])
def test_normalize_token_accepts_what_a_user_pastes(raw, expected):
    assert dsw.normalize_token(raw) == expected


# --- RateGovernor ----------------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.now = 1_000.0
        self.slept: list[float] = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def governor(clock, **kw) -> RateGovernor:
    return RateGovernor(clock=clock, sleep=clock.sleep, **kw)


def use(gov, token=TOKEN, max_wait=60.0):
    with gov.slot(token, max_wait):
        pass


def test_starts_are_spaced_by_the_min_interval():
    clock = FakeClock()
    gov = governor(clock, min_interval=10)
    use(gov)
    clock.now += 3
    use(gov)
    assert clock.slept == [pytest.approx(7)]
    clock.now += 25
    use(gov)
    assert len(clock.slept) == 1


def test_a_slot_further_away_than_max_wait_is_refused_without_sleeping():
    clock = FakeClock()
    gov = governor(clock, min_interval=10)
    use(gov)
    with pytest.raises(DeepSeekWebRefused):
        use(gov, max_wait=5)
    assert clock.slept == []


def test_hourly_cap_refuses_then_reopens_as_the_window_slides():
    clock = FakeClock()
    gov = governor(clock, min_interval=0, hourly_cap=3, daily_cap=100)
    for _ in range(3):
        use(gov)
        clock.now += 60
    with pytest.raises(DeepSeekWebRefused, match="3 replies/hour"):
        use(gov)
    clock.now = 1_000.0 + 3_600  # the first start just left the window
    use(gov)


def test_daily_cap_counts_continue_rounds_too():
    clock = FakeClock()
    gov = governor(clock, min_interval=0, hourly_cap=100, daily_cap=4)
    use(gov)
    gov.record_start()
    gov.record_start()
    clock.now += 4_000
    use(gov)
    clock.now += 4_000
    with pytest.raises(DeepSeekWebRefused, match="4 replies/day"):
        use(gov)
    clock.now += 86_400
    use(gov)


def test_a_rate_limit_pauses_everything_for_the_throttle_pause():
    clock = FakeClock()
    gov = governor(clock, min_interval=0)
    gov.note_throttled()
    clock.now += dsw.THROTTLE_PAUSE_SECONDS - 1
    with pytest.raises(DeepSeekWebRefused, match="rate limit"):
        use(gov)
    clock.now += 1
    use(gov)


def test_a_rejected_token_stays_refused_until_it_changes():
    clock = FakeClock()
    gov = governor(clock, min_interval=0)
    gov.note_token_rejected(TOKEN)
    clock.now += 10 * 86_400
    with pytest.raises(DeepSeekWebRefused, match="DEEPSEEK_WEB_TOKEN"):
        use(gov)
    use(gov, token="a-fresh-token")


def test_failures_back_off_from_the_second_and_success_resets():
    clock = FakeClock()
    gov = governor(clock, min_interval=0)
    gov.note_failure()
    use(gov)  # one failure is a blip, not a pattern
    pauses = []
    for _ in range(6):
        gov.note_failure()
        start = clock.now
        while True:
            try:
                use(gov)
                break
            except DeepSeekWebRefused:
                clock.now += 1
        pauses.append(clock.now - start)
    assert pauses == [60, 120, 240, 480, 900, 900]
    gov.note_success()
    gov.note_failure()
    use(gov)


def test_only_one_reply_is_in_flight_across_threads():
    gov = RateGovernor(min_interval=0)
    inside = threading.Event()
    release = threading.Event()
    order = []

    def first():
        with gov.slot(TOKEN, 5):
            order.append("first-in")
            inside.set()
            release.wait(5)
            order.append("first-out")

    worker = threading.Thread(target=first)
    worker.start()
    inside.wait(5)
    with pytest.raises(DeepSeekWebRefused, match="in flight"):
        with gov.slot(TOKEN, 0.2):
            pass
    threading.Timer(0.3, release.set).start()
    with gov.slot(TOKEN, 5):
        order.append("second-in")
    worker.join(5)
    assert order == ["first-in", "first-out", "second-in"]


# --- the whole exchange over real HTTP ----------------------------------------------


class FakeDeepSeek:
    """Plays chat.deepseek.com's API for the production transport."""

    def __init__(self):
        self.token = TOKEN
        self.requests: list[tuple[str, dict, dict]] = []
        self.streams: list[list[str]] = []
        self.completion_error: bytes | None = None
        self.stall_after_lines: int | None = None
        self.chunk_size = 7
        self.sessions: set[str] = set()
        self.deleted: list[str] = []
        self.challenges: dict[str, dict] = {}
        self.rng = random.Random(99)
        self._lock = threading.Lock()

    def serve(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
                headers = {k.lower(): v for k, v in self.headers.items()}
                with fake._lock:
                    fake.requests.append((self.path, headers, body))
                fake.handle(self, headers, body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    def paths(self):
        return [path for path, _, _ in self.requests]

    def send_json(self, handler, payload, status=200):
        raw = json.dumps(payload).encode()
        handler.send_response(status)
        handler.send_header("content-type", "application/json")
        handler.send_header("content-length", str(len(raw)))
        handler.end_headers()
        handler.wfile.write(raw)

    def ok(self, handler, biz_data):
        self.send_json(handler, {"code": 0, "msg": "", "data": {"biz_code": 0, "biz_msg": "", "biz_data": biz_data}})

    def handle(self, handler, headers, body):
        if headers.get("authorization") != f"Bearer {self.token}":
            return self.send_json(handler, {"code": 40003, "msg": "Authorization Failed (invalid token)", "data": None})
        path = handler.path
        if path == dsw.CREATE_SESSION_PATH:
            session_id = f"sess-{len(self.sessions) + 1}"
            self.sessions.add(session_id)
            return self.ok(handler, {"id": session_id, "seq_id": 1})
        if path == dsw.POW_CHALLENGE_PATH:
            return self.ok(handler, {"challenge": self.new_challenge(body["target_path"])})
        if path == dsw.DELETE_SESSION_PATH:
            self.deleted.append(body["chat_session_id"])
            return self.ok(handler, None)
        if path in (dsw.COMPLETION_PATH, dsw.CONTINUE_PATH):
            problem = self.check_pow(headers.get("x-ds-pow-response", ""))
            if problem:
                return self.send_json(handler, {"code": 40301, "msg": f"Invalid PoW: {problem}", "data": None})
            if body.get("chat_session_id") not in self.sessions:
                return self.send_json(handler, {"code": 0, "msg": "", "data": {"biz_code": 5, "biz_msg": "session not found", "biz_data": None}})
            if self.completion_error is not None:
                handler.send_response(200)
                handler.send_header("content-type", "application/json")
                handler.end_headers()
                handler.wfile.write(self.completion_error)
                return
            return self.stream(handler, self.streams.pop(0))
        self.send_json(handler, {"code": 404, "msg": "no such path"}, status=404)

    def new_challenge(self, target_path):
        salt = "%016x" % self.rng.getrandbits(64)
        expire_at = 1_900_000_000_000 + self.rng.randrange(10**6)
        difficulty = 3_000
        nonce = self.rng.randrange(difficulty)
        challenge = sha3_256_variant([f"{salt}_{expire_at}_{nonce}".encode()])[0].hex()
        issued = {"algorithm": "DeepSeekHashV1", "challenge": challenge, "salt": salt,
                  "signature": "sig-" + salt, "difficulty": difficulty, "expire_at": expire_at,
                  "target_path": target_path}
        self.challenges[challenge] = issued
        return issued

    def check_pow(self, header):
        try:
            answer = json.loads(base64.b64decode(header))
        except Exception:
            return "undecodable"
        issued = self.challenges.get(answer.get("challenge"))
        if issued is None:
            return "unknown challenge"
        for key in ("algorithm", "salt", "signature", "target_path"):
            if answer.get(key) != issued[key]:
                return f"{key} mismatch"
        if issued["target_path"] != dsw.COMPLETION_PATH:
            return "wrong target path"
        digest = sha3_256_variant([f"{issued['salt']}_{issued['expire_at']}_{answer['answer']}".encode()])[0]
        return None if digest.hex() == issued["challenge"] else "wrong answer"

    def stream(self, handler, lines):
        handler.send_response(200)
        handler.send_header("content-type", "text/event-stream; charset=utf-8")
        handler.end_headers()
        raw = "".join(line + "\n" for line in lines).encode()
        if self.stall_after_lines is not None:
            head = "".join(line + "\n" for line in lines[: self.stall_after_lines]).encode()
            handler.wfile.write(head)
            handler.wfile.flush()
            time.sleep(4)
            return
        for start in range(0, len(raw), self.chunk_size):
            handler.wfile.write(raw[start:start + self.chunk_size])
            handler.wfile.flush()


@pytest.fixture
def fake_deepseek():
    fake = FakeDeepSeek()
    server = fake.serve()
    fake.base_url = f"http://127.0.0.1:{server.server_address[1]}"
    yield fake
    server.shutdown()
    server.server_close()


def client_for(fake, **governor_kw) -> DeepSeekWebClient:
    return DeepSeekWebClient(
        transport=dsw.CurlTransport(base_url=fake.base_url),
        governor=RateGovernor(**{"min_interval": 0, **governor_kw}),
    )


def test_full_exchange_returns_the_reply_and_cleans_up(fake_deepseek):
    text = 'Résumé — {"bullets": ["中文 ✓", "x"]} done'
    tokens = [text[i:i + 3] for i in range(0, len(text), 3)]
    fake_deepseek.streams.append(reply_stream(tokens))
    reply = client_for(fake_deepseek).complete(TOKEN, "tailor this", 30)
    assert reply == text
    assert fake_deepseek.paths() == [dsw.CREATE_SESSION_PATH, dsw.POW_CHALLENGE_PATH,
                                     dsw.COMPLETION_PATH, dsw.DELETE_SESSION_PATH]
    _, headers, body = fake_deepseek.requests[2]
    assert body == {"chat_session_id": "sess-1", "parent_message_id": None, "model_type": "default",
                    "prompt": "tailor this", "ref_file_ids": [], "thinking_enabled": False,
                    "search_enabled": False, "preempt": False}
    assert headers["origin"] == "https://chat.deepseek.com"
    assert headers["x-client-platform"] == "web"
    assert "chrome" in headers["user-agent"].lower()
    assert fake_deepseek.deleted == ["sess-1"]


def test_an_incomplete_reply_is_continued_in_the_same_session(fake_deepseek):
    fake_deepseek.streams.append(ready(7) + [
        snapshot([{"id": 3, "type": "RESPONSE", "content": "part one"}], message_id=7),
        data({"p": "response/status", "o": "SET", "v": "INCOMPLETE"}),
    ])
    fake_deepseek.streams.append(ready(7) + [
        snapshot([{"id": 3, "type": "RESPONSE", "content": "part one"}], message_id=7),
        data({"p": "response/fragments/-1/content", "o": "APPEND", "v": ", part two"}),
    ] + tail())
    client = client_for(fake_deepseek)
    assert client.complete(TOKEN, "p", 30) == "part one, part two"
    assert fake_deepseek.paths() == [dsw.CREATE_SESSION_PATH, dsw.POW_CHALLENGE_PATH, dsw.COMPLETION_PATH,
                                     dsw.CONTINUE_PATH, dsw.DELETE_SESSION_PATH]
    assert fake_deepseek.requests[3][2] == {"chat_session_id": "sess-1", "message_id": 7, "fallback_to_resume": True}
    assert len(client.governor._starts) == 2  # the continue round counts against the caps


def test_continue_rounds_are_bounded(fake_deepseek):
    incomplete = ready() + [snapshot([{"type": "RESPONSE", "content": "x"}], status="INCOMPLETE")]
    fake_deepseek.streams.extend([incomplete] * (dsw.MAX_CONTINUE_ROUNDS + 1))
    with pytest.raises(DeepSeekWebError, match="continue rounds"):
        client_for(fake_deepseek).complete(TOKEN, "p", 30)
    assert fake_deepseek.paths().count(dsw.CONTINUE_PATH) == dsw.MAX_CONTINUE_ROUNDS
    assert fake_deepseek.deleted == ["sess-1"]


def test_a_rejected_token_stops_all_traffic_until_it_changes(fake_deepseek):
    fake_deepseek.token = "the-real-one"
    client = client_for(fake_deepseek)
    with pytest.raises(DeepSeekWebAuthError):
        client.complete(TOKEN, "p", 30)
    sent = len(fake_deepseek.requests)
    with pytest.raises(DeepSeekWebRefused):
        client.complete(TOKEN, "p", 30)
    assert len(fake_deepseek.requests) == sent
    fake_deepseek.streams.append(reply_stream(["o", "k"]))
    assert client.complete("the-real-one", "p", 30) == "ok"


def test_a_throttled_completion_pauses_the_account_and_is_cleaned_up(fake_deepseek):
    fake_deepseek.completion_error = envelope(biz_code=3, biz_msg="You are sending messages too frequently")
    client = client_for(fake_deepseek)
    with pytest.raises(DeepSeekWebRateLimited):
        client.complete(TOKEN, "p", 30)
    assert fake_deepseek.deleted == ["sess-1"]
    sent = len(fake_deepseek.requests)
    for _ in range(5):
        with pytest.raises(DeepSeekWebRefused, match="rate limit"):
            client.complete(TOKEN, "p", 30)
    assert len(fake_deepseek.requests) == sent


def test_a_content_filtered_reply_costs_no_backoff(fake_deepseek):
    filtered = ready() + [snapshot([{"type": "RESPONSE", "content": "partial"}]),
                          data({"p": "response", "v": [{"p": "status", "v": "CONTENT_FILTER"}]})]
    fake_deepseek.streams.extend([filtered, filtered, reply_stream(["f", "ine"])])
    client = client_for(fake_deepseek)
    for _ in range(2):
        with pytest.raises(DeepSeekWebContentFilter):
            client.complete(TOKEN, "p", 30)
    assert client.complete(TOKEN, "p", 30) == "fine"


def test_a_stream_that_ends_unfinished_is_an_error_not_a_partial_reply(fake_deepseek):
    fake_deepseek.streams.append(ready() + [snapshot([{"type": "RESPONSE", "content": '{"half": '}])])
    with pytest.raises(DeepSeekWebError, match="status WIP"):
        client_for(fake_deepseek).complete(TOKEN, "p", 30)


def test_a_stalled_stream_is_cut_at_the_deadline(fake_deepseek):
    fake_deepseek.streams.append(reply_stream(["a", "b", "c"]))
    fake_deepseek.stall_after_lines = 5
    client = client_for(fake_deepseek)
    started = time.monotonic()
    with pytest.raises(Exception):
        client.complete(TOKEN, "p", 2.0)
    assert time.monotonic() - started < 5.0
    assert fake_deepseek.deleted == ["sess-1"]


def test_repeated_failures_back_off_instead_of_hammering(fake_deepseek):
    fake_deepseek.completion_error = envelope(biz_code=8, biz_msg="unexpected internal error")
    client = client_for(fake_deepseek)
    for _ in range(2):
        with pytest.raises(DeepSeekWebError):
            client.complete(TOKEN, "p", 30)
    sent = len(fake_deepseek.requests)
    with pytest.raises(DeepSeekWebRefused, match="2 failures"):
        client.complete(TOKEN, "p", 30)
    assert len(fake_deepseek.requests) == sent


# --- the provider chain ----------------------------------------------------------


def test_provider_chain_reaches_deepseek_web_with_the_token(fake_deepseek, monkeypatch):
    fake_deepseek.streams.append(reply_stream(['{"ok"', ": true}"]))
    monkeypatch.setattr(dsw, "_DEFAULT_CLIENT", client_for(fake_deepseek))
    monkeypatch.setattr(listing, "_PROVIDER_COOLDOWN_UNTIL", {})
    settings = GeminiSettings(api_key=None, model="test-model", deepseek_web_token=f'{{"value":"{TOKEN}","__version":"0"}}')
    [candidate] = [c for c in listing._provider_switch_candidates(settings) if c.name == "deepseek-web"]
    replies = list(listing._iter_provider_responses(settings, "prompt", candidates=[candidate], json_response=True))
    assert replies == [("deepseek-web", '{"ok": true}')]


def test_provider_chain_skips_deepseek_web_without_a_token():
    settings = GeminiSettings(api_key=None, model="test-model")
    [candidate] = [c for c in listing._provider_switch_candidates(settings) if c.name == "deepseek-web"]
    errors: list[str] = []
    assert list(listing._iter_provider_responses(settings, "p", candidates=[candidate], errors=errors)) == []
    assert errors == ["deepseek-web: missing API key"]


def test_provider_chain_cools_down_after_a_deepseek_rate_limit(fake_deepseek, monkeypatch):
    fake_deepseek.completion_error = envelope(code=429, msg="Too Many Requests")
    monkeypatch.setattr(dsw, "_DEFAULT_CLIENT", client_for(fake_deepseek))
    cooldowns: dict[str, float] = {}
    monkeypatch.setattr(listing, "_PROVIDER_COOLDOWN_UNTIL", cooldowns)
    settings = GeminiSettings(api_key=None, model="test-model", deepseek_web_token=TOKEN)
    [candidate] = [c for c in listing._provider_switch_candidates(settings) if c.name == "deepseek-web"]
    errors: list[str] = []
    assert list(listing._iter_provider_responses(settings, "p", candidates=[candidate], errors=errors)) == []
    assert "deepseek-web" in cooldowns
    assert "rate limit" in errors[0]


def test_the_conftest_guard_keeps_tests_off_the_real_site():
    settings = GeminiSettings(api_key=None, model="test-model", deepseek_web_token=TOKEN)
    [candidate] = [c for c in listing._provider_switch_candidates(settings) if c.name == "deepseek-web"]
    errors: list[str] = []
    assert list(listing._iter_provider_responses(settings, "p", candidates=[candidate], errors=errors)) == []
    assert "test tried to reach chat.deepseek.com" in errors[0]
