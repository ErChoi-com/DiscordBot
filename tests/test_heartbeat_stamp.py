"""The heartbeat's send time is recorded on the loop, before its ack can be.

discord.py's KeepAliveHandler stamps `_last_send` on its own thread only once
the send has completed, while the ack is handled on the loop. Under a scrape
wave the keep-alive thread is one of hundreds waiting for the GIL, the ack
wins, and `ack()` measures against the previous beat: one heartbeat interval
plus the round trip. That is the 41.4-43.5s band every "Can't keep up" warning
fell in, and the figure `client.latency` reported.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

from discord import gateway

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import gateway_watch as gw  # noqa: E402


def _handler(last_send: float):
    handler = gateway.KeepAliveHandler.__new__(gateway.KeepAliveHandler)
    handler._last_send = last_send
    handler._last_ack = last_send
    handler.shard_id = None
    handler.behind_msg = "Can't keep up, shard ID %s websocket is %.1fs behind."
    handler.latency = float("inf")
    return handler


def _ws_class():
    class _WS:
        sent: list = []

        def __init__(self, keepalive):
            self._keep_alive = keepalive

        async def send_heartbeat(self, data):
            self.sent.append(data)

    return _WS


def test_the_race_is_real_without_the_stamp():
    # The beat goes out, and the ack is handled before the keep-alive thread
    # gets the GIL back to record the send.
    handler = _handler(last_send=time.perf_counter() - 41.25)
    ws = _ws_class()(handler)
    asyncio.run(ws.send_heartbeat({"op": 1}))
    handler.ack()
    assert handler.latency > 41


def test_with_the_stamp_the_ack_measures_the_beat_it_answers():
    handler = _handler(last_send=time.perf_counter() - 41.25)
    cls = _ws_class()
    assert gw.stamp_heartbeat_sends(cls) is True
    ws = cls(handler)
    asyncio.run(ws.send_heartbeat({"op": 1}))
    handler.ack()
    assert handler.latency < 1
    assert ws.sent == [{"op": 1}]


def test_the_threads_late_stamp_does_not_read_as_an_unacked_beat():
    # After the ack, the keep-alive thread finally records its send. Read off
    # `_last_send`, that beat now looks outstanding until the next ack -- the
    # "unacked for 41s" gateway-watch reports. The loop's stamp says otherwise.
    handler = _handler(last_send=time.perf_counter() - 41.25)
    handler._last_recv = handler._last_send
    handler.interval = 41.25
    cls = _ws_class()
    gw.stamp_heartbeat_sends(cls)
    asyncio.run(cls(handler).send_heartbeat({"op": 1}))
    handler.ack()
    handler._last_recv = handler._last_ack
    handler._last_send = time.perf_counter()  # the thread, late
    later = time.perf_counter() + 30
    assert gw.sample(handler, later)["outstanding"] == 0.0

    del handler._loop_send  # without the loop stamp it is the false positive
    assert gw.sample(handler, later)["outstanding"] > 29


def test_a_beat_really_in_flight_is_still_outstanding():
    handler = _handler(last_send=time.perf_counter() - 41.25)
    handler._last_recv = handler._last_send
    cls = _ws_class()
    gw.stamp_heartbeat_sends(cls)
    asyncio.run(cls(handler).send_heartbeat({"op": 1}))
    assert gw.sample(handler, time.perf_counter() + 20)["outstanding"] > 19


def test_stamping_is_idempotent():
    cls = _ws_class()
    gw.stamp_heartbeat_sends(cls)
    first = cls.send_heartbeat
    gw.stamp_heartbeat_sends(cls)
    assert cls.send_heartbeat is first


def test_a_socket_without_a_handler_still_sends():
    cls = _ws_class()
    gw.stamp_heartbeat_sends(cls)
    ws = cls(None)
    asyncio.run(ws.send_heartbeat({"op": 1}))
    assert ws.sent == [{"op": 1}]


def test_an_unrecognised_shape_is_a_no_op():
    class _NoHeartbeat:
        pass

    assert gw.stamp_heartbeat_sends(_NoHeartbeat) is False


def test_the_real_discord_websocket_is_patched(monkeypatch):
    monkeypatch.setattr(
        gateway.DiscordWebSocket, "send_heartbeat", gateway.DiscordWebSocket.send_heartbeat
    )
    assert gw.stamp_heartbeat_sends() is True
    assert getattr(gateway.DiscordWebSocket.send_heartbeat, "_stamps_last_send", False)
