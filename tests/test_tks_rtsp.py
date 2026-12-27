"""Tests for the local RTSP endpoint that carries speech back (tks_rtsp)."""

from __future__ import annotations

import asyncio
import types

import pytest

from test_sip_tks_handshake import sip

TOKEN = "synthetic-run-token"
SPS, PPS = b"\x00\x00\x00\x01\x67\x42\x00\x1e\xaa", b"\x00\x00\x00\x01\x68\xce\x3c\x80"


def _frame(kind: int, number: int) -> bytes:
    return b"\x00\x00\x00\x01" + bytes((kind, number)) + b"\x55" * 20


class Client:
    """Just enough RTSP: requests, and RTP packets by channel."""

    def __init__(self, reader, writer):
        self.reader, self.writer, self.packets = reader, writer, []

    async def request(self, method, track="", token=TOKEN, **headers):
        lines = [f"{method} rtsp://127.0.0.1/{token}{track} RTSP/1.0", "CSeq: 1"]
        lines += [f"{name}: {value}" for name, value in headers.items()]
        self.writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
        while (first := await self.reader.readexactly(1)) == b"$":
            await self._packet()
        head = (first + await self.reader.readuntil(b"\r\n\r\n")).decode()
        length = next((int(line[15:]) for line in head.split("\r\n") if line.startswith("Content-Length:")), 0)
        return head + (await self.reader.readexactly(length)).decode()

    async def setup(self, track, channel):
        reply = await self.request("SETUP", f"/{track}", Transport=f"RTP/AVP/TCP;unicast;interleaved={channel}-{channel + 1}")
        assert reply.startswith("RTSP/1.0 200")

    async def _packet(self):
        channel, high, low = await self.reader.readexactly(3)
        data = await self.reader.readexactly(high << 8 | low)
        self.packets.append((channel, int.from_bytes(data[4:8], "big"), data[12:]))

    async def read_packets(self, count):
        for _ in range(count):
            assert await asyncio.wait_for(self.reader.readexactly(1), 2) == b"$"
            await self._packet()
        return self.packets[-count:]

    def speak(self, channel, payload):
        data = bytes((0x80, 0)) + bytes(10) + payload
        self.writer.write(bytes((0x24, channel)) + len(data).to_bytes(2, "big") + data)


def _run(scenario, **state):
    async def main():
        speech = []
        call = types.SimpleNamespace(**{"active": True, "payload_type": 0, **state})
        server = sip.tks_rtsp.RtspServer(TOKEN, lambda: call.active, lambda: (SPS, PPS),
                                         lambda: call.payload_type, lambda *packet: speech.append(packet))
        await server.start()
        writers = []

        async def connect():
            reader, writer = await asyncio.open_connection("127.0.0.1", int(server.url.split(":")[2].split("/")[0]))
            writers.append(writer)
            return Client(reader, writer)

        try:
            await scenario(server, connect, speech)
        finally:
            for writer in writers:
                writer.close()
            await server.stop()
            await asyncio.sleep(0)

    asyncio.run(main())


def test_listens_on_loopback_only():
    async def scenario(server, connect, speech):
        assert [sock.getsockname()[0] for sock in server._server.sockets] == ["127.0.0.1"]
    _run(scenario)


@pytest.mark.parametrize("method,track,token,active", [
    ("DESCRIBE", "", "wrong", True),
    ("SETUP", "/talk", "wrong", True),
    ("DESCRIBE", "", TOKEN, False),
])
def test_needs_the_token_and_a_running_call(method, track, token, active):
    async def scenario(server, connect, speech):
        client = await connect()
        assert (await client.request(method, track, token)).startswith("RTSP/1.0 404")
        assert await client.reader.read() == b""
    _run(scenario, active=active)


def test_description_offers_the_back_channel_only_with_audio():
    async def scenario(server, connect, speech):
        reply = await (await connect()).request("DESCRIBE")
        assert "a=recvonly\r\na=control:audio" in reply
        assert "a=sendonly\r\na=control:talk" in reply
        assert "sprop-parameter-sets=Z0IAHqo=,aM48gA==" in reply
    _run(scenario)

    async def without_audio(server, connect, speech):
        assert "m=audio" not in await (await connect()).request("DESCRIBE")
    _run(without_audio, payload_type=None)


def test_only_one_viewer_talks_at_a_time():
    async def scenario(server, connect, speech):
        first, second = await connect(), await connect()
        for client in (first, second):
            await client.setup("talk", 4)
        first.speak(4, b"early")
        assert (await first.request("PLAY")).startswith("RTSP/1.0 200")
        await second.request("PLAY")
        first.speak(4, b"first")
        first.speak(6, b"other channel")
        await first.request("GET_PARAMETER")  # answered after the packets before it
        second.speak(4, b"second")
        await second.request("GET_PARAMETER")
        assert speech == [(0, b"first")]
    _run(scenario)


def test_another_play_repeats_the_picture_since_the_last_keyframe():
    async def scenario(server, connect, speech):
        client = await connect()
        await client.setup("video", 0)
        server.push_frame(_frame(0x65, 1), 1.00, True)
        server.push_frame(_frame(0x41, 2), 1.04, False)
        await client.request("PLAY")
        shown = await client.read_packets(2)
        assert [(channel, data[1]) for channel, _timestamp, data in shown] == [(0, 1), (0, 2)]
        await client.request("PLAY")
        repeated = await client.read_packets(2)
        assert [data[1] for _channel, _timestamp, data in repeated] == [1, 2]
        times = [timestamp for _channel, timestamp, _data in shown + repeated]
        assert times == sorted(set(times)) and times[-1] < 1.08 * 90000
    _run(scenario)


def test_viewers_are_disconnected_when_the_call_ends():
    async def scenario(server, connect, speech):
        client = await connect()
        await client.setup("video", 0)
        await client.request("PLAY")
        server.end_stream()
        assert await asyncio.wait_for(client.reader.read(), 2) == b""
    _run(scenario)


@pytest.mark.parametrize("call_state,forwarded", [
    ("ringing", []), ("preview_active", []), ("answered", [(0, b"voice")]), ("ended_local", []),
])
def test_speech_reaches_the_door_only_during_an_answered_call(call_state, forwarded):
    pushed = []
    client = types.SimpleNamespace(
        _talk=types.SimpleNamespace(push=lambda *packet: pushed.append(packet)),
        runtime=types.SimpleNamespace(call_state=call_state))
    sip.SipClient._speech(client, 0, b"voice")
    assert pushed == forwarded
