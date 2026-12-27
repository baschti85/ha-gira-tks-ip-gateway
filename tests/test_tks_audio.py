"""Tests for the door station audio (tks_audio).

Decoding and encoding need PyAV and numpy, which come with Home Assistant's
stream integration; those tests are skipped without them.
"""

from __future__ import annotations

import asyncio

import pytest

from test_sip_tks_handshake import sip

ta = sip.tks_audio
needs_codec = pytest.mark.skipif(ta.av is None, reason="PyAV and numpy not installed")

SDP = """v=0\r
c=IN IP4 192.0.2.10\r
m=audio 7078 RTP/AVP 0 8 101\r
m=video 9078 RTP/AVP 96\r
c=IN IP4 192.0.2.99\r
"""


def _rtp(payload: bytes, *, first: int = 0x80, payload_type: int = 0, sequence: int = 7) -> bytes:
    return bytes((first, payload_type)) + sequence.to_bytes(2, "big") + bytes(8) + payload


def test_audio_offer_is_read_from_its_own_section():
    assert ta.parse_audio_media(SDP) == ("192.0.2.10", 7078, [0, 8])
    assert ta.parse_audio_media(SDP.replace("0 8 101", "8 0")) == ("192.0.2.10", 7078, [8, 0])


@pytest.mark.parametrize("sdp", [
    "v=0\r\nm=video 9078 RTP/AVP 96\r\n",
    "v=0\r\nm=audio 7078 RTP/AVP 9 101\r\n",
    "v=0\r\nm=audio x RTP/AVP 0\r\n",
    "",
])
def test_offer_without_g711_means_no_audio(sdp):
    assert ta.parse_audio_media(sdp) is None


def test_rtp_header_extras_are_removed():
    assert ta.parse_rtp(_rtp(b"voice")) == (0, 7, b"voice")
    csrc = _rtp(bytes(8) + b"voice", first=0x82)
    extension = _rtp(b"\xbe\xde\x00\x01" + bytes(4) + b"voice", first=0x90)
    padding = _rtp(b"voice\x00\x00\x03", first=0xA0)
    assert {ta.parse_rtp(packet) for packet in (csrc, extension, padding)} == {(0, 7, b"voice")}


@pytest.mark.parametrize("packet", [
    b"", bytes(11), _rtp(b"voice", first=0x40), _rtp(b"voice", payload_type=96), _rtp(b""),
    _rtp(b"\x00", first=0x90), _rtp(b"voice\xff", first=0xA0),
])
def test_invalid_rtp_is_ignored(packet):
    assert ta.parse_rtp(packet) is None


def test_voice_is_a_steady_stream_of_silence_while_nobody_talks():
    class Transport:
        sent: list[bytes] = []

        def is_closing(self):
            return len(self.sent) == 4

        def sendto(self, data, address):
            self.sent.append(data)

    asyncio.run(ta.send_voice(Transport(), ("192.0.2.1", 7078), ta.TalkBuffer(ta.PT_PCMA), 1))
    assert [int.from_bytes(packet[2:4], "big") for packet in Transport.sent] == [0, 1, 2, 3]
    assert [int.from_bytes(packet[4:8], "big") for packet in Transport.sent] == [0, 160, 320, 480]
    assert {packet[12:] for packet in Transport.sent} == {b"\xd5" * 160}


@needs_codec
def test_g711_reference_values():
    assert ta.decode_g711(ta.PT_PCMU, b"\xff\x80\x00").tolist() == [0, 32124, -32124]
    assert ta.decode_g711(ta.PT_PCMA, b"\xd5\xaa\x2a").tolist() == [8, 32256, -32256]


@needs_codec
def test_speech_is_buffered_first_and_keeps_its_order():
    talk = ta.TalkBuffer(ta.PT_PCMU)
    talk.push(ta.PT_PCMU, b"\x01" * 160)
    assert talk.pull() == b"\xff" * 160  # not enough yet to bridge jitter
    talk.push(ta.PT_PCMU, b"\x02" * 160)
    talk.push(ta.PT_PCMU, b"\x03" * 160)
    talk.push(ta.PT_PCMA, b"\x04" * 160)  # other codec than negotiated
    assert [talk.pull()[0] for _ in range(4)] == [1, 2, 3, 0xFF]
    assert talk.packets == 3


@needs_codec
def test_track_has_no_gaps_when_the_gateway_sends_nothing():
    audio = ta.DoorAudio()
    frames = [frame for i in range(100) for frame in audio.advance(5.0 + i * 0.04)]
    times = [timestamp for _data, timestamp in frames]
    assert all(data[:2] == b"\xff\xf1" for data, _timestamp in frames)
    assert times[-1] > 8.7
    assert all(b - a == pytest.approx(ta.AAC_FRAME / ta.RATE_OUT) for a, b in zip(times, times[1:]))


def test_missing_codec_is_reported_when_audio_is_opened(monkeypatch):
    monkeypatch.setattr(ta, "av", None)
    with pytest.raises(ImportError):
        ta.DoorAudio()
