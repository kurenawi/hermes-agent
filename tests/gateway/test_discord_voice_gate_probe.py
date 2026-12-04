"""Phase 0 of the playback-echo gate: per-utterance "was the bot speaking?" measurement.

2026-12-04: 10 of 11 phantom transcripts fell inside kurenawi's own TTS playback from a phone
speaker. Before any rule drops input, the adapter records, for each utterance, the gap between its
last packet and the last audible speech frame the capturing connection's mixer sent, and keeps the
candidates the rule would drop for pacy to label. Nothing is dropped yet.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("numpy")
pytest.importorskip("discord")

from gateway.config import PlatformConfig
from plugins.platforms.discord import voice_mixer as vm
from plugins.platforms.discord.adapter import DiscordAdapter, VoiceReceiver

_GUILD, _USER, _SSRC = 1, 42, 100
BPS = 48000 * 2 * 2
# The line tools/voice-latency/vc_short_utterances.py and vc_latency.py parse (hermes-workspace).
VOICE_COUNT_RE = re.compile(r"Voice input from user (\d+) \((\d+) chars\)\s*$")
# The probe line vc_short_utterances.py --gate-a parses (its PROBE_RE, copied).
PROBE_RE = re.compile(r"Voice gate probe: id=(\S+) norm_chars=(\d+) playback_gap=(\S+) gap_max=(\S+) "
                      r"max_chars=(\d+) candidate=(True|False)\s*$")


class _Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def monotonic(self) -> float:
        return self.t


def _mixer_reading(monkeypatch, peaks_by_time, clock=None) -> vm.VoiceMixer:
    """A mixer whose speech child yields one frame per (time, peak) read."""
    clock = clock or _Clock()
    monkeypatch.setattr(vm, "time", clock)
    mixer = vm.VoiceMixer()
    child = mixer.play_stream()
    for t, peak in peaks_by_time:
        frame = (b"\x00\x00" if peak == 0 else int(peak).to_bytes(2, "little", signed=True)) * (vm.FRAME_SIZE // 2)
        child.feed(frame)
        clock.t = t
        mixer.read()
    return mixer


# --- mixer speech spans --------------------------------------------------------------------

def test_silence_between_speech_frames_is_not_playback(monkeypatch):
    # review r2 counterexample: voice at 100.000, 0.22 s of silence frames, voice at 100.240
    frames = [(100.0, 8000)] + [(round(100.02 + 0.02 * i, 3), 0) for i in range(11)] + [(100.24, 8000)]
    mixer = _mixer_reading(monkeypatch, frames)
    assert mixer.speech_gap_at(100.010) == 0.0
    assert mixer.speech_gap_at(100.120) == pytest.approx(0.10, abs=1e-6)
    assert mixer.speech_gap_at(100.250) == 0.0


def test_one_silent_frame_splits_the_span(monkeypatch):
    mixer = _mixer_reading(monkeypatch, [(100.0, 8000), (100.02, 0), (100.04, 8000)])
    assert mixer.speech_gap_at(100.03) == pytest.approx(0.01, abs=1e-6)


def test_late_read_without_a_silence_frame_is_not_playback(monkeypatch):
    # review r3 counterexample: the player read nothing between 100.000 and 100.080
    mixer = _mixer_reading(monkeypatch, [(100.0, 8000), (100.08, 8000)])
    assert mixer.speech_gap_at(100.050) == pytest.approx(0.03, abs=1e-6)


def test_read_delayed_by_5ms_is_not_bridged(monkeypatch):
    # review c1 counterexample: the 5 ms between a frame's end and the next read is not playback
    mixer = _mixer_reading(monkeypatch, [(100.0, 8000), (100.025, 8000)])
    assert mixer.speech_gap_at(100.023) == pytest.approx(0.003, abs=1e-6)


def test_frame_end_is_exclusive(monkeypatch):
    mixer = _mixer_reading(monkeypatch, [(100.0, 8000)])
    assert mixer.speech_gap_at(100.0 + 0.020) >= 1e-6  # still positive after the probe's 6 decimals


def test_overlapping_frames_form_one_span(monkeypatch):
    mixer = _mixer_reading(monkeypatch, [(100.0, 8000), (100.01, 8000), (100.035, 8000)])
    assert mixer.speech_gap_at(100.025) == 0.0 and mixer.speech_gap_at(100.032) > 0.0
    assert len(mixer._speech_spans) == 2


def test_lead_silence_and_underrun_only_is_unknown(monkeypatch):
    mixer = _mixer_reading(monkeypatch, [(100.0, 0), (100.02, 0)])
    assert mixer.speech_gap_at(100.03) is None


def test_stopped_speech_does_not_extend(monkeypatch):
    clock = _Clock()
    mixer = _mixer_reading(monkeypatch, [(100.0, 8000)], clock)
    mixer.stop_speech()
    clock.t = 100.5
    mixer.read()
    assert mixer.speech_gap_at(101.0) == pytest.approx(0.98, abs=1e-6)


# --- utterance end times on every receiver path -----------------------------------------------

def _receiver() -> VoiceReceiver:
    receiver = VoiceReceiver(SimpleNamespace())
    receiver._ssrc_to_user[_SSRC] = _USER
    return receiver


def _speak(receiver: VoiceReceiver, seconds: float, last: float) -> None:
    receiver._buffers[_SSRC] = bytearray(b"\x01" * int(BPS * seconds))
    receiver._last_packet_time[_SSRC] = last


def test_single_utterance_carries_its_last_packet_time():
    receiver = _receiver()
    last = time.monotonic() - 1.1
    _speak(receiver, 2.0, last)
    (utt,) = receiver.check_silence()
    assert utt == (_USER, utt[1]) and utt.last_time == last


def test_joined_held_utterance_carries_the_later_piece_time():
    receiver = _receiver()
    _speak(receiver, 0.6, time.monotonic() - 1.1)
    assert receiver.check_silence() == []
    later = time.monotonic() - 1.05
    _speak(receiver, 0.8, later)
    (utt,) = receiver.check_silence()
    assert utt.last_time == later


def test_released_held_utterance_carries_its_own_time():
    receiver = _receiver()
    _speak(receiver, 0.6, time.monotonic() - 1.1)
    receiver.check_silence()
    pcm, uid, _ = receiver._held[_SSRC]
    held_last = time.monotonic() - 2.1
    receiver._held[_SSRC] = (pcm, uid, held_last)
    (utt,) = receiver.check_silence()
    assert utt.last_time == held_last


def test_leave_flush_carries_times_for_buffered_and_held():
    receiver = _receiver()
    _speak(receiver, 0.6, time.monotonic() - 1.1)
    receiver.check_silence()
    pcm, uid, _ = receiver._held[_SSRC]
    receiver._held[_SSRC] = (pcm, uid, 50.0)
    receiver._ssrc_to_user[7] = 8
    receiver._buffers[7] = bytearray(b"\x01" * int(BPS * 0.7))
    receiver._last_packet_time[7] = 60.0
    times = sorted(u.last_time for u in receiver.flush_pending())
    assert times == [50.0, 60.0]


# --- the adapter asks the capturing receiver's own mixer -----------------------------------

class _FakeMixer:
    asked: list

    def __init__(self, gap):
        self.gap, self.asked = gap, []

    def speech_gap_at(self, t):
        self.asked.append(t)
        return self.gap


def _adapter_with(receiver: VoiceReceiver) -> DiscordAdapter:
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._voice_receivers[_GUILD] = receiver
    adapter._voice_text_channels = {_GUILD: 700}
    adapter._is_allowed_user = MagicMock(return_value=True)
    adapter._reset_voice_timeout = MagicMock()
    return adapter


@pytest.mark.asyncio
async def test_listen_loop_uses_the_receivers_mixer_not_the_guilds_current_one():
    receiver = _receiver()
    mixer = receiver.mixer = _FakeMixer(0.0)  # the connection that captured the speech was speaking
    adapter = _adapter_with(receiver)
    adapter._voice_mixers[_GUILD] = _FakeMixer(None)  # a later reconnect's mixer knows nothing
    last = time.monotonic() - 1.1
    _speak(receiver, 2.0, last)
    seen = []
    adapter._process_voice_input = AsyncMock(side_effect=lambda *a, **k: seen.append(k.get("playback_gap")))
    receiver._running = True
    check = receiver.check_silence

    def once():
        receiver._running = False
        return check()

    receiver.check_silence = MagicMock(side_effect=once)
    await adapter._voice_listen_loop(_GUILD)
    assert seen == [0.0] and mixer.asked == [last]


@pytest.mark.asyncio
async def test_leave_flush_is_measured_with_the_capturing_mixer():
    receiver = _receiver()
    mixer = receiver.mixer = _FakeMixer(0.0)
    adapter = _adapter_with(receiver)
    _speak(receiver, 0.6, 100.0)  # still speaking when /voice leave arrives
    seen = []
    adapter._process_voice_input = AsyncMock(side_effect=lambda *a, **k: seen.append(k.get("playback_gap")))
    await adapter.leave_voice_channel(_GUILD)
    assert seen == [0.0] and mixer.asked == [100.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("install_fails", [False, True])
async def test_rejoin_binds_only_the_mixer_this_join_installed(monkeypatch, install_fails):
    """review c1: a rejoin whose mixer install fails must not borrow the previous connection's mixer."""
    from plugins.platforms.discord import adapter as mod
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._client = MagicMock()
    adapter._voice_fx_cfg = {"enabled": True}
    adapter._reset_voice_timeout = MagicMock()
    adapter._voice_listen_loop = AsyncMock()
    adapter._bind_voice_text_channel = MagicMock()
    old_vc, old_mixer = SimpleNamespace(is_connected=lambda: False), _FakeMixer(0.0)
    adapter._voice_clients[_GUILD], adapter._voice_mixers[_GUILD] = old_vc, old_mixer
    new_vc, new_mixer = MagicMock(), _FakeMixer(0.5)
    receiver = SimpleNamespace(_vc=new_vc, mixer=None, start=MagicMock())
    channel = SimpleNamespace(guild=SimpleNamespace(id=_GUILD), connect=AsyncMock(return_value=new_vc))

    async def install(guild_id, vc):
        if install_fails:
            raise RuntimeError("fake")
        adapter._voice_mixers[guild_id] = new_mixer

    class _FakeReceiverClass:
        SILENCE_THRESHOLD = VoiceReceiver.SILENCE_THRESHOLD

        def __new__(cls, *a, **k):
            return receiver

    monkeypatch.setattr(mod, "VoiceReceiver", _FakeReceiverClass)
    monkeypatch.setattr(adapter, "_install_voice_mixer", install)
    assert await adapter.join_voice_channel(channel)
    assert receiver.mixer is (None if install_fails else new_mixer)


# --- the probe: log line, kept candidates, unchanged existing line ---------------------------

async def _process(adapter, transcript, gap, caplog):
    adapter._voice_input_callback = AsyncMock()
    with patch("plugins.platforms.discord.adapter.VoiceReceiver.pcm_to_wav",
               side_effect=lambda pcm, path: Path(path).write_bytes(b"RIFFwav")), \
         patch("tools.transcription_tools.transcribe_audio",
               return_value={"success": True, "transcript": transcript}), \
         caplog.at_level(logging.INFO, logger="plugins.platforms.discord.adapter"):
        await adapter._process_voice_input(_GUILD, _USER, b"\x01" * 100, 700, playback_gap=gap)
    return adapter._voice_input_callback.await_count


def test_plugin_reads_stop_phrases_like_the_tools_loader(monkeypatch):
    import hermes_cli.config as hc
    from plugins.platforms.discord import voice_short_gate as vg
    from tools.voice_mode_transcript import _load_voice_stop_phrases
    for cfg in ({}, {"voice": {"stop_phrases": ["切って", " Bye "]}}, {"voice": {"stop_phrases": "やめ"}},
                {"voice": {"stop_phrases": []}}, {"voice": {"stop_phrases": {"x": 1}}}, {"voice": "bad"},
                {"voice": {"stop_phrases": ["ok", 3, None, ""]}}):
        monkeypatch.setattr(hc, "load_config", lambda cfg=cfg: cfg)
        assert vg.configured_stop_phrases() == tuple(_load_voice_stop_phrases()), cfg


@pytest.mark.asyncio
async def test_a_tiny_gap_is_logged_nonzero(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    await _process(_adapter_with(_receiver()), "ありがとう", 1e-6, caplog)
    probes = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Voice gate probe:")]
    assert PROBE_RE.search(probes[0]).group(3) == "0.000001"


@pytest.mark.asyncio
async def test_a_failed_json_write_leaves_no_final_json(tmp_path, monkeypatch, caplog):
    from plugins.platforms.discord import adapter as mod
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def half_write(path, row):
        Path(path).write_text('{"transcript":', encoding="utf-8")
        raise OSError("disk full")

    monkeypatch.setattr(mod, "_write_json_file", half_write)
    assert await _process(_adapter_with(_receiver()), "ありがとう", 0.0, caplog) == 1
    assert not list((tmp_path / "cache" / "voice-gate-candidates").glob("*.json"))


@pytest.mark.asyncio
async def test_probe_excludes_a_configured_stop_phrase(tmp_path, monkeypatch, caplog):
    import hermes_cli.config as hc
    monkeypatch.setattr(hc, "load_config", lambda: {"voice": {"stop_phrases": ["切って"]}})
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = _adapter_with(_receiver())
    await _process(adapter, "切って", 0.0, caplog)
    probes = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Voice gate probe:")]
    assert probes and probes[0].endswith("candidate=False"), probes


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript,gap,candidate", [
    ("ありがとう", 0.0, True),
    ("ありがとう", 0.3, False),
    ("ありがとう", None, False),
    ("止めて", 0.0, False),
    ("あれなんか前よりさ、結構あの反応が悪くなってる", 0.0, False),
])
async def test_probe_logs_and_keeps_only_candidates_and_never_drops(tmp_path, monkeypatch, caplog,
                                                                     transcript, gap, candidate):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = _adapter_with(_receiver())
    assert await _process(adapter, transcript, gap, caplog) == 1, "phase 0 must not drop anything"
    probes = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Voice gate probe:")]
    assert len(probes) == 1 and probes[0].endswith(f"candidate={candidate}"), probes
    assert PROBE_RE.search(probes[0]), "the --gate-a report would not read this line"
    kept = sorted((tmp_path / "cache" / "voice-gate-candidates").glob("*.json")) \
        if (tmp_path / "cache" / "voice-gate-candidates").exists() else []
    assert len(kept) == (1 if candidate else 0)
    if candidate:
        row = json.loads(kept[0].read_text(encoding="utf-8"))
        assert row["transcript"] == transcript and row["playback_gap"] == gap
        assert kept[0].with_suffix(".wav").exists()
        assert f"id={row['id']} " in probes[0]
    gap_logged = PROBE_RE.search(probes[0]).group(3)
    assert gap_logged == ("none" if gap is None else f"{gap:.6f}")
    if candidate:
        assert not list((tmp_path / "cache" / "voice-gate-candidates").glob(".*.tmp")), "temp file left"
    counts = [m for r in caplog.records if (m := VOICE_COUNT_RE.search(r.getMessage()))]
    assert [int(m.group(2)) for m in counts] == [len(transcript)], "existing line changed"
