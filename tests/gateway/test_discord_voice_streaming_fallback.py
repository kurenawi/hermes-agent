"""Discord voice streaming for providers with no chunked API, and the voice-receiver cut-off.

Covers the local port of PR #105299 on top of the edge (default) provider:

- the gateway streaming consumer falls back to per-sentence ``text_to_speech_tool`` synthesis
  only when the delivery adapter can play a PCM stream for the chat (Discord voice), so every
  other adapter keeps its whole-file TTS path;
- ``SyncSentencePCMStreamer`` turns the sync provider's audio file into int16 mono PCM at its
  declared rate and cleans its temp files;
- the Discord voice receiver ends an utterance after 1.0 s of silence (configurable);
- the first PCM of a streamed reply logs one line a log-parsing tool depends on.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import sys
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

import gateway.run  # /stop imports it lazily; load it at collection like the /stop tests
from gateway.platforms.base import AudioFormat, StreamingTTSHandle
from gateway.streaming_tts_consumer import StreamingTTSConsumer
from tools import tts_streaming
from tools.tts_streaming import SyncSentencePCMStreamer

EDGE_CONFIG = {"provider": "edge", "edge": {"voice": "ja-JP-NanamiNeural"}, "streaming": {"min_len": 6}}


class _Adapter:
    """Minimal delivery adapter; ``supports`` is what ``supports_streaming_tts`` answers."""

    name = "fake"

    def __init__(self, supports):
        self._supports = supports
        self.probes: list[AudioFormat] = []
        self.written: list[bytes] = []
        self.finished = 0

    def supports_streaming_tts(self, chat_id, audio_format):
        self.probes.append(audio_format)
        return self._supports

    async def begin_streaming_tts(self, chat_id, audio_format, metadata=None):
        return StreamingTTSHandle(chat_id=chat_id, audio_format=audio_format)

    async def write_streaming_tts(self, handle, chunk):
        self.written.append(chunk)

    async def finish_streaming_tts(self, handle, *, interrupted=False):
        self.finished += 1

    async def abort_streaming_tts(self, handle, error=None):
        handle.aborted = True


def _consumer(adapter, monkeypatch, *, chunked=None):
    monkeypatch.setattr(tts_streaming, "resolve_streaming_provider", lambda *a, **k: chunked)
    loop = asyncio.new_event_loop()
    try:
        return StreamingTTSConsumer(adapter, "900", dict(EDGE_CONFIG), loop)
    finally:
        loop.close()


def _write_wav(path, seconds=0.5, rate=22050):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x10\x00" * int(rate * seconds))


def _fake_tts(written_paths):
    """A ``text_to_speech_tool`` stand-in that writes a WAV beside the requested path (as an
    opus/format rewrite would) and reports it in the JSON envelope."""
    def tool(text, output_path=None, **_kwargs):
        actual = os.path.splitext(output_path)[0] + ".wav"
        _write_wav(actual)
        written_paths.append(actual)
        return json.dumps({"success": True, "file_path": actual, "file_paths": [actual]})
    return tool


# ---------------------------------------------------------------------------
# (a) per-sentence fallback activates only when the adapter streams
# ---------------------------------------------------------------------------


class TestSyncSentenceFallbackGate:
    def test_edge_on_a_streaming_adapter_gets_the_sentence_fallback(self, monkeypatch):
        adapter = _Adapter(supports=True)
        consumer = _consumer(adapter, monkeypatch)
        assert consumer.active is True
        assert isinstance(consumer._streamer, SyncSentencePCMStreamer)
        # The provider is still the user's own: the streamer goes through text_to_speech_tool,
        # which reads tts.provider itself, so the config is handed over untouched.
        assert consumer._streamer.tts_config["provider"] == "edge"
        assert consumer._audio_format == AudioFormat(sample_rate=24000, channels=1, sample_width=2)
        assert adapter.probes == [AudioFormat(sample_rate=24000, channels=1, sample_width=2)]

    @pytest.mark.parametrize("answer", [False, None, MagicMock(), "yes"])
    def test_adapters_that_do_not_stream_keep_the_whole_file_path(self, monkeypatch, answer):
        consumer = _consumer(_Adapter(supports=answer), monkeypatch)
        assert consumer.active is False
        assert consumer._streamer is None

    def test_base_adapter_default_keeps_the_whole_file_path(self, monkeypatch):
        from gateway.platforms.base import BasePlatformAdapter

        adapter = SimpleNamespace(
            name="telegram",
            supports_streaming_tts=lambda chat_id, fmt: BasePlatformAdapter.supports_streaming_tts(
                SimpleNamespace(), chat_id, fmt))
        consumer = _consumer(adapter, monkeypatch)
        assert consumer.active is False

    def test_probe_failure_keeps_the_whole_file_path(self, monkeypatch):
        def boom(chat_id, fmt):
            raise RuntimeError("adapter torn down")
        consumer = _consumer(SimpleNamespace(name="x", supports_streaming_tts=boom), monkeypatch)
        assert consumer.active is False

    def test_a_chunked_streamer_is_never_replaced(self, monkeypatch):
        chunked = SimpleNamespace(sample_rate=16000, channels=1, sample_width=2, stream=lambda t: iter(()))
        adapter = _Adapter(supports=True)
        consumer = _consumer(adapter, monkeypatch, chunked=chunked)
        assert consumer._streamer is chunked
        assert adapter.probes == []  # resolved streamer wins without probing for the fallback

    def test_resolver_still_reports_no_chunked_api_for_edge(self):
        # The fallback is gateway-only: the CLI keeps its own sync pipeline for edge.
        assert tts_streaming.resolve_streaming_provider(dict(EDGE_CONFIG)) is None

    def test_sentences_reach_the_adapter_as_pcm(self, monkeypatch, tmp_path):
        """End to end through the consumer: each sentence is synthesised separately, in order."""
        scratch = _scratch_tempdir(monkeypatch, tmp_path)
        written: list[str] = []
        spoken: list[str] = []
        fake = _fake_tts(written)

        def tool(text, output_path=None, **kw):
            spoken.append(text)
            return fake(text, output_path=output_path, **kw)

        monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", tool)
        monkeypatch.setattr(tts_streaming, "_decode_audio_to_pcm",
                            lambda path, rate, ch, timeout: b"\x01\x00" * rate)  # 1 s per sentence
        adapter = _Adapter(supports=True)

        async def run():
            loop = asyncio.get_running_loop()
            monkeypatch.setattr(tts_streaming, "resolve_streaming_provider", lambda *a, **k: None)
            consumer = StreamingTTSConsumer(adapter, "900", dict(EDGE_CONFIG), loop)
            consumer.start()
            consumer.on_delta("こんにちは。今日はいい天気だね。")
            consumer.finish()
            assert await consumer.wait_complete(timeout=5)
            return consumer

        consumer = asyncio.run(run())
        assert spoken == ["こんにちは。", "今日はいい天気だね。"]
        assert sum(len(c) for c in adapter.written) == 2 * 24000 * 2
        assert consumer.suppress_whole_file is True and adapter.finished == 1
        assert not any(os.path.exists(p) for p in written)
        assert os.listdir(scratch) == []  # the requested placeholder is gone too


def _scratch_tempdir(monkeypatch, tmp_path):
    """Point ``tempfile`` at an empty dir so leftover temp audio is observable."""
    import tempfile
    scratch = tmp_path / "tts-scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


# ---------------------------------------------------------------------------
# Every sentence is released as soon as it ends (。！？ need no trailing space) — gateway only
# ---------------------------------------------------------------------------


class TestCJKSentenceCuts:
    def _cut(self, *deltas):
        from gateway.streaming_tts_consumer import VoiceSentenceChunker
        chunker = VoiceSentenceChunker()
        out = []
        for delta in deltas:
            out += chunker.feed(delta)
        return out, chunker.flush()

    def test_full_width_terminators_end_a_sentence_mid_stream(self):
        out, tail = self._cut("こんにちは。今日は", "いい天気だね！散歩", "に行く？")
        assert out == ["こんにちは。", "今日はいい天気だね！"]
        assert tail == ["散歩に行く？"]  # its terminator run may still grow: it ends on flush

    def test_closing_bracket_stays_with_its_sentence(self):
        out, tail = self._cut("彼は「本当にそう思う？」と言った。続きは")
        assert out == ["彼は「本当にそう思う？」", "と言った。"]
        assert tail == ["続きは"]

    def test_short_sentences_are_not_merged(self):
        out, tail = self._cut("はい。うん。そうだね、わかった。")
        assert out == ["はい。", "うん。"]
        assert tail == ["そうだね、わかった。"]

    def test_ascii_rules_unchanged(self):
        out, tail = self._cut("Version 1.5 is out. It works")
        assert out == ["Version 1.5 is out. "]
        assert tail == ["It works"]

    def test_think_blocks_are_still_stripped(self):
        out, tail = self._cut("<think>考え中。", "まだ。</think>はい。")
        assert out == []
        assert tail == ["はい。"]

    def test_shared_cutter_keeps_previous_boundary(self):
        """CLI/TUI speaker and desktop speak-stream share SentenceChunker: its timing is unchanged."""
        cutter = tts_streaming.SentenceChunker.from_config({"streaming": {"min_len": 6}})
        assert cutter.feed("こんにちは。") == []
        assert cutter.flush() == ["こんにちは。"]

    def test_gateway_consumer_enqueues_the_first_japanese_sentence(self, monkeypatch):
        consumer = _consumer(_Adapter(supports=True), monkeypatch)  # EDGE_CONFIG: min_len 6
        consumer.on_delta("こんにちは。")
        assert list(consumer._queue.queue) == []  # 。 may still be followed by ！ or 」
        consumer.on_delta("今日は")
        assert list(consumer._queue.queue) == ["こんにちは。"]


# ---------------------------------------------------------------------------
# SyncSentencePCMStreamer: decode + cleanup
# ---------------------------------------------------------------------------


class TestSyncSentencePCMStreamer:
    @pytest.mark.skipif(shutil.which("ffmpeg") is None and not os.getenv("FFMPEG_PATH"),
                        reason="ffmpeg not installed")
    def test_decodes_the_sync_artifact_to_24k_mono_int16(self, monkeypatch, tmp_path):
        scratch = _scratch_tempdir(monkeypatch, tmp_path)
        written: list[str] = []
        monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", _fake_tts(written))
        chunks = list(SyncSentencePCMStreamer(dict(EDGE_CONFIG)).stream("こんにちは。"))
        pcm = b"".join(chunks)
        # 0.5 s at 22.05 kHz resampled to 24 kHz mono int16 = ~24000 bytes.
        assert abs(len(pcm) - 24000) <= 400
        assert len(pcm) % 2 == 0
        assert all(len(c) <= SyncSentencePCMStreamer._CHUNK_BYTES for c in chunks)
        assert os.listdir(scratch) == []

    def test_all_tts_artifacts_play_in_order(self, monkeypatch, tmp_path):
        """A long sentence split into ordered parts (file_paths) plays every part, then all are removed."""
        scratch = _scratch_tempdir(monkeypatch, tmp_path)
        parts: list[Path] = []

        def fake_tts(*, text, output_path):
            first = Path(output_path).with_suffix(".part01.mp3")
            second = Path(output_path).with_suffix(".part02.mp3")
            first.write_bytes(b"\x01\x00")
            second.write_bytes(b"\x02\x00")
            parts.extend([first, second])
            return json.dumps({
                "success": True,
                "file_path": str(first),
                "file_paths": [str(first), str(second)],
            })

        monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", fake_tts)
        monkeypatch.setattr(tts_streaming, "_decode_audio_to_pcm", lambda path, *_: Path(path).read_bytes())
        streamer = SyncSentencePCMStreamer({"provider": "edge"})
        assert b"".join(streamer.stream("A long sentence.")) == b"\x01\x00\x02\x00"
        assert not any(p.exists() for p in parts)
        assert os.listdir(scratch) == []

    def test_failed_synthesis_raises_and_cleans_up(self, monkeypatch, tmp_path):
        scratch = _scratch_tempdir(monkeypatch, tmp_path)
        monkeypatch.setattr("tools.tts_tool.text_to_speech_tool",
                            lambda text, output_path=None, **kw: json.dumps({"success": False, "error": "edge down"}))
        with pytest.raises(RuntimeError, match="edge down"):
            list(SyncSentencePCMStreamer(dict(EDGE_CONFIG)).stream("こんにちは。"))
        assert os.listdir(scratch) == []


# ---------------------------------------------------------------------------
# (b) end-of-utterance silence: 1.0 s
# ---------------------------------------------------------------------------

def _receiver(**kwargs):
    pytest.importorskip("discord")
    from plugins.platforms.discord.adapter import VoiceReceiver

    conn = SimpleNamespace(secret_key=b"\x00" * 32, dave_session=None, dave_protocol_version=0,
                           dave_downgraded=False, dave_pending_transitions={}, ssrc=999, hook=None,
                           ws=None, add_socket_listener=lambda cb: None, remove_socket_listener=lambda cb: None)
    vc = SimpleNamespace(_connection=conn, channel=SimpleNamespace(members=[]), user=SimpleNamespace(id=1))
    return VoiceReceiver(vc, **kwargs)


def _buffer_speech(receiver, *, silent_for, ssrc=42, user_id=7, seconds=1.0):
    receiver._ssrc_to_user[ssrc] = user_id
    receiver._buffers[ssrc] = bytearray(b"\x01" * int(48000 * 2 * 2 * seconds))
    receiver._last_packet_time[ssrc] = time.monotonic() - silent_for


class TestVoiceSilenceThreshold:
    def test_default_threshold_is_one_second(self):
        receiver = _receiver()
        from plugins.platforms.discord.adapter import VoiceReceiver
        assert VoiceReceiver.SILENCE_THRESHOLD == 1.0
        assert receiver.SILENCE_THRESHOLD == 1.0

    def test_utterance_ends_after_one_second_of_silence(self):
        receiver = _receiver()
        # 2s of speech: shorter utterances are held to be joined with the next one (LIL-668).
        _buffer_speech(receiver, silent_for=1.1, seconds=2.0)
        done = receiver.check_silence()
        assert [user for user, _pcm in done] == [7]

    def test_utterance_still_open_before_one_second(self):
        receiver = _receiver()
        _buffer_speech(receiver, silent_for=0.8)
        assert receiver.check_silence() == []

    def test_threshold_override_applies_per_receiver(self):
        receiver = _receiver(silence_threshold=2.0)
        _buffer_speech(receiver, silent_for=1.5)
        assert receiver.check_silence() == []
        from plugins.platforms.discord.adapter import VoiceReceiver
        assert VoiceReceiver.SILENCE_THRESHOLD == 1.0  # class default untouched

    @pytest.mark.parametrize("raw, expected", [
        (None, 1.0), ("", 1.0), (0.8, 0.8), ("1.2", 1.2), (0.05, 1.0), (99, 1.0), ("soon", 1.0),
        (float("nan"), 1.0),
    ])
    def test_config_value_is_validated(self, monkeypatch, raw, expected):
        pytest.importorskip("discord")
        from plugins.platforms.discord.adapter import DiscordAdapter
        cfg = {"discord": {} if raw is None else {"voice_silence_threshold": raw}}
        monkeypatch.setattr("hermes_cli.config.read_raw_config", lambda: cfg)
        adapter = object.__new__(DiscordAdapter)
        assert adapter._load_voice_silence_threshold() == expected


# ---------------------------------------------------------------------------
# (c) first streamed PCM logs exactly one line per stream
# ---------------------------------------------------------------------------

FIRST_AUDIO = "Streaming TTS first audio in voice channel (guild=%d)"


def _adapter_with_mixer(guild_id=111, chat_id="900"):
    pytest.importorskip("numpy")  # mixer math needs it
    pytest.importorskip("discord")
    from gateway.config import Platform, PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter

    discord_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                               "plugins", "platforms", "discord")
    if discord_dir not in sys.path:
        sys.path.insert(0, discord_dir)
    import voice_mixer as vm

    config = PlatformConfig(enabled=True, extra={})
    config.token = "fake-token"
    adapter = object.__new__(DiscordAdapter)
    adapter.platform = Platform.DISCORD
    adapter.config = config
    adapter._client = MagicMock()
    vc = MagicMock()
    vc.is_connected.return_value = True
    adapter._voice_clients = {guild_id: vc}
    adapter._voice_text_channels = {guild_id: int(chat_id)}
    adapter._voice_mixers = {guild_id: vm.VoiceMixer()}
    adapter._voice_fx_cfg = {"enabled": True, "speech_gain": 1.0, "lead_silence_ms": 0}
    adapter._cancel_voice_timeout = MagicMock()
    adapter._reset_voice_timeout = MagicMock()
    return adapter, guild_id, chat_id


class TestFirstAudioLog:
    def _messages(self, caplog):
        return [r.getMessage() for r in caplog.records if "Streaming TTS first audio" in r.getMessage()]

    def test_logged_once_per_stream_with_the_exact_text(self, caplog):
        adapter, gid, chat_id = _adapter_with_mixer()
        pcm = b"\x00\x10" * 2400

        async def run():
            fmt = AudioFormat(sample_rate=24000, channels=1)
            handle = await adapter.begin_streaming_tts(chat_id, fmt)
            await adapter.write_streaming_tts(handle, pcm)
            await adapter.write_streaming_tts(handle, pcm)
            await adapter.finish_streaming_tts(handle)
            second = await adapter.begin_streaming_tts(chat_id, fmt)
            await adapter.write_streaming_tts(second, pcm)

        with caplog.at_level(logging.INFO):
            asyncio.run(run())
        expected = f"[{adapter.name}] " + FIRST_AUDIO % gid
        assert self._messages(caplog) == [expected, expected]  # one per stream, not per chunk
        assert expected == f"[Discord] Streaming TTS first audio in voice channel (guild={gid})"

    def test_not_logged_before_audio(self, caplog):
        adapter, _gid, chat_id = _adapter_with_mixer()

        async def run():
            handle = await adapter.begin_streaming_tts(chat_id, AudioFormat())
            await adapter.finish_streaming_tts(handle)

        with caplog.at_level(logging.INFO):
            asyncio.run(run())
        assert self._messages(caplog) == []


# ---------------------------------------------------------------------------
# Stream lifetime: cancelled turns, /voice leave, whole-file replies
# ---------------------------------------------------------------------------


class TestCancelledTurnAbortsStream:
    def test_cancel_before_finalize_aborts_audible_consumer(self):
        """/stop cancels the turn before finish(): the audible consumer must still be aborted."""
        from gateway.run_turn import GatewayTurnMixin

        consumer = SimpleNamespace(
            done=False, suppress_whole_file=True, _finished=False,
            finish=Mock(), abort=Mock(), wait_complete=AsyncMock(),
        )
        turn = SimpleNamespace(
            session_key=None, stream_consumer_holder=[None],
            streaming_tts_consumer_holder=[consumer],
        )
        runner = SimpleNamespace(
            _draining=False,
            _streaming_tts_should_abort_on_turn_end=(
                GatewayTurnMixin._streaming_tts_should_abort_on_turn_end
            ),
        )
        asyncio.run(GatewayTurnMixin._run_agent_cleanup_turn_tasks(
            runner, turn, progress_task=None, log_task=None, interrupt_monitor=None,
            _notify_task=None, tracking_task=Mock(), stream_task=None,
        ))
        consumer.abort.assert_called()

    def test_finished_audible_consumer_is_still_detached(self):
        from gateway.run_turn import GatewayTurnMixin

        finished_audible = SimpleNamespace(done=False, suppress_whole_file=True, _finished=True)
        finished_silent = SimpleNamespace(done=False, suppress_whole_file=False, _finished=True)
        assert GatewayTurnMixin._streaming_tts_should_abort_on_turn_end(finished_audible) is False
        assert GatewayTurnMixin._streaming_tts_should_abort_on_turn_end(finished_silent) is True


def _review_adapter():
    """Discord adapter with one live mixer-backed voice connection (guild 1 bound to chat 900)."""
    pytest.importorskip("numpy")
    pytest.importorskip("discord")
    from gateway.config import Platform
    from plugins.platforms.discord import adapter as discord_adapter
    from plugins.platforms.discord.voice_mixer import VoiceMixer

    adapter = object.__new__(discord_adapter.DiscordAdapter)
    adapter.platform = Platform.DISCORD
    adapter._client = None
    adapter._voice_fx_cfg = {"speech_gain": 1.0, "lead_silence_ms": 0}
    adapter._voice_mixers = {1: VoiceMixer()}
    adapter._voice_clients = {
        1: SimpleNamespace(
            is_connected=lambda: True,
            is_playing=lambda: True,
            stop=adapter._voice_mixers[1].cleanup,
            disconnect=AsyncMock(),
        )
    }
    adapter._voice_text_channels = {1: 900}
    adapter._voice_sources = {}
    adapter._voice_locks = {}
    adapter._voice_receivers = {}
    adapter._voice_listen_tasks = {}
    adapter._voice_timeout_tasks = {}
    adapter._cancel_voice_timeout = Mock()
    adapter._reset_voice_timeout = Mock()
    adapter._playback_timeout_for_audio = AsyncMock(return_value=1.0)
    return adapter, discord_adapter


async def _start_reply(adapter):
    handle = await adapter.begin_streaming_tts("900", AudioFormat())
    handle.resampler = SimpleNamespace(feed=lambda pcm: pcm)
    await adapter.write_streaming_tts(handle, b"\x01\x00" * 1920)
    return handle


class TestStreamReleasedOnLeaveAndWholeFile:
    def test_leave_aborts_and_releases_stream(self):
        adapter, _ = _review_adapter()

        async def run():
            handle = await _start_reply(adapter)
            await adapter.leave_voice_channel(1)
            return handle

        handle = asyncio.run(run())
        assert handle.aborted is True  # the consumer's stop condition
        assert 1 not in adapter._voice_stream_handles

    def test_whole_file_reply_does_not_mix_with_previous_stream(self):
        adapter, discord_adapter = _review_adapter()
        mixer = adapter._voice_mixers[1]
        prior_finished: list[bool] = []

        async def run():
            old = await _start_reply(adapter)
            await adapter.finish_streaming_tts(old)  # still draining its buffer

            def play_speech(pcm, *, gain):
                prior_finished.append(old.child.finished)
                mixer.stop_speech()

            with patch.object(mixer, "play_speech", side_effect=play_speech), \
                 patch.object(discord_adapter, "_voice_mixer_module",
                              return_value=SimpleNamespace(decode_to_pcm=lambda _: b"\x02\x00" * 1920)):
                return await adapter.play_tts("900", "fake.mp3")

        result = asyncio.run(run())
        assert result.success is True
        assert prior_finished == [True]


# ---------------------------------------------------------------------------
# Review round 2 (reviewer's repro, kept verbatim in its assertions): every sentence is spoken
# on the voice path, streams are ordered by turn ticket, /stop cuts voice playback, and no
# queued sentence is ever dropped.
# ---------------------------------------------------------------------------

_R2_PCM = b"\x01\x00" * 960


def _r2_connect_fake_vc(adapter):
    from plugins.platforms.discord.voice_mixer import VoiceMixer
    mixer = VoiceMixer()
    adapter._voice_mixers[1] = mixer
    adapter._voice_clients[1] = SimpleNamespace(
        is_connected=lambda: True,
        is_playing=lambda: True,
        stop=mixer.cleanup,
        disconnect=AsyncMock(),
    )
    adapter._voice_text_channels[1] = 900
    return mixer


def _r2_make_adapter():
    pytest.importorskip("numpy")
    pytest.importorskip("discord")
    from gateway.config import Platform
    from plugins.platforms.discord.adapter import DiscordAdapter
    adapter = object.__new__(DiscordAdapter)
    adapter.platform = Platform.DISCORD
    adapter._client = None
    adapter._voice_fx_cfg = {"speech_gain": 1.0, "lead_silence_ms": 0}
    adapter._voice_mixers = {}
    adapter._voice_clients = {}
    adapter._voice_text_channels = {}
    adapter._voice_sources = {}
    adapter._voice_receivers = {}
    adapter._voice_locks = {}
    adapter._voice_listen_tasks = {}
    adapter._voice_timeout_tasks = {}
    adapter._cancel_voice_timeout = Mock()
    adapter._reset_voice_timeout = Mock()
    adapter._stop_typing_with_metadata = AsyncMock()
    _r2_connect_fake_vc(adapter)
    return adapter


def _r2_make_consumer(adapter, min_len=6):
    config = {"provider": "edge"}
    if min_len is not None:
        config["streaming"] = {"min_len": min_len}
    with patch.object(tts_streaming, "resolve_streaming_provider", return_value=None):
        return StreamingTTSConsumer(adapter, "900", config, asyncio.get_running_loop())


def _r2_start(consumer, text):
    task = consumer.start()
    consumer.on_delta(text)
    consumer.finish()
    return task


def _r2_slow_first_sentence(started, release):
    loop = asyncio.get_running_loop()

    def stream(_streamer, text):
        if text.startswith("古い"):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(15):
                raise TimeoutError("test did not release the first synthesis")
        yield _R2_PCM

    return patch.object(tts_streaming.SyncSentencePCMStreamer, "stream", stream)


class TestReviewRound2(unittest.IsolatedAsyncioTestCase):
    async def test_short_first_sentence(self):
        adapter = _r2_make_adapter()
        for min_len, text in [(None, "こんにちは。"), (6, "はい。")]:
            with self.subTest(min_len=min_len):
                consumer = _r2_make_consumer(adapter, min_len)
                consumer.on_delta(text)
                consumer.on_delta("次")  # a sentence is cut once its terminator run is over (F7)
                self.assertEqual(list(consumer._queue.queue), [text])

    async def test_slow_older_reply_does_not_cut_newer_reply(self):
        adapter = _r2_make_adapter()
        started, release = asyncio.Event(), threading.Event()
        with _r2_slow_first_sentence(started, release):
            older_consumer = _r2_make_consumer(adapter)
            older = _r2_start(older_consumer, "古い返事です。")
            try:
                await asyncio.wait_for(started.wait(), 5)
                newer = _r2_start(_r2_make_consumer(adapter), "新しい返事です。")
                await asyncio.wait_for(newer, 5)
                current = adapter._voice_stream_handles[1]
            finally:
                release.set()
                await asyncio.wait_for(asyncio.gather(older, return_exceptions=True), 5)
        self.assertFalse(current.aborted)
        # The refused older reply stays silent and must not come back via whole-file TTS.
        self.assertTrue(older_consumer.superseded)
        self.assertTrue(older_consumer.suppress_whole_file)

    async def test_reply_from_old_connection_stays_out_of_rejoined_vc(self):
        adapter = _r2_make_adapter()
        started, release = asyncio.Event(), threading.Event()
        with _r2_slow_first_sentence(started, release):
            older_consumer = _r2_make_consumer(adapter)
            older = _r2_start(older_consumer, "古い返事です。")
            try:
                await asyncio.wait_for(started.wait(), 5)
                await adapter.leave_voice_channel(1)
                new_mixer = _r2_connect_fake_vc(adapter)
            finally:
                release.set()
                await asyncio.wait_for(asyncio.gather(older, return_exceptions=True), 5)
        self.assertFalse(new_mixer.speech_active)
        self.assertTrue(older_consumer.suppress_whole_file)

    async def test_stop_cuts_audio_after_text_turn_releases_slot(self):
        from gateway.config import Platform
        from gateway.slash_commands import GatewaySlashCommandsMixin
        adapter = _r2_make_adapter()
        handle = await adapter.begin_streaming_tts("900", AudioFormat())
        await adapter.write_streaming_tts(handle, _R2_PCM)
        await adapter.finish_streaming_tts(handle)
        source = SimpleNamespace(platform=Platform.DISCORD, chat_id="900")
        event = SimpleNamespace(source=source, accept_interrupt=Mock())
        entry = SimpleNamespace(session_key="s", session_id="sid")
        runner = SimpleNamespace(
            adapters={Platform.DISCORD: adapter},
            async_session_store=SimpleNamespace(get_or_create_session=AsyncMock(return_value=entry)),
            _running_agents={},
            _hm_stop_owner_turn=AsyncMock(),
            _delivery_adapter_for=Mock(return_value=adapter),
            _same_chat_runs=Mock(return_value=[]),
            _sibling_thread_run_keys=Mock(return_value=[]),
            _chat_scoped_run_keys=Mock(return_value=[]),
            _reply_metadata=Mock(return_value=None),
        )
        with patch("gateway.session_detached.chat_running_key", return_value="s"), \
             patch("tools.async_delegation.interrupt_for_session", return_value=False):
            await GatewaySlashCommandsMixin._handle_stop_command(runner, event)
        self.assertTrue(handle.child.finished)

    async def test_burst_preserves_all_sentences(self):
        adapter = _r2_make_adapter()
        spoken = []

        def stream(_streamer, text):
            spoken.append(text)
            yield _R2_PCM

        consumer = _r2_make_consumer(adapter)
        text = "".join(f"文番号{i:03d}です。" for i in range(257))
        with patch.object(tts_streaming.SyncSentencePCMStreamer, "stream", stream):
            await asyncio.wait_for(_r2_start(consumer, text), 15)
        self.assertEqual(len(spoken), 257)


# ---------------------------------------------------------------------------
# Review round 3 (reviewer's repro, kept verbatim in its assertions): a terminator run split
# across deltas stays one sentence, an older turn's whole-file reply never cuts a stream a newer
# turn began, and /stop while the next turn is busy still cuts the previous reply's audio.
# ---------------------------------------------------------------------------


def _r3_make_adapter():
    pytest.importorskip("numpy")
    pytest.importorskip("discord")
    from gateway.config import Platform
    from plugins.platforms.discord import adapter as discord_adapter
    from plugins.platforms.discord.voice_mixer import VoiceMixer
    adapter = object.__new__(discord_adapter.DiscordAdapter)
    adapter.platform = Platform.DISCORD
    adapter._voice_clients = {1: SimpleNamespace(is_connected=lambda: True)}
    adapter._voice_text_channels = {1: 900}
    adapter._voice_mixers = {1: VoiceMixer()}
    adapter._voice_fx_cfg = {"speech_gain": 1.0, "lead_silence_ms": 0}
    adapter._cancel_voice_timeout = Mock()
    adapter._reset_voice_timeout = Mock()
    adapter._playback_timeout_for_audio = AsyncMock(return_value=10.0)
    adapter._active_sessions = {"session": asyncio.Event()}
    adapter._pending_messages = {}
    adapter._stop_typing_quietly = AsyncMock()
    return adapter


async def _r3_write_first_pcm(adapter):
    from gateway.streaming_tts_consumer import STREAMING_TTS_TICKET_KEY
    ticket = adapter.issue_streaming_tts_ticket("900")
    handle = await adapter.begin_streaming_tts(
        "900", AudioFormat(), metadata={STREAMING_TTS_TICKET_KEY: ticket}
    )
    handle.resampler = SimpleNamespace(feed=lambda pcm: pcm)
    await adapter.write_streaming_tts(handle, _R2_PCM)
    return handle


class TestReviewRound3(unittest.IsolatedAsyncioTestCase):
    def test_split_terminator_and_bracket_stay_with_sentence(self):
        from gateway.streaming_tts_consumer import VoiceSentenceChunker
        chunker = VoiceSentenceChunker()
        clauses = []
        for delta in ("「え！", "？」", "次です。"):
            clauses.extend(chunker.feed(delta))
        clauses.extend(chunker.flush())
        self.assertEqual(clauses, ["「え！？」", "次です。"])

    def test_terminator_run_is_cut_once_the_next_character_arrives(self):
        from gateway.streaming_tts_consumer import VoiceSentenceChunker
        chunker = VoiceSentenceChunker()
        self.assertEqual(chunker.feed("「え！"), [])
        self.assertEqual(chunker.feed("？」"), [])
        self.assertEqual(chunker.feed("次"), ["「え！？」"])  # short: still not merged (min_len ignored)
        self.assertEqual(chunker.feed("です。"), [])
        self.assertEqual(chunker.flush(), ["次です。"])

    async def test_old_whole_file_does_not_cut_new_stream(self):
        from plugins.platforms.discord import adapter as discord_adapter
        adapter = _r3_make_adapter()
        mixer = adapter._voice_mixers[1]
        loop = asyncio.get_running_loop()
        decoding = asyncio.Event()
        release = threading.Event()

        def decode(_path):
            loop.call_soon_threadsafe(decoding.set)
            if not release.wait(10):
                raise TimeoutError("test did not release the old decode")
            return _R2_PCM

        with patch.object(discord_adapter, "_voice_mixer_module",
                          return_value=SimpleNamespace(decode_to_pcm=decode)), \
             patch.object(mixer, "play_speech", side_effect=lambda *a, **kw: mixer.stop_speech()):
            fallback = asyncio.create_task(adapter.play_tts("900", "old-fallback.mp3"))
            try:
                await asyncio.wait_for(decoding.wait(), 5)
                newer = await _r3_write_first_pcm(adapter)
            finally:
                release.set()
                await asyncio.wait_for(fallback, 5)
        self.assertFalse(newer.aborted)

    async def test_old_turn_ticket_keeps_whole_file_off_a_newer_stream(self):
        """The turn's own ticket rides to play_tts: a newer reply that began before the old
        whole-file even started is not cut either, and the stale file is not played."""
        from gateway.streaming_tts_consumer import STREAMING_TTS_TICKET_KEY
        from plugins.platforms.discord import adapter as discord_adapter
        adapter = _r3_make_adapter()
        mixer = adapter._voice_mixers[1]
        old_ticket = adapter.issue_streaming_tts_ticket("900")
        newer = await _r3_write_first_pcm(adapter)
        with patch.object(discord_adapter, "_voice_mixer_module",
                          return_value=SimpleNamespace(decode_to_pcm=lambda _p: _R2_PCM)), \
             patch.object(mixer, "play_speech") as play_speech:
            result = await adapter.play_tts(
                "900", "old-fallback.mp3", metadata={STREAMING_TTS_TICKET_KEY: old_ticket})
        self.assertFalse(newer.aborted)
        play_speech.assert_not_called()
        self.assertFalse(result.success)

    async def test_whole_file_fallback_carries_the_turn_ticket_to_play_tts(self):
        """run_turn records the consumer's ticket when it falls back; the base adapter hands it
        to play_tts in the metadata of that turn's whole-file playback."""
        from gateway.run_turn import GatewayTurnMixin
        from gateway.streaming_tts_consumer import STREAMING_TTS_TICKET_KEY
        adapter = _r3_make_adapter()
        consumer = SimpleNamespace(
            finish=Mock(), wait_complete=AsyncMock(), abort=Mock(), done=True,
            suppress_whole_file=False, ticket=(1, 7),
        )
        turn = SimpleNamespace(streaming_tts_consumer_holder=[consumer], session_key="s", run_generation=3)
        runner = SimpleNamespace(_streaming_tts_should_abort_on_turn_end=Mock(return_value=False))
        await GatewayTurnMixin._run_agent_finalize_streaming_tts(runner, turn, adapter)
        self.assertEqual(adapter._pop_streaming_tts_turn_ticket("s", 3), (1, 7))
        self.assertIsNone(adapter._pop_streaming_tts_turn_ticket("s", 3))  # popped once

        from gateway.config import Platform, PlatformConfig
        from gateway.platforms.base import BasePlatformAdapter, SendResult
        from gateway.platforms.event import MessageEvent, MessageType
        from gateway.session import SessionSource, build_session_key

        class _Base(BasePlatformAdapter):
            connect = disconnect = send_typing = stop_typing = AsyncMock()
            get_chat_info = AsyncMock(return_value={})
            send = AsyncMock(return_value=SendResult(success=True, message_id="1"))

        base = _Base(PlatformConfig(enabled=True, token="t"), Platform.TELEGRAM)
        base._keep_typing = AsyncMock()
        base._should_auto_tts_for_chat = lambda _chat_id: True
        base.play_tts = AsyncMock(return_value=SendResult(success=True))
        event = MessageEvent(text="hi", message_type=MessageType.VOICE, message_id="voice-1",
                             source=SessionSource(platform=Platform.TELEGRAM, chat_id="-1", chat_type="group"))
        session_key = build_session_key(event.source)

        async def handler(_event):
            base._record_streaming_tts_turn_ticket(session_key, "voice-1", (1, 7))
            return "reply text"

        base.set_message_handler(handler)

        def fake_tts(*, text, output_path=None):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"audio")
            return json.dumps({"success": True, "file_path": output_path})

        with patch("tools.tts_tool.check_tts_requirements", return_value=True), \
             patch("tools.tts_tool.text_to_speech_tool", side_effect=fake_tts):
            await base._process_message_background(event, session_key)
        base.play_tts.assert_awaited_once()
        self.assertEqual(base.play_tts.await_args.kwargs["metadata"][STREAMING_TTS_TICKET_KEY], (1, 7))

    async def test_busy_stop_cuts_previous_turn_audio(self):
        from gateway.config import Platform
        from gateway.run_agent_cache import GatewayAgentCacheMixin
        from gateway.run_busy import GatewayBusySessionMixin
        from types import MethodType
        adapter = _r3_make_adapter()
        prior = await _r3_write_first_pcm(adapter)
        await adapter.finish_streaming_tts(prior)
        source = SimpleNamespace(platform=Platform.DISCORD, chat_id="900")
        event = SimpleNamespace(source=source, accept_interrupt=Mock())
        runner = SimpleNamespace(
            _peek_session_state=Mock(return_value=None),
            _interrupt_running_turn=Mock(return_value=2),
            _delivery_adapter_for=Mock(return_value=adapter),
            _thread_metadata_for_source=Mock(return_value=None),
            _overflow_queue=Mock(return_value=[]),
            _drop_turn_slot=Mock(),
        )
        runner._interrupt_and_clear_session = MethodType(
            GatewayAgentCacheMixin._interrupt_and_clear_session, runner
        )
        with patch("gateway.run_plugin_injection.person_input_joined_turn"), \
             patch("tools.async_delegation.interrupt_for_session", return_value=False):
            await GatewayBusySessionMixin._busy_stop_command(runner, event, "session", source)
        self.assertTrue(prior.child.finished)
