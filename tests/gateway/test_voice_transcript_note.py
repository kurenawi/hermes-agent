"""Speech transcripts reach the agent with a mis-hearing note and the ``stt.glossary``; the
transcript itself, typed messages, and an unset glossary stay exactly as before."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionEntry, SessionSource
from gateway.turn_context import TurnContext
from gateway.voice_transcript_note import misheard_note, spoken_transcript_note
from run_agent import AIAgent
from tests.fixtures.storage_read import transcript_rows

GLOSSARY_CONFIG = {"stt": {"glossary": {"OrbStack": ["オーブスタック"], "別途": "ベッド"}}}
NOTE_MARK = "may contain mis-heard words"


class _TurnObserved(BaseException):
    """Stop after the real prologue, before any main-model network request."""


async def _run_turn(tmp_path, monkeypatch, event, config):
    """Drive a real gateway turn up to the first model call; return (what the model is sent for the
    user message, stored user contents)."""
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda *a, **k: config)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    source = event.source
    entry = SessionEntry(session_id="asr-note", session_key="discord:asr-note",
                         created_at=datetime(2026, 1, 1), updated_at=datetime(2026, 1, 1))
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.adapters = {}
    runner._get_proxy_url = lambda: None
    runner.hooks = SimpleNamespace(emit=AsyncMock())
    runner._hmwa_resolve_session = AsyncMock(return_value=(source, entry, entry.session_key))
    runner._hmwa_open_session = AsyncMock(return_value=(False, True))
    runner._set_session_env = lambda context: {}
    runner._clear_session_env = lambda tokens: None
    runner._pinned_session_context_prompt = lambda *args, **kwargs: ""
    runner._hmwa_acquire_turn_lease = AsyncMock()
    runner._mark_durable_active_turn = AsyncMock()
    runner.session_store = object()
    runner._async_session_store = SimpleNamespace(_store=runner.session_store, load_transcript=AsyncMock(return_value=[]))
    runner._hmwa_run_session_hygiene = AsyncMock(return_value=[])
    runner._hmwa_first_contact_notes = AsyncMock()
    runner._voice_channel_sidecar_note = lambda *args: None
    runner._consume_pending_native_image_paths = lambda key: []
    runner._adapter_for_source = lambda source: None
    runner._bind_adapter_run_generation = lambda *args: None

    async def propagate_error(exc, *args):
        raise exc
    runner._hmwa_agent_error_reply = propagate_error

    from persistence_assembly import open_persistence, profile_scope
    db = open_persistence(profile_scope(home=tmp_path))
    agent = AIAgent(persistence=db, model="test-model", api_key="test-key", base_url="http://127.0.0.1:1/v1",
                    platform="discord", session_id=entry.session_id, enabled_toolsets=[],
                    quiet_mode=True, skip_memory=True, skip_context_files=True)
    agent.compression_enabled = False
    def observe_model(agent, messages):
        raise _TurnObserved

    monkeypatch.setattr("agent.conversation_loop.begin_iteration", observe_model)
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **k: None)
    defaults = TurnContext()
    display = SimpleNamespace(**{name: getattr(defaults, name) for name in runner._DISPLAY_TO_TURN_CTX})
    display.platform_key = "discord"
    display.resolve_display_setting = lambda *args: False
    runner._run_agent_display_settings = lambda source: display

    def run_without_delivery(ctx, worker, *args):
        # The real wiring arms the agent with the staged notes (TurnRunner.run_sync) before the loop.
        from gateway.session_surface import arm_surface_turn
        arm_surface_turn(agent, runner._consume_pending_turn_sidecar_notes(ctx.session_key), voice_turn=ctx.voice_turn)
        worker._native_image_run_message = lambda: ctx.message
        worker._run_conversation_with_approval(agent, [], None, ctx.persist_user_message, ctx.persist_user_timestamp)

    runner._run_agent_bind_turn_wiring = run_without_delivery
    runner._run_agent = runner._run_agent_inner
    try:
        with pytest.raises(_TurnObserved):
            await runner._handle_message_with_agent(event, source, entry.session_key, 1)
        user_rows = [row for row in transcript_rows(db, entry.session_id) if row["role"] == "user"]
        # What the model is sent for this row: the api_content sidecar when one was stamped.
        sent = user_rows[0]["api_content"] or user_rows[0]["content"]
        return sent, [row["content"] for row in user_rows]
    finally:
        agent.close()
        db.close()


def _source():
    return SessionSource(platform=Platform.DISCORD, chat_id="channel", user_id="user", user_name="pacy")


TRANSCRIPT = "オーブスタックの設定はベッドで送るね"


@pytest.mark.asyncio
async def test_voice_channel_utterance_reaches_the_agent_with_the_note_and_is_stored_as_heard(tmp_path, monkeypatch):
    event = MessageEvent(text=TRANSCRIPT, source=_source(), message_type=MessageType.VOICE, spoken_transcript=True)
    model_input, stored = await _run_turn(tmp_path, monkeypatch, event, GLOSSARY_CONFIG)
    assert model_input.startswith(TRANSCRIPT)
    assert "this user message was transcribed from speech" in model_input and NOTE_MARK in model_input
    assert "OrbStack: オーブスタック" in model_input and "別途: ベッド" in model_input
    # The note rides beside the message: the stored user text is the transcript, byte for byte.
    assert stored == [TRANSCRIPT]


@pytest.mark.asyncio
@pytest.mark.parametrize("message_type, spoken, config", [
    (MessageType.TEXT, False, GLOSSARY_CONFIG),    # typed text never gets it
    # Discord types a typed reply to a voice message VOICE; when that clip could not be fetched the
    # event reaches the turn as VOICE text with no media. It was typed, so no note.
    (MessageType.VOICE, False, GLOSSARY_CONFIG),
    (MessageType.VOICE, True, {}),                 # unset glossary: upstream behaviour
    (MessageType.VOICE, True, {"stt": {"glossary": {}}}),
])
async def test_typed_text_or_unset_glossary_gets_no_note(tmp_path, monkeypatch, message_type, spoken, config):
    event = MessageEvent(text=TRANSCRIPT, source=_source(), message_type=message_type, spoken_transcript=spoken)
    model_input, stored = await _run_turn(tmp_path, monkeypatch, event, config)
    assert TRANSCRIPT in model_input
    assert NOTE_MARK not in model_input
    assert stored == [TRANSCRIPT]


@pytest.mark.asyncio
async def test_a_voice_channel_utterance_is_marked_spoken_where_it_is_built(tmp_path):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.adapters, runner._voice_mode, runner._session_db = {}, {}, None
    runner.session_store = MagicMock()
    runner._is_user_authorized = lambda source: True
    adapter = AsyncMock()
    adapter._voice_text_channels, adapter._voice_sources = {111: 123}, {}
    adapter._client = MagicMock()
    adapter._client.get_channel = MagicMock(return_value=AsyncMock())
    adapter.handle_message = AsyncMock()
    adapter._thread_id_and_chat_for_channel = MagicMock(return_value=(None, "123"))
    adapter.build_source = MagicMock(side_effect=lambda **kw: SessionSource(platform=Platform.DISCORD, **kw))
    runner.adapters[Platform.DISCORD] = adapter
    await runner._handle_voice_channel_input(111, 42, TRANSCRIPT)
    event = adapter.handle_message.call_args[0][0]
    assert (event.text, event.spoken_transcript) == (TRANSCRIPT, True)


@pytest.mark.asyncio
async def test_native_admission_keeps_the_spoken_mark(tmp_path, monkeypatch):
    """Every inbound event is replayed from its admission envelope; a queued utterance keeps its mark."""
    from gateway.session_authority import initialize_session_authority
    from gateway.session_envelope import restore_native
    from persistence_assembly import close_stores_under
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    chat = "15551234567@s.whatsapp.net"
    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", "15551234567")
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={"session_path": str(tmp_path / "wa")}))
    adapter.gateway_runner, runner.adapters = runner, {Platform.WHATSAPP: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="spoken")
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id=chat, user_id=chat, chat_type="dm")
    try:
        replays = {}
        for message_id, spoken in (("s1", True), ("s2", False)):
            receipt = await authority.admit_native(MessageEvent(
                text=TRANSCRIPT, source=source, message_id=message_id,
                message_type=MessageType.VOICE, spoken_transcript=spoken))
            rows = authority.persistence.admissions.list(session_id=receipt.ref.session_id, pending_only=False)
            row = next(r for r in rows if r.request_id == message_id)
            replays[message_id] = restore_native(row.payload, runner)
        assert replays["s1"].spoken_transcript is True
        assert replays["s2"].spoken_transcript is False
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


def _clip_runner():
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=True)
    runner._has_setup_skill = lambda: False
    return runner


@pytest.mark.asyncio
async def test_voice_clips_get_one_note_after_their_unchanged_transcripts(monkeypatch):
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda *a, **k: GLOSSARY_CONFIG)
    heard = iter(["オーブスタックを入れた", "ベッドで送る"])
    with patch("tools.transcription_tools.transcribe_audio",
               side_effect=lambda *a, **k: {"success": True, "transcript": next(heard), "provider": "local"}):
        text, transcripts = await _clip_runner()._enrich_message_with_transcription(
            "", ["/tmp/cache/audio/a.ogg", "/tmp/cache/audio/b.ogg"])
    # The echo and the quoted transcripts are exactly what STT returned.
    assert transcripts == ["オーブスタックを入れた", "ベッドで送る"]
    assert '"オーブスタックを入れた"' in text and '"ベッドで送る"' in text
    assert text.count(NOTE_MARK) == 1
    assert text.index(NOTE_MARK) > text.index('"ベッドで送る"')
    assert "OrbStack: オーブスタック" in text


@pytest.mark.asyncio
async def test_a_typed_reply_to_a_voice_note_is_not_called_spoken(monkeypatch):
    """Telegram (and Discord) hand a typed reply the replied-to voice note as a clip: the note names
    the quoted transcript, never the user's own typed message."""
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda *a, **k: GLOSSARY_CONFIG)
    with patch("tools.transcription_tools.transcribe_audio",
               return_value={"success": True, "transcript": "オーブスタック", "provider": "local"}):
        text, _ = await _clip_runner()._enrich_message_with_transcription("確認します", ["/tmp/cache/audio/a.ogg"])
    assert "確認します" in text and '"オーブスタック"' in text
    assert "the quoted voice transcript above came from speech recognition" in text
    assert "this user message was transcribed" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("config, result", [
    ({}, {"success": True, "transcript": "hello", "provider": "local"}),        # unset glossary
    (GLOSSARY_CONFIG, {"success": False, "error": "boom"}),                     # nothing was transcribed
])
async def test_voice_clip_without_glossary_or_transcript_gets_no_note(monkeypatch, config, result):
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda *a, **k: config)
    with patch("tools.transcription_tools.transcribe_audio", return_value=result), \
         patch("tools.transcription_tools.transcribe_audio_local_fallback", return_value={"success": False}):
        text, _ = await _clip_runner()._enrich_message_with_transcription("", ["/tmp/cache/audio/a.ogg"])
    assert NOTE_MARK not in text


def test_a_voice_message_with_its_clip_is_left_to_the_enrichment_note():
    """A voice message's clip gets the note when transcribed; the sidecar must not add a second."""
    event = MessageEvent(text="caption", source=_source(), message_type=MessageType.VOICE,
                         media_urls=["/tmp/cache/audio/a.ogg"], media_types=["audio/ogg"])
    assert spoken_transcript_note(event, GLOSSARY_CONFIG) is None


def test_glossary_entries_accept_a_string_a_list_or_nothing():
    note = misheard_note({"stt": {"glossary": {"Irodori TTS": ["いろどり", "彩り"], "macOS": "マックオエス",
                                               "Haas": None, "  ": ["x"]}}}, "x")
    assert "Irodori TTS: いろどり, 彩り | macOS: マックオエス | Haas]" in note
    assert "\n" not in note
