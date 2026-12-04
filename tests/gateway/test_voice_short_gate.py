"""Short voice transcripts (speaker echo, ASR phantoms) never cancel a running turn.

On 2026-12-04, with ``busy_input_mode: interrupt``, the Discord voice transcripts 「ありがとう」 and
「ぺろ」 (neither said by pacy) each aborted the real request that was running. A 1-5 character
voice transcript now queues behind the running turn on every busy entry point, unless it is a
stop phrase; long voice input, stop phrases and typed text interrupt as before.
"""
import asyncio

import pytest

from gateway import voice_short_gate as gate_b
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_authority import SessionAuthority, initialize_session_authority
from plugins.platforms.discord import voice_short_gate as gate_a

PHANTOMS_12_04 = ["すっ", "スト", "ありがとう", "コクッ", "ワクワク", "ぺろ", "ですね", "くれない", "ん"]
REAL_INTERRUPT = "あとベッドやってほしいよ改善としてさ、別途やってほしい改善として"  # 22:41:48, 100 chars


# --- the rule ------------------------------------------------------------------------------

def test_every_12_04_phantom_is_short_and_queues():
    for text in PHANTOMS_12_04:
        assert gate_b.demote_short_voice_interrupt(text, True, True, gate_b.INTERRUPT_PHRASES), text


@pytest.mark.parametrize("text", ["止めて", "待って", "キャンセル", "ストップ。", "stop", "Stop!", "終わり"])
def test_stop_phrases_still_interrupt_with_default_config(text):
    assert not gate_b.demote_short_voice_interrupt(text, True, True, gate_b.INTERRUPT_PHRASES), text


def test_six_characters_and_typed_text_are_untouched():
    assert not gate_b.demote_short_voice_interrupt("お疲れ様です", True, True, ())
    assert not gate_b.demote_short_voice_interrupt("ok", False, True, ())
    assert not gate_b.demote_short_voice_interrupt(REAL_INTERRUPT, True, True, ())


def test_normalised_length_counts_repeated_backchannel_as_short():
    assert len(gate_b.norm("うん、うん！！")) == 4


def test_pacys_approved_phrase_list():
    # pacy approved this exact list on 2026-12-05; a missing one would stop cancelling a request.
    assert gate_b.INTERRUPT_PHRASES == (
        "stop", "ストップ", "止めて", "とめて", "止まって", "やめて", "やめ", "待って", "まって",
        "キャンセル", "中止", "取り消し", "黙って", "静かに", "終わり")


def test_plugin_copy_agrees_with_gateway_copy():
    """The Discord plugin may not import gateway internals, so it keeps a copy."""
    assert gate_a.INTERRUPT_PHRASES == gate_b.INTERRUPT_PHRASES
    for text in PHANTOMS_12_04 + list(gate_b.INTERRUPT_PHRASES) + ["うん、うん！！", "ＯＫ", REAL_INTERRUPT, ""]:
        assert gate_a.norm(text) == gate_b.norm(text), text
        assert gate_a.is_short(text, 5) == gate_b.is_short(text, 5), text
        assert gate_a.is_stop(text, gate_a.INTERRUPT_PHRASES) == gate_b.is_stop(text, gate_b.INTERRUPT_PHRASES), text


def test_playback_gate_limit_is_independent_of_busy_limit():
    assert not gate_a.drop_during_playback("ありがとう", True, max_chars=4)
    assert gate_b.demote_short_voice_interrupt("ありがとう", True, True, gate_b.INTERRUPT_PHRASES)


def test_playback_gate_fails_open_when_playback_is_unknown():
    assert gate_a.drop_during_playback("ありがとう", True)
    assert not gate_a.drop_during_playback("ありがとう", None)
    assert not gate_a.drop_during_playback("ありがとう", False)
    assert not gate_a.drop_during_playback("止めて", True)
    assert gate_a.playing(None) is None and gate_a.playing(0.0) is True and gate_a.playing(0.5) is False


# --- every busy entry point -------------------------------------------------------------------

class _Agent:
    def __init__(self):
        self.interrupts = []

    def interrupt(self, *args, **_):
        self.interrupts.append(args)

    def get_activity_summary(self):
        return {}


def _voice(source, text, mid="v1", **kw):
    return MessageEvent(text=text, message_type=MessageType.VOICE, source=source, message_id=mid, **kw)


def _runner(tmp_path, monkeypatch):
    runner = GatewayRunner(config=GatewayConfig(sessions_dir=tmp_path / "sessions"))
    source = SessionSource(platform=Platform.DISCORD, chat_id="c1", user_id="u1", chat_type="group")
    key = runner._session_key_for_source(source)
    monkeypatch.setattr(runner, "_agent_has_active_subagents", lambda agent: False)

    async def no_compression(_key):
        return False

    monkeypatch.setattr(runner, "_session_has_compression_in_flight", no_compression)
    return runner, source, key


@pytest.mark.asyncio
@pytest.mark.parametrize("text,mode", [
    ("ありがとう", "queue"), ("ぺろ", "queue"), ("くれない", "queue"),
    ("止めて", "interrupt"), (REAL_INTERRUPT, "interrupt"),
])
async def test_busy_handler_and_authority_resolution(tmp_path, monkeypatch, text, mode):
    """run_busy's busy handler and the authority's _hm_busy_preempt both resolve through here."""
    runner, source, key = _runner(tmp_path, monkeypatch)
    outcome = await runner._resolve_busy_steer_or_redirect(_voice(source, text), key, "interrupt", _Agent())
    assert outcome.effective_mode == mode


@pytest.mark.asyncio
async def test_typed_text_and_voice_notes_keep_interrupting(tmp_path, monkeypatch):
    runner, source, key = _runner(tmp_path, monkeypatch)
    typed = MessageEvent(text="ok", message_type=MessageType.TEXT, source=source, message_id="t1")
    note = _voice(source, "うん", media_urls=[str(tmp_path / "n.ogg")], media_types=["audio/ogg"])
    for event in (typed, note):
        outcome = await runner._resolve_busy_steer_or_redirect(event, key, "interrupt", _Agent())
        assert outcome.effective_mode == "interrupt", event.message_type


@pytest.mark.asyncio
@pytest.mark.parametrize("text,interrupted", [("ありがとう", False), ("止めて", True), (REAL_INTERRUPT, True)])
async def test_running_session_fast_path(tmp_path, monkeypatch, text, interrupted):
    runner, source, key = _runner(tmp_path, monkeypatch)
    agent = _Agent()
    runner._session_state(key).turn.agent = agent
    monkeypatch.setattr(runner, "_effective_busy_input_mode", lambda _source: "interrupt")
    calls, queued = [], []

    async def busy_interrupt(event, *_):
        calls.append(event.text)

    monkeypatch.setattr(runner, "_hm_busy_interrupt", busy_interrupt)
    monkeypatch.setattr(runner, "_queue_or_replace_pending_event", lambda k, e: queued.append(e.text))
    await runner._hm_handle_running_session_message(_voice(source, text), source, key)
    assert bool(calls) is interrupted, (calls, queued)
    assert bool(queued) is not interrupted


@pytest.mark.asyncio
async def test_choice_clarify_is_not_cancelled_by_a_short_voice_transcript(tmp_path, monkeypatch):
    from tools import clarify_gateway as cg
    runner, source, key = _runner(tmp_path, monkeypatch)
    monkeypatch.setattr(runner, "_refused_clarify", lambda event, cid: None)
    entry = cg.register("clar-vg-1", key, "A or B?", ["A", "B"], authority={})
    try:
        assert await runner._hm_clarify_reply(_voice(source, "ぺろ"), source, key) is None
        assert cg.get_pending("clar-vg-1") is not None, "the clarify was cancelled"
        assert getattr(entry, "response", None) is None
        # a long voice reply still moves on (cancels it), as before
        released = await runner._hm_clarify_reply(_voice(source, REAL_INTERRUPT, "v2"), source, key)
        assert released is None and cg.get_pending("clar-vg-1") is None
    finally:
        cg.clear_session(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["skip", "\u017fkip", "SKIP", "9"])
async def test_short_voice_never_skips_or_is_consumed_by_a_choice_clarify(tmp_path, monkeypatch, text):
    from tools import clarify_gateway as cg
    runner, source, key = _runner(tmp_path, monkeypatch)
    monkeypatch.setattr(runner, "_refused_clarify", lambda event, cid: None)
    cg.register("clar-vg-2", key, "A or B?", ["A", "B"], authority={})
    try:
        assert await runner._hm_clarify_reply(_voice(source, text), source, key) is None, text
        assert cg.get_pending("clar-vg-2") is not None, f"short voice {text!r} settled the clarify"
    finally:
        cg.clear_session(key)


@pytest.mark.asyncio
async def test_short_voice_valid_pick_still_answers_a_choice_clarify(tmp_path, monkeypatch):
    from tools import clarify_gateway as cg
    runner, source, key = _runner(tmp_path, monkeypatch)
    monkeypatch.setattr(runner, "_refused_clarify", lambda event, cid: None)
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _source: None)
    cg.register("clar-vg-3", key, "A or B?", ["A", "B"], authority={})
    try:
        assert await runner._hm_clarify_reply(_voice(source, "2"), source, key) == ""
        assert cg.get_pending("clar-vg-3") is None
    finally:
        cg.clear_session(key)


class _Slot:
    def __init__(self):
        self._pending_messages = {}


@pytest.mark.asyncio
async def test_short_voice_during_agent_setup_never_overwrites_a_queued_request(tmp_path, monkeypatch):
    """review c1: while the agent is still being set up, follow-ups share one pending slot."""
    from gateway.run import _AGENT_PENDING_SENTINEL
    runner, source, key = _runner(tmp_path, monkeypatch)
    adapter = _Slot()
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _source: adapter)
    monkeypatch.setattr(runner, "_effective_busy_input_mode", lambda _source: "interrupt")
    monkeypatch.setattr("gateway.run_inbound.pending_setup_busy_notice", lambda *a, **k: None)
    state = runner._session_state(key)
    state.turn.agent = _AGENT_PENDING_SENTINEL
    for i, text in enumerate([REAL_INTERRUPT, "ぺろ", "ですね"]):
        await runner._hm_handle_running_session_message(_voice(source, text, f"v{i}"), source, key)
    queued = [adapter._pending_messages[key].text, *[e.text for e in state.conversation.queued_events]]
    assert queued == [REAL_INTERRUPT, "ぺろ", "ですね"], queued


@pytest.mark.asyncio
async def test_a_later_message_never_overwrites_a_queued_short_voice(tmp_path, monkeypatch):
    """review c2: short voice first, then typed text, during agent setup."""
    from gateway.run import _AGENT_PENDING_SENTINEL
    runner, source, key = _runner(tmp_path, monkeypatch)
    adapter = _Slot()
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _source: adapter)
    monkeypatch.setattr(runner, "_effective_busy_input_mode", lambda _source: "interrupt")
    monkeypatch.setattr("gateway.run_inbound.pending_setup_busy_notice", lambda *a, **k: None)
    state = runner._session_state(key)
    state.turn.agent = _AGENT_PENDING_SENTINEL
    for event in (_voice(source, "ぺろ", "v1"), _voice(source, "ですね", "v2"),
                  MessageEvent(text="続けて", message_type=MessageType.TEXT, source=source, message_id="t3")):
        await runner._hm_handle_running_session_message(event, source, key)
    queued = [adapter._pending_messages[key].text, *[e.text for e in state.conversation.queued_events]]
    assert queued == ["ぺろ", "ですね", "続けて"], queued


CHAT = "15551234567@s.whatsapp.net"


@pytest.mark.asyncio
@pytest.mark.parametrize("text,interrupted", [("ありがとう", False), ("止めて", True)])
async def test_authority_admission_end_to_end(tmp_path, monkeypatch, text, interrupted):
    """Through _handle_message with a durable FIFO: the short transcript is admitted behind the
    running turn and the running agent is not interrupted."""
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", "15551234567")
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={"session_path": str(tmp_path / "wa")}))
    adapter.gateway_runner, runner.adapters = runner, {Platform.WHATSAPP: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="vg")
    runner._wire_adapter_handlers(adapter)

    async def send(chat_id, content, **_):
        return SendResult(success=True, message_id="s")

    monkeypatch.setattr(adapter, "send", send)
    monkeypatch.setattr(runner, "_effective_busy_input_mode", lambda source: "interrupt")
    monkeypatch.setattr(runner, "_handle_message_with_agent", lambda *a, **k: None)
    source = adapter.build_source(chat_id=CHAT, user_id=CHAT, chat_type="group")
    key = runner._session_key_for_source(source)
    agent = _Agent()
    turn = runner._session_state(key).turn
    turn.agent = agent
    turn.event = MessageEvent(text="running request", source=source, message_id="t0")
    try:
        task = asyncio.ensure_future(runner._handle_message(_voice(source, text)))
        from tests.waiting import async_wait_until
        await async_wait_until(lambda: [r for sid in authority.sessions
                                        for r in authority.persistence.admissions.list(session_id=sid, pending_only=False)],
                               timeout=10, what="the voice follow-up admitted")
        task.cancel()
        assert bool(agent.interrupts) is interrupted, agent.interrupts
    finally:
        runner.session_store.close_all_db_handles()


# --- pacy Q10 (2026-12-05): a short voice transcript never approves ---------------------------

@pytest.fixture
def _ja(monkeypatch):
    """pacy runs the gateway in Japanese (display.language: ja)."""
    from agent import i18n
    monkeypatch.setenv("HERMES_LANGUAGE", "ja")
    monkeypatch.setattr(i18n, "get_language", lambda: "ja")
    i18n.reset_language_cache()
    yield
    monkeypatch.undo()
    i18n.reset_language_cache()  # no cached "ja" leaks into later tests



@pytest.mark.asyncio
@pytest.mark.parametrize("text,approves", [("はい", False), ("了解", False), ("ok", False), ("確認", False),
                                           ("いいえ", True), ("キャンセル", True)])
async def test_short_voice_never_approves_a_dangerous_command(tmp_path, monkeypatch, _ja, text, approves):
    """approves=True rows are denies: a spoken deny is fail-safe and still answers."""
    runner, source, key = _runner(tmp_path, monkeypatch)
    calls = []

    async def handler(event):
        calls.append(event.text)

    monkeypatch.setattr("tools.approval.has_blocking_approval", lambda _key: True)
    monkeypatch.setattr(runner, "_handle_approve_command", handler)
    monkeypatch.setattr(runner, "_handle_deny_command", handler)
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _source: None)
    consumed = await runner._route_plaintext_approval_while_busy(_voice(source, text), key)
    assert consumed is approves and bool(calls) is approves, (text, calls)


@pytest.mark.asyncio
async def test_typed_yes_still_approves(tmp_path, monkeypatch, _ja):
    runner, source, key = _runner(tmp_path, monkeypatch)
    calls = []

    async def handler(event):
        calls.append(event.text)

    monkeypatch.setattr("tools.approval.has_blocking_approval", lambda _key: True)
    monkeypatch.setattr(runner, "_handle_approve_command", handler)
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _source: None)
    typed = MessageEvent(text="はい", message_type=MessageType.TEXT, source=source, message_id="t1")
    assert await runner._route_plaintext_approval_while_busy(typed, key) is True
    assert calls == ["/approve"]


@pytest.mark.asyncio
# "キャンセル" is a stop phrase, which always passes the gate, so the deny row uses "いいえ".
@pytest.mark.parametrize("text,resolves", [("はい", False), ("承認", False), ("常に", False), ("いいえ", True), ("キャンセル", True)])
async def test_short_voice_never_confirms_a_destructive_slash_command(tmp_path, monkeypatch, _ja, text, resolves):
    from tools import slash_confirm
    runner, source, key = _runner(tmp_path, monkeypatch)
    choices = []

    async def fake_resolve(_key, _cid, choice):
        choices.append(choice)
        return "done"

    monkeypatch.setattr(slash_confirm, "get_pending", lambda _key: {"confirm_id": "1", "command": "reset"})
    monkeypatch.setattr(slash_confirm, "resolve", fake_resolve)
    monkeypatch.setattr(slash_confirm, "clear_if_stale", lambda _key: None)
    monkeypatch.setattr(runner, "_refused_slash_confirm", lambda *a: None)
    out = await runner._hm_slash_confirm_reply(_voice(source, text), key)
    assert (out is not None) is resolves and bool(choices) is resolves, (text, out, choices)
