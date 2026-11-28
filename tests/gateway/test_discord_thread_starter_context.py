"""A thread opened from an existing post hands that post to the agent like a reply.

Discord slash commands cannot be sent as replies, and history backfill skips a thread's
starter, so without this the first turn in "Create Thread" on a cron/tips post has no idea
which post it is about. The starter is passed as ``reply_to_*`` on the first turn only.
"""

import sys
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig


def _ensure_discord_mock():
    if "discord" in sys.modules and hasattr(sys.modules["discord"], "__file__"):
        return
    discord_mod = MagicMock()
    discord_mod.Intents.default.return_value = MagicMock()
    discord_mod.Client = MagicMock
    discord_mod.File = MagicMock
    discord_mod.DMChannel = type("DMChannel", (), {})
    discord_mod.Thread = type("Thread", (), {})
    discord_mod.ForumChannel = type("ForumChannel", (), {})
    discord_mod.ui = SimpleNamespace(View=object, button=lambda *a, **k: (lambda fn: fn), Button=object)
    discord_mod.ButtonStyle = SimpleNamespace(success=1, primary=2, secondary=2, danger=3, green=1, grey=2, blurple=2, red=3)
    discord_mod.Color = SimpleNamespace(orange=lambda: 1, green=lambda: 2, blue=lambda: 3, red=lambda: 4, purple=lambda: 5)
    discord_mod.Interaction = object
    discord_mod.Embed = MagicMock
    discord_mod.Object = lambda *, id: SimpleNamespace(id=id)
    discord_mod.Message = type("Message", (), {})
    discord_mod.app_commands = SimpleNamespace(
        describe=lambda **kwargs: (lambda fn: fn),
        choices=lambda **kwargs: (lambda fn: fn),
        Choice=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    ext_mod = MagicMock()
    commands_mod = MagicMock()
    commands_mod.Bot = MagicMock
    ext_mod.commands = commands_mod
    sys.modules.setdefault("discord", discord_mod)
    sys.modules.setdefault("discord.ext", ext_mod)
    sys.modules.setdefault("discord.ext.commands", commands_mod)


_ensure_discord_mock()

import plugins.platforms.discord.adapter as discord_platform
from plugins.platforms.discord.adapter import DiscordAdapter

STARTER_ID = 1573480862941450432
STARTER_TEXT = "🍁 **Hermes tips（朝）: `/thread`**\n- **こんな時に:** これ試したい"


class _NotFound(Exception):
    pass


class FakeDMChannel:
    def __init__(self, channel_id: int = 1):
        self.id = channel_id


class FakeTextChannel:
    def __init__(self, channel_id: int = 10, starter=None):
        self.id = channel_id
        self.name = "hermes-tips"
        self.guild = SimpleNamespace(name="pacyのサーバー")
        self.topic = None
        self._starter = starter
        self.fetch_message = AsyncMock(side_effect=self._fetch)

    async def _fetch(self, message_id):
        if self._starter is not None and self._starter.id == message_id:
            return self._starter
        raise _NotFound(message_id)


class FakeForumChannel(FakeTextChannel):
    def __init__(self, channel_id: int = 11, starter=None):
        super().__init__(channel_id, starter)
        self.type = 15


class FakeThread:
    def __init__(self, channel_id: int, parent):
        self.id = channel_id
        self.name = "🍁 Hermes tips"
        self.parent = parent
        self.parent_id = parent.id
        self.guild = parent.guild
        self.topic = None
        self.starter_message = None  # not cached: real gateway restarts lose the message cache

    def history(self, *, limit, before, after=None, oldest_first=None):
        async def _iter():
            return
            yield
        return _iter()


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setattr(discord_platform.discord, "DMChannel", FakeDMChannel, raising=False)
    monkeypatch.setattr(discord_platform.discord, "Thread", FakeThread, raising=False)
    monkeypatch.setattr(discord_platform.discord, "ForumChannel", FakeForumChannel, raising=False)
    for var in (
        "DISCORD_THREAD_REQUIRE_MENTION", "DISCORD_FREE_RESPONSE_CHANNELS", "DISCORD_ALLOWED_CHANNELS",
        "DISCORD_IGNORED_CHANNELS", "DISCORD_HISTORY_BACKFILL", "DISCORD_ALLOW_BOTS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DISCORD_REQUIRE_MENTION", "false")
    a = DiscordAdapter(PlatformConfig(enabled=True, token="fake-token"))
    a._client = SimpleNamespace(user=SimpleNamespace(id=999))
    a._text_batch_delay_seconds = 0
    a.handle_message = AsyncMock()
    return a


def _starter():
    return SimpleNamespace(id=STARTER_ID, content=STARTER_TEXT, attachments=[])


def _message(channel, *, msg_id=2000, content="これ試したい", reference=None):
    return SimpleNamespace(
        id=msg_id, content=content, mentions=[], attachments=[], reference=reference,
        created_at=datetime.now(UTC), channel=channel,
        author=SimpleNamespace(id=42, display_name="pacy", name="pacy"),
        type=discord_platform.discord.MessageType.default,
    )


async def _event_for(adapter, message):
    adapter.handle_message.reset_mock()
    assert await adapter._handle_message(message) is True
    return adapter.handle_message.await_args.args[0]


@pytest.mark.asyncio
async def test_first_turn_in_message_started_thread_carries_the_post(adapter):
    parent = FakeTextChannel(starter=_starter())
    thread = FakeThread(STARTER_ID, parent)

    event = await _event_for(adapter, _message(thread))

    assert event.reply_to_message_id == str(STARTER_ID)
    assert event.reply_to_text == STARTER_TEXT
    parent.fetch_message.assert_awaited_once_with(STARTER_ID)

    # The gateway turns it into the same pointer a native reply gets.
    from gateway.run_inbound import GatewayInboundMixin
    text = GatewayInboundMixin._prepend_inbound_reply_context(event, event.source, event.text)
    assert text.startswith(f'[Replying to: "{STARTER_TEXT}"]')


@pytest.mark.asyncio
async def test_later_turns_do_not_refetch_the_post(adapter):
    parent = FakeTextChannel(starter=_starter())
    thread = FakeThread(STARTER_ID, parent)
    await _event_for(adapter, _message(thread))

    event = await _event_for(adapter, _message(thread, msg_id=2001, content="次"))

    assert event.reply_to_message_id is None
    assert event.reply_to_text is None
    assert parent.fetch_message.await_count == 1


@pytest.mark.asyncio
async def test_thread_without_starter_post_gets_nothing(adapter):
    """/thread and other message-less threads have no message with the thread's id."""
    parent = FakeTextChannel(starter=None)
    thread = FakeThread(5555, parent)

    event = await _event_for(adapter, _message(thread))

    assert event.reply_to_message_id is None
    assert event.reply_to_text is None


@pytest.mark.asyncio
async def test_explicit_reply_inside_thread_wins(adapter):
    parent = FakeTextChannel(starter=_starter())
    thread = FakeThread(STARTER_ID, parent)
    ref = SimpleNamespace(message_id=777, resolved=SimpleNamespace(id=777, content="別の投稿", attachments=[]))

    event = await _event_for(adapter, _message(thread, reference=ref))

    assert event.reply_to_message_id == "777"
    assert event.reply_to_text == "別の投稿"
    parent.fetch_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_forum_post_threads_are_left_alone(adapter):
    """Forum starters live inside the thread itself, not in the parent channel."""
    parent = FakeForumChannel(starter=_starter())
    thread = FakeThread(STARTER_ID, parent)

    event = await _event_for(adapter, _message(thread))

    assert event.reply_to_text is None
    parent.fetch_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_native_slash_first_turn_carries_the_post(adapter, monkeypatch):
    """/skill etc. reach handle_message via _run_simple_slash, not _handle_message."""
    parent = FakeTextChannel(starter=_starter())
    thread = FakeThread(STARTER_ID, parent)
    monkeypatch.setattr(adapter, "_check_slash_authorization", AsyncMock(return_value=True))
    monkeypatch.setattr(adapter, "_defer_unless_expired", AsyncMock(return_value=False))
    interaction = SimpleNamespace(
        channel=thread, channel_id=STARTER_ID, guild_id=None, guild=None,
        user=SimpleNamespace(id=42, name="pacy", display_name="pacy"),
    )

    await adapter._run_simple_slash(interaction, "/skill imozuru")

    event = adapter.handle_message.await_args.args[0]
    assert event.text == "/skill imozuru"
    assert event.reply_to_message_id == str(STARTER_ID)
    assert event.reply_to_text == STARTER_TEXT


# Inbound dispatch sites that never need the starter: /thread creates a fresh thread with no
# starter post. Anything else that hands an event to the gateway must attach it first.
_NO_STARTER_DISPATCHERS = {"_dispatch_thread_session"}


def test_every_inbound_dispatch_attaches_the_thread_starter():
    """Class guard: a new entry point (button, slash proxy, recovery path) that calls
    handle_message/_enqueue_text_event without _attach_thread_starter_reference would silently
    drop the post again, as the native-slash path once did."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(discord_platform))
    dispatchers = 0
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        called = {
            n.func.attr for n in ast.walk(fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        }
        if not called & {"handle_message", "_enqueue_text_event"}:
            continue
        dispatchers += 1
        if fn.name in _NO_STARTER_DISPATCHERS:
            continue
        assert "_attach_thread_starter_reference" in called, (
            f"{fn.name} dispatches an inbound event without _attach_thread_starter_reference"
        )
    assert dispatchers >= 3  # _handle_message, _run_simple_slash, _dispatch_thread_session
