"""Short voice transcripts must not cancel a running turn.

Speaker echo of the bot's own TTS and ASR phantoms on noise reach the gateway as 1-5 character
voice transcripts ("ありがとう", "ぺろ", "くれない" on 2026-12-04). Under ``busy_input_mode:
interrupt`` each one aborted the request that was running. A short voice transcript is therefore
queued behind the running turn instead, unless it is a phrase meant to stop it.

The Discord plugin keeps a copy of :func:`norm`, :func:`is_short`, :func:`is_stop` and
:data:`INTERRUPT_PHRASES` (``plugins/platforms/discord/voice_short_gate.py``; a plugin may not
import gateway internals). ``tests/gateway/test_voice_short_gate.py`` checks that both agree.
"""
from __future__ import annotations

import unicodedata

# Every phantom on 2026-12-04 was 1-5 characters; the real voice interrupts were 100+.
GATE_B_MAX_CHARS = 5

# Short ways to stop or cancel (pacy, 2026-12-05). These always interrupt, whatever their length.
INTERRUPT_PHRASES: tuple[str, ...] = (
    "stop", "ストップ", "止めて", "とめて", "止まって", "やめて", "やめ", "待って", "まって",
    "キャンセル", "中止", "取り消し", "黙って", "静かに", "終わり",
)


def norm(text: str) -> str:
    """NFKC, lower-case, without spaces and punctuation."""
    t = unicodedata.normalize("NFKC", text or "").lower()
    return "".join(ch for ch in t if not unicodedata.category(ch).startswith(("P", "Z")))


def is_short(text: str, max_chars: int) -> bool:
    n = len(norm(text))
    return 0 < n <= max_chars


def is_stop(text: str, stop_phrases: tuple[str, ...]) -> bool:
    return norm(text) in {norm(p) for p in stop_phrases}


def demote_short_voice_interrupt(text: str, is_voice: bool, agent_busy: bool,
                                 stop_phrases: tuple[str, ...]) -> bool:
    """True -> queue this busy follow-up instead of interrupting the running turn."""
    return (is_voice and agent_busy and is_short(text, GATE_B_MAX_CHARS)
            and not is_stop(text, stop_phrases))


def interrupt_phrases() -> tuple[str, ...]:
    """Built-in phrases plus ``voice.stop_phrases`` from config."""
    try:
        from tools.voice_mode_transcript import _load_voice_stop_phrases
        extra = tuple(_load_voice_stop_phrases())
    except Exception:
        extra = ()
    return INTERRUPT_PHRASES + extra
