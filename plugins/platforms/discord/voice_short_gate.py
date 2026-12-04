"""Short voice input captured while the bot's own TTS was audible (speaker echo).

Phase 0 (2026-12-05): measurement only. :func:`drop_during_playback` is the rule that would drop
such input; the adapter logs and keeps the candidates it selects so pacy can label them, and the
rule is switched on only after every candidate is labelled and none was really said.

:func:`norm`, :func:`is_short`, :func:`is_stop` and :data:`INTERRUPT_PHRASES` mirror
``gateway/voice_short_gate.py`` (a plugin may not import gateway internals);
``tests/gateway/test_voice_short_gate.py`` checks that the two copies agree.
"""
from __future__ import annotations

import unicodedata
from typing import Optional

# Provisional, decided from the Phase 0 labels independently of the gateway's busy limit.
GATE_A_MAX_CHARS = 5
# A capture whose last packet arrived at most this long after the bot's last speech frame counts
# as "during playback". Provisional (0.0 = only while a speech frame was being sent).
PLAYBACK_GAP_MAX = 0.0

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


def configured_stop_phrases() -> tuple[str, ...]:
    """``voice.stop_phrases`` from config, parsed like tools.voice_mode_transcript
    ._load_voice_stop_phrases (default ("stop",); [] disables; malformed -> default)."""
    default = ("stop",)
    try:
        from hermes_cli.config import load_config
        voice_cfg = load_config().get("voice", {})
        raw = voice_cfg.get("stop_phrases", default) if isinstance(voice_cfg, dict) else default
    except Exception:
        return default
    if isinstance(raw, str):
        raw = [raw]
    if isinstance(raw, (list, tuple)):
        return tuple(str(p).strip().lower() for p in raw
                     if isinstance(p, (str, int, float)) and str(p).strip())
    return default


def interrupt_phrases() -> tuple[str, ...]:
    return INTERRUPT_PHRASES + configured_stop_phrases()


def playing(playback_gap: Optional[float], gap_max: float = PLAYBACK_GAP_MAX) -> Optional[bool]:
    """None (no playback record for the capturing connection) stays None."""
    return None if playback_gap is None else playback_gap <= gap_max


def drop_during_playback(text: str, playing_at_end: Optional[bool],
                         stop_phrases: tuple[str, ...] = INTERRUPT_PHRASES,
                         max_chars: int = GATE_A_MAX_CHARS) -> bool:
    """True -> this transcript would not become a turn. Unknown playback (None) never drops."""
    return (playing_at_end is True and is_short(text, max_chars)
            and not is_stop(text, stop_phrases))
