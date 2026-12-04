"""The note that tells the agent a user's words came through speech recognition (``stt.glossary``).

Speech recognition writes technical words as katakana or as another word (OrbStack → オーブスタック,
別途 → ベッド), and vocabulary boosting cannot fix that safely: a kana reading also matches inside
longer words. Rewriting the transcript with a text-only LLM breaks sentences that were right, so the
transcript stays exactly as heard and the agent gets one line naming the risk plus the user's
glossary (the written form → how STT has written it) to read it by sound.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

from gateway.platforms.event import MessageEvent

# What the note qualifies. A voice-channel utterance IS the user message; a transcribed clip is only
# the quoted transcript, which may be a replied-to voice note under the user's typed text.
VOICE_CHANNEL_SUBJECT = "this user message was transcribed from speech"
CLIP_SUBJECT = "the quoted voice transcript above came from speech recognition"


def misheard_note(config: Mapping, subject: str) -> Optional[str]:
    """The one-line note for *subject*; ``None`` when ``stt.glossary`` is unset or empty, which keeps
    the upstream behaviour (no note). Each glossary entry maps the written form to a string or list
    of the ways STT wrote it; an entry with none still names the term."""
    stt = config.get("stt") if isinstance(config, Mapping) else None
    glossary = stt.get("glossary") if isinstance(stt, Mapping) else None
    if not isinstance(glossary, Mapping):
        return None
    entries = []
    for term, heard in glossary.items():
        term = str(term).strip()
        heard_as = [heard] if isinstance(heard, str) else heard if isinstance(heard, list) else []
        heard = ", ".join(s for s in (str(h).strip() for h in heard_as) if s)
        if term:
            entries.append(f"{term}: {heard}" if heard else term)
    if not entries:
        return None
    return (f"[Speech-to-text: {subject} and may contain mis-heard words. Read odd words by their sound "
            "and take what was meant; do not remark on this note. "
            "Glossary (term: how it was mis-heard): " + " | ".join(entries) + "]")


def spoken_transcript_note(event: MessageEvent, config: Mapping) -> Optional[str]:
    """The note for a turn whose text IS a transcript (``spoken_transcript``: a Discord voice-channel
    utterance); ``None`` for every other event, including a typed reply Discord types VOICE. Voice
    clips get theirs from ``_enrich_message_with_transcription``, next to the transcript it made."""
    if not event.spoken_transcript or not (event.text or "").strip():
        return None
    return misheard_note(config, VOICE_CHANNEL_SUBJECT)
