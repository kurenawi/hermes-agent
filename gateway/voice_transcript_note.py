"""The note that tells the agent a user message came through speech recognition (``stt.glossary``).

Speech recognition writes technical words as katakana or as another word (OrbStack → オーブスタック,
別途 → ベッド), and vocabulary boosting cannot fix that safely: a kana reading also matches inside
longer words. Rewriting the transcript with a text-only LLM breaks sentences that were right, so the
transcript stays exactly as heard and the agent gets one line naming the risk plus the user's
glossary (the written form → how STT has written it) to read the message by sound.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

from gateway.platforms.event import MessageEvent, MessageType


def misheard_note(config: Mapping) -> Optional[str]:
    """The one-line note for a transcribed user message; ``None`` when ``stt.glossary`` is unset
    or empty, which keeps the upstream behaviour (no note). Each glossary entry maps the written
    form to a string or list of the ways STT wrote it; an entry with none still names the term."""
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
    return ("[Speech-to-text: this user message was transcribed from speech and may contain mis-heard "
            "words. Read odd words by their sound and answer what was meant; do not remark on this note. "
            "Glossary (term: how it was mis-heard): " + " | ".join(entries) + "]")


def spoken_transcript_note(event: MessageEvent, config: Mapping) -> Optional[str]:
    """The note for a turn whose text IS a transcript (a Discord voice-channel utterance); ``None``
    for typed text and for voice clips, whose enrichment
    (``_enrich_message_with_transcription``) adds the note next to the transcript it made."""
    from gateway.run import _event_media_is_stt_input
    if event.message_type != MessageType.VOICE or not (event.text or "").strip():
        return None
    if any(_event_media_is_stt_input(event, i) for i in range(len(event.media_urls or []))):
        return None
    return misheard_note(config)
