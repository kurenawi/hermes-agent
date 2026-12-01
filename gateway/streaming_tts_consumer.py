"""Gateway streaming-TTS consumer — LLM deltas to adapter PCM audio sink.

``on_delta`` (agent worker thread) never blocks: SentenceChunker -> thread-safe queue. The
``_run`` task on the gateway loop drains, synthesises via a ``StreamingTTSProvider`` and writes
PCM so playback starts mid-generation. Outcome: success -> ``completed``; failure before audible
output -> ``suppress_whole_file=False`` (gateway falls back to whole-file TTS); failure after
partial audio -> ``partial`` + suppress (never replay the response from the beginning).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import queue
import re
import threading
from typing import Any, Dict, Optional

from gateway.platforms.base import AudioFormat, StreamingTTSHandle
from tools.tts_streaming import _THINK_BLOCK_RE, _THINK_OPEN_RE, SentenceChunker

logger = logging.getLogger("gateway.streaming_tts_consumer")

_ABORT = object()
_DONE = object()

# Metadata key carrying the adapter's turn ticket into ``begin_streaming_tts`` (see
# ``issue_streaming_tts_ticket`` on the Discord adapter).
STREAMING_TTS_TICKET_KEY = "streaming_tts_ticket"

# A sentence ends at ASCII .!? followed by whitespace (the shared rule), after a full-width 。！？
# run (CJK text puts no space after it), or at a blank line. The run takes every following
# terminator and closing bracket/quote, and is only cut once a character that cannot extend it
# has arrived: the model may send 「え！ and ？」 as separate deltas, and that is one sentence.
_VOICE_CLOSERS = "」』）)】〕〉》”’"
_VOICE_SENTENCE_END_RE = re.compile(
    rf"(?<=[.!?])\s|[。！？][。！？.!?]*[{_VOICE_CLOSERS}]*(?=[^。！？.!?{_VOICE_CLOSERS}])|\n\n")


class VoiceSentenceChunker(SentenceChunker):
    """Gateway-only cutter: every complete sentence is released as soon as the next character
    shows its terminator run is over (or on ``flush()`` at end of text).

    Unlike the shared :class:`SentenceChunker` (CLI/TUI speaker, desktop speak-stream) it never
    holds a short sentence back to merge it with the next one, so ``tts.streaming.min_len`` does
    not apply here: 「はい。」 is spoken while the model is still writing the next sentence.
    ``<think>`` stripping and ``flush()`` are the shared ones."""

    def feed(self, delta: str) -> list[str]:
        self.buf = _THINK_BLOCK_RE.sub("", self.buf + delta)
        if _THINK_OPEN_RE.search(self.buf):
            return []  # open think tag — the closing tag may arrive next delta
        out: list[str] = []
        while m := _VOICE_SENTENCE_END_RE.search(self.buf):
            head, self.buf = self.buf[: m.end()], self.buf[m.end():]
            if head.strip():
                out.append(head)
        return out


class _HandleDeclined(Exception):
    """The adapter declined ``begin_streaming_tts`` when the first PCM chunk arrived."""


class StreamingTTSConsumer:
    """Consumes LLM text deltas and produces streaming PCM audio for an adapter."""

    def __init__(self, adapter: Any, chat_id: str, tts_config: dict[str, Any],
                 loop: asyncio.AbstractEventLoop, *, metadata: Optional[dict[str, Any]] = None,
                 audio_format: Optional[AudioFormat] = None) -> None:
        from tools.tts_streaming import resolve_streaming_provider
        self._adapter, self._chat_id, self._loop = adapter, chat_id, loop
        # Turn ticket, taken now (turn start) so the adapter can order this reply against others
        # and against a later /voice leave, whenever its first PCM arrives.
        self._ticket = self._issue_ticket(adapter, chat_id)
        self._metadata = metadata if self._ticket is None else {
            **(metadata or {}), STREAMING_TTS_TICKET_KEY: self._ticket}
        # Resolved once; None => inactive, gateway falls back to whole-file TTS. A provider with no
        # chunked API (edge, the default) gets the per-sentence sync fallback, but only when this
        # adapter can actually play a PCM stream for the chat (Discord voice); every other adapter
        # keeps the whole-file path exactly as before.
        self._streamer = resolve_streaming_provider(tts_config) or self._sync_sentence_fallback(
            adapter, chat_id, tts_config)
        # Gateway-only cutter: every sentence is spoken as soon as it ends (no min_len merge);
        # the shared SentenceChunker (CLI/TUI/desktop) keeps its timing.
        self._chunker = VoiceSentenceChunker()
        # Provisional: refreshed from the streamer when the handle opens on the first PCM chunk,
        # since an OpenAI-compatible endpoint reports its real rate only in the response (#76466).
        self._audio_format = audio_format or AudioFormat() if self._streamer is None else self._streamer_format()
        # Thread-safe queue of completed clauses plus the _DONE/_ABORT sentinels. Unbounded: a
        # clause is a short string, and dropping one when synthesis lags generation would silently
        # lose a sentence once audio has started (whole-file TTS is suppressed by then).
        self._queue: queue.Queue[Any] = queue.Queue()
        self._handle: Optional[StreamingTTSHandle] = None
        self._task: Optional[asyncio.Task] = None  # drain task, created once by start()
        self._completed = self._partial = self._aborted = False
        self._finished = self._suppress_whole_file = self._superseded = False
        self._lock, self._strip_markdown = threading.Lock(), None  # stripper lazily imported

    @staticmethod
    def _issue_ticket(adapter: Any, chat_id: str) -> Any:
        """The adapter's turn ticket, or None when it does not order streams (looked up on the
        class so a bare Mock adapter never opts in)."""
        if not callable(getattr(type(adapter), "issue_streaming_tts_ticket", None)):
            return None
        try:
            return adapter.issue_streaming_tts_ticket(chat_id)
        except Exception as exc:
            logger.debug("issue_streaming_tts_ticket failed: %s", exc)
            return None

    def _ticket_stale(self) -> bool:
        """True when the adapter says this turn's reply may no longer play: a newer reply already
        began in the voice channel, or the bot left it after this turn started."""
        if self._ticket is None:
            return False
        try:
            return self._adapter.streaming_tts_ticket_stale(self._ticket) is True
        except Exception as exc:
            logger.debug("streaming_tts_ticket_stale failed: %s", exc)
            return False

    @staticmethod
    def _sync_sentence_fallback(adapter: Any, chat_id: str, tts_config: dict[str, Any]) -> Any:
        """Per-sentence ``text_to_speech_tool`` streamer when the adapter plays PCM streams, else None."""
        from tools.tts_streaming import SyncSentencePCMStreamer
        probe = AudioFormat(sample_rate=SyncSentencePCMStreamer.sample_rate,
                            channels=SyncSentencePCMStreamer.channels,
                            sample_width=SyncSentencePCMStreamer.sample_width)
        try:
            # ``is True``: a bare Mock/truthy object must not opt an adapter in.
            supported = adapter.supports_streaming_tts(chat_id, probe) is True
        except Exception as exc:
            logger.debug("supports_streaming_tts probe failed: %s", exc)
            return None
        if not supported:
            return None
        logger.debug("streaming TTS: per-sentence sync fallback for %s", getattr(adapter, "name", "?"))
        return SyncSentencePCMStreamer(tts_config)

    def _streamer_format(self) -> AudioFormat:
        return AudioFormat(**{f: int(getattr(self._streamer, f, getattr(AudioFormat, f)))
                              for f in ("sample_rate", "channels", "sample_width")})

    active = property(lambda self: self._streamer is not None)  # usable streaming provider
    completed = property(lambda self: self._completed)  # streaming audio fully delivered
    partial = property(lambda self: self._partial)  # some audio audible before a failure
    audible = property(lambda self: bool(self._handle and self._handle.audible))  # PCM written
    done = property(lambda self: self._task is not None and self._task.done())  # drain task ended
    superseded = property(lambda self: self._superseded)  # begin refused: a newer turn / a leave
    ticket = property(lambda self: self._ticket)  # the adapter's turn ticket, or None

    @property
    def suppress_whole_file(self) -> bool:
        """Skip whole-file TTS: audio was audible, or this turn's reply is stale for the voice
        channel (refused at begin, or overtaken since) and must not play there later either."""
        return self._suppress_whole_file or self._superseded or self._ticket_stale()

    def on_delta(self, text: Optional[str]) -> None:
        """Receive text, or flush a ``None`` segment boundary without ending audio. Non-blocking."""
        if self._aborted or not self.active or self._finished:
            return
        try:
            for clause in self._chunker.flush() if text is None else self._chunker.feed(text):
                self._queue.put_nowait(clause)
        except Exception:
            logger.debug("streaming TTS on_delta error", exc_info=True)

    def finish(self) -> None:
        """Signal end-of-text: flush the chunker tail, then enqueue ``_DONE`` after all flushed
        clauses so the drain loop ends deterministically without racing a late ``on_delta``."""
        if self._finished:
            return
        self._finished = True
        if self._aborted or not self.active:
            return
        for clause in self._chunker.flush():
            self._queue.put_nowait(clause)
        self._queue.put_nowait(_DONE)

    def start(self) -> asyncio.Task:
        """Create (once) and return the async drain task on the gateway loop."""
        if self._task is None:
            self._task = self._loop.create_task(self._run())
        return self._task

    def _settle(self, *, failed: bool) -> None:
        """Set outcome flags from what was audible: never report completion after a failure; keep
        suppression whenever audio was audible (no replay from the start)."""
        audible = bool(self._handle and self._handle.audible)
        self._completed = audible and not failed
        self._partial = self._partial or (audible and failed)
        self._suppress_whole_file = audible

    async def _open_handle(self) -> bool:
        """Open the adapter's streaming-audio handle at the streamer's now-final format; False when
        begin failed. Called from the first PCM chunk, not before the provider answered."""
        if self._streamer is not None:
            self._audio_format = self._streamer_format()
        try:
            self._handle = await self._adapter.begin_streaming_tts(
                self._chat_id, self._audio_format, metadata=self._metadata
            )
        except Exception as exc:
            logger.debug("begin_streaming_tts failed: %s", exc)
            self._handle = None
        return self._handle is not None

    async def _run(self) -> None:
        """Drain clauses until a sentinel/abort, synthesise + write each, then finalise the stream;
        a clause or finalise failure settles the outcome flags and aborts the adapter stream."""
        if not self.active or not self._adapter.supports_streaming_tts(self._chat_id, self._audio_format):
            logger.debug("adapter %s does not support streaming TTS", getattr(self._adapter, "name", "?"))
            return
        self._suppress_whole_file = False
        try:
            while not self._aborted:
                try:
                    item = await asyncio.to_thread(self._queue.get, True, 0.1)
                except queue.Empty:
                    continue
                if item is _ABORT or item is _DONE or self._aborted:
                    break
                if not isinstance(item, str):
                    continue
                try:
                    await self._synthesise_and_write(item)
                except _HandleDeclined:
                    # Refused because a newer turn's reply already began or the bot left the VC
                    # since this turn started: stop silently, whole-file stays suppressed. Any
                    # other decline: nothing audible yet, the gateway falls back to whole-file TTS.
                    self._superseded = self._ticket_stale()
                    return
                except Exception as exc:
                    logger.warning("streaming TTS clause failed: %s", exc)
                    self._settle(failed=True)
                    await self._safe_abort(str(exc))
                    return
            if not self._aborted and self._handle is not None:
                try:
                    handle, interrupted = self._handle, self._aborted
                    await self._adapter.finish_streaming_tts(handle, interrupted=interrupted)
                except Exception as exc:
                    logger.debug("finish_streaming_tts error: %s", exc)
                    self._settle(failed=True)
                    await self._safe_abort("finish_streaming_tts failed")
                else:
                    self._settle(failed=False)
        except Exception as exc:
            logger.warning("streaming TTS consumer error: %s", exc)
            await self._safe_abort(str(exc))
        finally:
            with contextlib.suppress(Exception):
                while not self._queue.empty():
                    self._queue.get_nowait()

    async def _synthesise_and_write(self, clause: str) -> None:
        """Synthesise one clause via the streamer and write PCM chunks."""
        if self._streamer is None or (self._handle is not None and self._handle.aborted):
            return
        if self._strip_markdown is None:  # lazy import: tools.tts_tool would cycle at module load
            try:
                from tools.tts_text_normalize import _strip_markdown_for_tts as _strip
                self._strip_markdown = _strip
            except ImportError:
                self._strip_markdown = lambda t: t
        if not (cleaned := self._strip_markdown(clause).strip()):
            return
        iterator = iter(self._streamer.stream(cleaned))
        while True:
            # next() runs in a thread so a blocking provider never stalls the loop.
            chunk = await asyncio.to_thread(next, iterator, _DONE)
            if chunk is _DONE or self._aborted or (self._handle is not None and self._handle.aborted):
                return
            if not chunk:
                continue
            if self._handle is None and not await self._open_handle():
                raise _HandleDeclined()
            was_audible = self._handle.audible
            await self._adapter.write_streaming_tts(self._handle, chunk)
            if not was_audible:
                self._handle.audible = self._suppress_whole_file = True

    async def _safe_abort(self, reason: str) -> None:
        """Abort the adapter stream, swallowing errors (idempotent)."""
        if self._handle is None:
            return
        try:
            with contextlib.suppress(Exception):
                await self._adapter.abort_streaming_tts(self._handle, error=reason)
        finally:
            if self._handle:
                self._handle.aborted = True

    def abort(self, reason: str = "cancelled") -> None:
        """Idempotent cancellation from any thread."""
        with self._lock:
            if self._aborted:
                return
            self._aborted = True
        self._queue.put_nowait(_ABORT)
        if self._handle is not None and not self._handle.aborted:
            with contextlib.suppress(Exception):
                self._loop.call_soon_threadsafe(asyncio.create_task, self._safe_abort(reason))

    async def wait_complete(self, timeout: float = 10.0) -> bool:
        """Wait for the drain task to finish. Returns True only on full success."""
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(self._task), timeout=timeout)
        return self._completed
