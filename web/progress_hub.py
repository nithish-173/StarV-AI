"""Request-scoped, thread-safe progress event queues for Personal-AI."""

from __future__ import annotations

import queue
import secrets
import threading
from dataclasses import dataclass, field
from typing import Any


MAX_ACTIVE_STREAMS = 256
MAX_EVENTS_PER_STREAM = 100


@dataclass
class ProgressStream:
    owner: str
    events: queue.Queue[dict[str, Any]] = field(
        default_factory=lambda: queue.Queue(maxsize=MAX_EVENTS_PER_STREAM)
    )
    closed: bool = False


class ProgressHub:
    """Keeps progress events isolated by request and owner."""

    def __init__(self) -> None:
        self._streams: dict[str, ProgressStream] = {}
        self._lock = threading.RLock()

    def create(self, owner: str) -> str:
        """Create a new stream and return its unguessable request ID."""
        if not isinstance(owner, str) or not owner:
            raise ValueError("A valid progress owner is required.")

        with self._lock:
            if len(self._streams) >= MAX_ACTIVE_STREAMS:
                raise RuntimeError("The progress service is currently busy.")

            request_id = secrets.token_urlsafe(32)

            while request_id in self._streams:
                request_id = secrets.token_urlsafe(32)

            self._streams[request_id] = ProgressStream(owner=owner)
            return request_id

    def get_queue(
        self,
        request_id: str,
        owner: str,
    ) -> queue.Queue[dict[str, Any]] | None:
        """Return a stream queue only when its owner matches."""
        with self._lock:
            stream = self._streams.get(request_id)

            if stream is None or stream.owner != owner or stream.closed:
                return None

            return stream.events

    @staticmethod
    def _put_latest(
        events: queue.Queue[dict[str, Any]],
        event: dict[str, Any],
    ) -> None:
        """Keep the newest event if a consumer falls behind."""
        try:
            events.put_nowait(event)
        except queue.Full:
            try:
                events.get_nowait()
            except queue.Empty:
                pass

            try:
                events.put_nowait(event)
            except queue.Full:
                pass

    def publish(
        self,
        request_id: str,
        owner: str,
        stage: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> bool:
        """Publish a progress update without affecting task execution."""
        if not stage or not message:
            return False

        with self._lock:
            stream = self._streams.get(request_id)

            if stream is None or stream.owner != owner or stream.closed:
                return False

            event: dict[str, Any] = {
                "type": "progress",
                "stage": str(stage),
                "message": str(message),
                "status": "in_progress",
            }

            if details is not None:
                event["details"] = details

            self._put_latest(stream.events, event)
            return True

    def finish(
        self,
        request_id: str,
        owner: str,
        status: str = "completed",
        message: str = "Task finished.",
    ) -> bool:
        """Publish a terminal event and prevent further updates."""
        if status not in {"completed", "failed", "cancelled"}:
            return False

        with self._lock:
            stream = self._streams.get(request_id)

            if stream is None or stream.owner != owner or stream.closed:
                return False

            stream.closed = True

            self._put_latest(
                stream.events,
                {
                    "type": "finished",
                    "stage": "finished",
                    "message": str(message),
                    "status": status,
                },
            )
            return True

    def discard(self, request_id: str, owner: str) -> bool:
        """Remove a stream after its consumer has finished."""
        with self._lock:
            stream = self._streams.get(request_id)

            if stream is None or stream.owner != owner:
                return False

            stream.closed = True
            del self._streams[request_id]
            return True

    def active_stream_count(self) -> int:
        """Return the number of currently registered streams."""
        with self._lock:
            return len(self._streams)


progress_hub = ProgressHub()
