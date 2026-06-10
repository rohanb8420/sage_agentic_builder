"""Memory abstractions for agent runs."""

from __future__ import annotations

from dataclasses import dataclass, field

from agentic_lab.schemas import TraceEvent


@dataclass
class InMemoryMemory:
    """Simple session memory suitable for local experiments and tests."""

    max_events: int = 100
    _events: list[TraceEvent] = field(default_factory=list)

    def append(self, event: TraceEvent) -> None:
        """Append an event and trim old entries."""

        self._events.append(event)
        if len(self._events) > self.max_events:
            self._events = self._events[-self.max_events :]

    def recent(self, limit: int = 10) -> list[TraceEvent]:
        """Return recent memory events."""

        return self._events[-limit:]

    def clear(self) -> None:
        """Clear all memory."""

        self._events.clear()
