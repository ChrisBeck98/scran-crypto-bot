"""
Simple synchronous in-process event bus.

Used for loose coupling between modules (e.g. portfolio can react to trades
without the bot_runner wiring them together explicitly).

Not a message queue — all handlers are called synchronously in the order they
were registered. Async handlers are not supported in Phase 0/1 but the design
allows adding them in Phase 5 alongside Discord notifications.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Callable

log = logging.getLogger(__name__)

# Type alias for event handlers
Handler = Callable[..., None]


class EventBus:
    """
    In-process pub/sub event bus.

    Topics are plain strings. Any number of handlers can subscribe to a topic.
    Publishing fires all handlers synchronously; exceptions in handlers are
    caught and logged so one bad handler can't break the loop.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, topic: str, handler: Handler) -> None:
        """
        Register a handler for a topic.

        Args:
            topic: Event topic string, e.g. "trade.filled" or "position.closed".
            handler: Callable to invoke when the topic is published.
        """
        self._handlers[topic].append(handler)
        log.debug(f"EventBus: subscribed {handler.__qualname__} to '{topic}'")

    def publish(self, topic: str, **kwargs: Any) -> None:
        """
        Fire all handlers registered for a topic.

        Exceptions in individual handlers are caught and logged; remaining
        handlers still run.

        Args:
            topic: Event topic string.
            **kwargs: Keyword arguments passed to each handler.
        """
        handlers = self._handlers.get(topic, [])
        if not handlers:
            log.debug(f"EventBus: no handlers for '{topic}'")
            return

        for handler in handlers:
            try:
                handler(**kwargs)
            except Exception as e:
                log.error(f"EventBus: handler {handler.__qualname__} raised for '{topic}': {e}")

    def unsubscribe(self, topic: str, handler: Handler) -> None:
        """
        Remove a specific handler from a topic.

        Args:
            topic: Event topic string.
            handler: The handler to remove. No-op if not registered.
        """
        if topic in self._handlers:
            try:
                self._handlers[topic].remove(handler)
            except ValueError:
                pass


# Global event bus instance — import and use directly from other modules
bus = EventBus()
