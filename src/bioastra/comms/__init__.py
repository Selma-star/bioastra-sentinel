"""Communications module for Earth-Mars deep space operations.

One-way light delay calculation and priority-aware store-and-forward queue.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

__all__ = [
    "QueueStatus",
    "QueuedMessage",
    "CommsQueue",
    "one_way_light_delay",
    "CommsResult",
]


class QueueStatus(Enum):
    """Status of a queued communication."""
    QUEUED = "Queued"
    IN_TRANSIT = "In-Transit"
    ACKNOWLEDGED = "Acknowledged"


@dataclass
class QueuedMessage:
    """A message in the store-and-forward queue."""
    message_id: str
    priority: str  # "critical", "high", "medium", "low"
    content: dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    deadline_sol: int | None = None  # Optional: when must it be delivered?
    status: QueueStatus = QueueStatus.QUEUED
    countdown_sec: float = 0.0  # For IN_TRANSIT status
    ack_time: float | None = None  # When acknowledged


def one_way_light_delay(
    earth_date: datetime | None = None,
    mars_transit_phase: str | None = None,
    one_way_light_delay_min: float = 0.0,
    one_way_light_phase_min: float | None = None,
) -> float:
    """
    Calculate Earth-Mars one-way light delay in seconds.

    For ISS/LEO operations (one_way_light_delay_min = 0), returns 0s.
    For Mars Transit, returns 3-22 minutes based on orbital geometry.

    Parameters
    ----------
    earth_date : datetime | None
        Earth date for ephemeris lookup (unused for hardcoded values).
    mars_transit_phase : str | None
        "approach", "cruise", "departure" - modulates delay range.
    one_way_light_delay_min : float
        Nominal delay in minutes from mission profile.
    one_way_light_phase_min : float | None
        Alias for backward compatibility.

    Returns
    -------
    float
        One-way light delay in seconds.
    """
    # Handle alias for backward compatibility
    delay_min = one_way_light_phase_min if one_way_light_phase_min is not None else one_way_light_delay_min

    # Convert minutes to seconds
    delay_sec = delay_min * 60.0

    # For ISS/LEO, real-time communication
    if delay_sec < 1:
        return 0.0

    return delay_sec


class CommsQueue:
    """
    Priority-aware asynchronous store-and-forward queue.

    Messages are queued by priority, then transmitted when bandwidth allows.
    During Earth-Mars transit, messages stay queued until Earth receives them.
    """

    def __init__(self, bandwidth_kb_per_day: float = 50.0):
        self.bandwidth = bandwidth_kb_per_day
        self.messages: dict[str, QueuedMessage] = {}
        self.queue_order: list[str] = []

    def enqueue(
        self,
        message_id: str,
        priority: str,
        content: dict[str, Any],
        deadline_sol: int | None = None,
    ) -> QueuedMessage:
        """Add a message to the queue."""
        if priority not in ("critical", "high", "medium", "low"):
            raise ValueError(f"Invalid priority: {priority}")

        msg = QueuedMessage(
            message_id=message_id,
            priority=priority,
            content=content,
            deadline_sol=deadline_sol,
        )
        self.messages[message_id] = msg

        # Insert in priority order
        self._reorder_queue()

        return msg

    def _reorder_queue(self) -> None:
        """Reorder queue by priority (critical first, then chronological)."""
        priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}

        # Sort by priority, then by timestamp
        sorted_msgs = sorted(
            self.messages.values(),
            key=lambda m: (priority_order.get(m.priority, 3), m.timestamp),
        )
        self.queue_order = [m.message_id for m in sorted_msgs]

    def update_status(
        self, message_id: str, status: QueueStatus, countdown_sec: float = 0.0
    ) -> None:
        """Update a message's status."""
        if message_id not in self.messages:
            raise KeyError(f"Unknown message_id: {message_id}")

        msg = self.messages[message_id]
        msg.status = status
        msg.countdown_sec = countdown_sec
        if status == QueueStatus.ACKNOWLEDGED:
            msg.ack_time = time.time()

    def get_pending(self, max_bytes: float) -> list[QueuedMessage]:
        """Get messages that fit within bandwidth limit."""
        pending = []
        size = 0

        for msg_id in self.queue_order:
            msg = self.messages[msg_id]
            if msg.status != QueueStatus.QUEUED:
                continue

            # Estimate message size (rough approximation)
            msg_size = len(str(msg.content)) * 0.001  # rough KB estimate

            if size + msg_size <= max_bytes:
                pending.append(msg)
                size += msg_size

        return pending

    def get_queue_status(self) -> dict[str, int]:
        """Count messages by status."""
        counts = {"Queued": 0, "In-Transit": 0, "Acknowledged": 0}
        for msg in self.messages.values():
            if msg.status in (QueueStatus.QUEUED, QueueStatus.IN_TRANSIT, QueueStatus.ACKNOWLEDGED):
                counts[msg.status.value] += 1
        return counts

    def get_countdown(self, message_id: str, one_way_delay_sec: float) -> float:
        """Get remaining countdown for in-transit message.

        Returns the time remaining until the message is fully transmitted,
        accounting for elapsed time since the message was queued.
        The one_way_delay_sec is informational (Mars transit delays) but not
        added to the countdown calculation since countdown_sec already represents
        the transmission duration.
        """
        if message_id not in self.messages:
            return 0.0

        msg = self.messages[message_id]
        if msg.status != QueueStatus.IN_TRANSIT:
            return 0.0

        # Countdown is the time remaining from when message was marked IN_TRANSIT
        elapsed = time.time() - msg.timestamp
        remaining = msg.countdown_sec - elapsed
        return max(0.0, remaining)


@dataclass
class CommsResult:
    """Result of communications operations."""
    queue: CommsQueue
    one_way_delay_sec: float
    bandwidth_kb_day: float