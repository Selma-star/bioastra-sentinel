"""Delay-aware message state. Acknowledgement is simulated as the return leg of the round trip."""
import time
from . import CommsQueue, QueueStatus


def transmit(q: CommsQueue, message_id: str, delay_s: float, now: float | None = None) -> None:
    msg = q.messages[message_id]
    if msg.status is QueueStatus.QUEUED:
        msg.content.update(sent_at=time.time() if now is None else now, delay_s=delay_s)
        msg.status = QueueStatus.IN_TRANSIT


def refresh(q: CommsQueue, now: float | None = None) -> list[dict]:
    """Advance statuses and return rows in priority order."""
    now = time.time() if now is None else now
    rows = []
    for mid in q.queue_order:
        m = q.messages[mid]
        left = 0.0
        if "sent_at" in m.content:
            d, elapsed = m.content["delay_s"], now - m.content["sent_at"]
            m.status = QueueStatus.ACKNOWLEDGED if elapsed >= 2 * d else QueueStatus.IN_TRANSIT
            left = max(0.0, 2 * d - elapsed)
        rows.append({"id": mid, "priority": m.priority, "astronaut": m.content.get("astronaut_id"),
                     "alert": m.content.get("alert"), "status": m.status.value,
                     "ack in (mm:ss)": f"{int(left // 60):02d}:{int(left % 60):02d}"})
    return rows
