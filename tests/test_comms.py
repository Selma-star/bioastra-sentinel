"""Tests for the communications module."""
from bioastra import comms


class TestQueueStatus:
    """Tests for QueueStatus enum."""

    def test_status_values(self):
        """Queue status has correct values."""
        assert comms.QueueStatus.QUEUED.value == "Queued"
        assert comms.QueueStatus.IN_TRANSIT.value == "In-Transit"
        assert comms.QueueStatus.ACKNOWLEDGED.value == "Acknowledged"


class TestQueuedMessage:
    """Tests for QueuedMessage dataclass."""

    def test_message_creation(self):
        """Message created with correct defaults."""
        msg = comms.QueuedMessage(
            message_id="TEST-001",
            priority="critical",
            content={"key": "value"},
        )

        assert msg.message_id == "TEST-001"
        assert msg.priority == "critical"
        assert msg.content == {"key": "value"}
        assert msg.status == comms.QueueStatus.QUEUED
        assert msg.countdown_sec == 0.0
        assert msg.ack_time is None

    def test_message_with_deadline(self):
        """Message can have a deadline."""
        msg = comms.QueuedMessage(
            message_id="TEST-002",
            priority="high",
            content={"alert": "fever"},
            deadline_sol=42,
        )

        assert msg.deadline_sol == 42


class TestCommsQueue:
    """Tests for CommsQueue class."""

    def test_initialization(self):
        """Queue initializes correctly."""
        queue = comms.CommsQueue(bandwidth_kb_per_day=50.0)
        assert queue.bandwidth == 50.0
        assert len(queue.messages) == 0
        assert len(queue.queue_order) == 0

    def test_enqueue_validates_priority(self):
        """Enqueue validates priority."""
        queue = comms.CommsQueue()

        # Valid priorities
        for p in ["critical", "high", "medium", "low"]:
            msg = queue.enqueue(f"MSG-{p}", p, {"test": 1})
            assert msg.priority == p

    def test_enqueue_invalid_priority_raises(self):
        """Invalid priority raises ValueError."""
        queue = comms.CommsQueue()

        try:
            queue.enqueue("MSG-001", "urgent", {"test": 1})
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Invalid priority" in str(e)

    def test_update_status_affects_countdown(self):
        """Updating status sets countdown."""
        queue = comms.CommsQueue()
        msg = queue.enqueue("MSG-001", "critical", {"test": 1})

        queue.update_status("MSG-001", comms.QueueStatus.IN_TRANSIT, countdown_sec=180)
        assert queue.messages["MSG-001"].countdown_sec == 180
        assert queue.messages["MSG-001"].status == comms.QueueStatus.IN_TRANSIT

    def test_acknowledged_sets_timestamp(self):
        """Acknowledged status sets ack_time."""
        import time

        queue = comms.CommsQueue()
        msg = queue.enqueue("MSG-001", "critical", {"test": 1})

        before = time.time()
        queue.update_status("MSG-001", comms.QueueStatus.ACKNOWLEDGED)
        after = time.time()

        assert queue.messages["MSG-001"].ack_time is not None
        assert before <= queue.messages["MSG-001"].ack_time <= after

    def test_queue_order_respects_priority(self):
        """Queue order follows priority (critical first)."""
        queue = comms.CommsQueue()

        # Add in reverse priority
        queue.enqueue("MSG-LOW", "low", {"test": 1})
        queue.enqueue("MSG-CRIT", "critical", {"test": 2})
        queue.enqueue("MSG-HIGH", "high", {"test": 3})
        queue.enqueue("MSG-MED", "medium", {"test": 4})

        # Verify order: critical, high, medium, low
        assert queue.queue_order[0] == "MSG-CRIT"
        assert queue.queue_order[1] == "MSG-HIGH"
        assert queue.queue_order[2] == "MSG-MED"
        assert queue.queue_order[3] == "MSG-LOW"

    def test_get_queue_status(self):
        """Status counts returned correctly."""
        queue = comms.CommsQueue()

        queue.enqueue("MSG-1", "critical", {"t": 1})
        queue.enqueue("MSG-2", "high", {"t": 2})
        queue.enqueue("MSG-3", "medium", {"t": 3})

        queue.update_status("MSG-1", comms.QueueStatus.IN_TRANSIT)
        queue.update_status("MSG-2", comms.QueueStatus.ACKNOWLEDGED)

        counts = queue.get_queue_status()
        assert counts["Queued"] == 1  # MSG-3
        assert counts["In-Transit"] == 1  # MSG-1
        assert counts["Acknowledged"] == 1  # MSG-2

    def test_get_countdown_returns_zero_for_queued(self):
        """Countdown returns 0 for non-in-transit messages."""
        queue = comms.CommsQueue()
        queue.enqueue("MSG-001", "critical", {"test": 1})

        countdown = queue.get_countdown("MSG-001", one_way_delay_sec=120)
        assert countdown == 0.0

    def test_countdown_decreases(self):
        """Countdown decreases over time (conceptually)."""
        import time

        queue = comms.CommsQueue()
        queue.enqueue("MSG-001", "critical", {"test": 1})
        queue.update_status("MSG-001", comms.QueueStatus.IN_TRANSIT, countdown_sec=10)

        # Immediately after setting, countdown should be near 10
        countdown = queue.get_countdown("MSG-001", one_way_delay_sec=10)
        assert countdown <= 10
        assert countdown >= 0

    def test_unknown_message_key_error(self):
        """Unknown message ID raises KeyError."""
        queue = comms.CommsQueue()

        try:
            queue.update_status("UNKNOWN", comms.QueueStatus.IN_TRANSIT)
            assert False, "Should have raised KeyError"
        except KeyError:
            pass

    def test_unknown_message_countdown_zero(self):
        """Countdown for unknown message returns 0."""
        queue = comms.CommsQueue()
        countdown = queue.get_countdown("UNKNOWN", one_way_delay_sec=120)
        assert countdown == 0.0


class TestOneWayLightDelay:
    """Tests for one-way light delay calculation."""

    def test_zero_delay_for_iss(self):
        """Zero delay for ISS/LEO operations."""
        delay = comms.one_way_light_delay(one_way_light_phase_min=0.0)
        assert delay == 0.0

    def test_delay_in_seconds(self):
        """Delay returned in seconds."""
        delay_5min = comms.one_way_light_delay(one_way_light_delay_min=5.0)
        assert delay_5min == 300.0  # 5 minutes = 300 seconds

        delay_10min = comms.one_way_light_delay(one_way_light_delay_min=10.0)
        assert delay_10min == 600.0  # 10 minutes = 600 seconds

    def test_mars_range(self):
        """Mars transit delay in 3-22 minute range."""
        # 3 minutes
        delay_min = comms.one_way_light_delay(one_way_light_delay_min=3.0)
        assert delay_min == 180.0

        # 22 minutes (conservative Mars)
        delay_max = comms.one_way_light_delay(one_way_light_delay_min=22.0)
        assert delay_max == 1320.0

    def test_negative_delay_handled(self):
        """Negative delay handled gracefully."""
        delay = comms.one_way_light_delay(one_way_light_delay_min=-1.0)
        assert delay == 0.0  # Should return 0 for negative


class TestCommsResult:
    """Tests for CommsResult dataclass."""

    def test_creation(self):
        """CommsResult created correctly."""
        queue = comms.CommsQueue()
        result = comms.CommsResult(
            queue=queue,
            one_way_delay_sec=120.0,
            bandwidth_kb_day=50.0,
        )

        assert result.queue == queue
        assert result.one_way_delay_sec == 120.0
        assert result.bandwidth_kb_day == 50.0


class TestIntegration:
    """Integration tests for comms with detection/triage."""

    def test_critical_message_gets_priority(self):
        """Critical alerts get highest queue priority."""
        queue = comms.CommsQueue()

        # Simulate queuing a detection alert
        queue.enqueue(
            "ALERT-CRIT-001",
            "critical",
            {"astronaut_id": "AST-01", "sol": 7, "syndrome": "febrile_inflammatory"},
        )

        # Critical should be first in queue
        assert queue.queue_order[0] == "ALERT-CRIT-001"

    def test_multiple_critical_queue_correctly(self):
        """Multiple critical messages queued correctly."""
        queue = comms.CommsQueue()

        # Queue multiple critical messages
        queue.enqueue("CRIT-001", "critical", {"alert": 1})
        queue.enqueue("CRIT-002", "critical", {"alert": 2})
        queue.enqueue("CRIT-003", "critical", {"alert": 3})

        # All should be queued (first three)
        assert len(queue.messages) == 3
        assert queue.queue_order[0] == "CRIT-001"
        assert queue.queue_order[1] == "CRIT-002"
        assert queue.queue_order[2] == "CRIT-003"

    def test_bandwidth_limits_pending(self):
        """Bandwidth limits pending messages."""
        queue = comms.CommsQueue(bandwidth_kb_per_day=1.0)

        # Add messages each ~0.5KB
        for i in range(10):
            queue.enqueue(f"MSG-{i:03d}", "high", {"data": "x" * 500})

        # Only some should fit
        pending = queue.get_pending(max_bytes=1.0)
        assert len(pending) <= 3  # 1KB bandwidth, ~0.5KB per message