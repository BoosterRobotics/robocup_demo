"""Exercise match clocks without a ROS installation or a live team network."""

import unittest
from concurrent.futures import Future
from queue import Queue
from unittest.mock import Mock, patch

from src.framework.bhuman_backend import BHumanBackend
from src.framework.communication import TeammateCommService, TeammateState
from src.framework.context import Context
from src.framework.context.domains.referee.state import GameControlState, GameState
from src.framework.pending_operation import PendingOperation
from src.framework.perception.brain.strategy.utils import team_play, team_radio
from src.framework.perception.vision.vision.scheduling import LatestFrameScheduler
from src.framework.team_radio_budget import RadioBudget
from src.match.inputs import collect_peers, make_frame

SECOND = 1_000_000_000


def report(player):
    return team_radio.Snapshot(
        session=1, sequence=1, team=1, player=player, alive=True, clockKind=1, sourceMs=1000
    )


def match():
    game = GameControlState(
        players_per_team=5, state=GameState.PLAYING, secs_remaining=600, arrival_ns=SECOND
    )
    game.teams[0].message_budget = 12000
    return Context(1, 1, now=1.0, game=game)


class StudioClockTest(unittest.TestCase):
    def setUp(self):
        self.ns = SECOND
        self.comm = TeammateCommService(1, 1, sim_clock_ns=lambda: self.ns)
        self.comm._sock = Mock()

    def receive(self, data):
        sock = self.comm._sock
        sock.recvfrom.return_value = (data, None)
        with patch("src.framework.communication.select.select", side_effect=[([sock], [], []), OSError()]):
            self.comm._recv_loop()

    @patch("src.framework.communication.time")
    def test_send_and_receive_follow_clock_only(self, wall):
        packet = TeammateState(2, 1).encode()
        state = TeammateState(1, 1)
        self.ns = 0
        self.assertFalse(self.comm.send(state))
        self.receive(packet)
        self.ns = SECOND
        self.assertFalse(self.comm.get_teammates())
        self.assertTrue(self.comm.send(state))
        self.receive(packet)
        # Advancing the host clock must not cause transmission or expiry while paused.
        wall.monotonic.return_value = wall.time.return_value = 300.0
        wall.monotonic_ns.return_value = 300 * SECOND
        self.assertFalse(self.comm.send(state))
        self.assertEqual(self.comm.get_teammates()[2].received_at, 1.0)
        self.ns += 380_000_000
        self.assertFalse(self.comm.send(state))
        self.ns += 120_000_000
        self.assertTrue(self.comm.send(state))
        self.ns = 3 * SECOND
        self.assertIn(2, self.comm.get_teammates())
        self.ns += 1
        self.assertFalse(self.comm.get_teammates())
        self.assertFalse(wall.mock_calls)

    @patch("src.match.inputs.time")
    @patch("src.framework.communication.time")
    def test_five_player_budget_age_and_rewind(self, wall, input_wall):
        ctx = match()
        packet = bytes(team_radio.encode(report(1)))
        peer = bytes(team_radio.encode(report(2)))

        def broadcast():
            return self.comm.publish_context(ctx, role=1, is_fallen=False, tactics_packet=packet)

        self.assertTrue(broadcast())
        self.assertEqual(self.comm._radio_budget.state.sentAt, 1.0)
        self.assertFalse(broadcast())
        self.receive(peer)
        self.ns = 1_380_000_000
        ctx.now = self.ns / SECOND
        ctx.teammates = self.comm.get_teammates()
        frame = make_frame(ctx, 5, None, simulation=True, monotonic_ns=None)
        self.assertEqual(frame.monotonicNs, self.ns)
        self.assertEqual(frame.refereeNs, SECOND)
        self.assertEqual(ctx.teammates[2].received_monotonic_ns, SECOND)
        for stamp in (SECOND, 0):
            ctx.teammates[2].received_monotonic_ns = stamp
            peers = collect_peers(ctx, frame.monotonicNs, simulation=True)
            self.assertAlmostEqual(peers[0].lag, 0.38)
        self.ns = 4 * SECOND + 1
        self.assertFalse(broadcast())  # Stale referee, still a valid teammate.
        self.assertIn(2, self.comm.get_teammates())
        self.ns = 6 * SECOND + 1
        self.assertFalse(self.comm.get_teammates())
        self.ns = SECOND // 2
        self.assertFalse(broadcast())  # Old PLAY packet is from the future.
        self.assertIsNone(self.comm._radio_budget)
        self.assertEqual(self.comm._receive_count, 0)
        self.receive(peer)  # Same sequence is valid in a new scene.
        self.assertIn(2, self.comm.get_teammates())
        self.assertFalse(wall.mock_calls or input_wall.mock_calls)

    @patch("src.framework.team_radio_budget.time")
    def test_pass_ack_uses_simulated_arrival(self, wall):
        ctx = match()
        ctx.now = 1.25
        offer, reply = report(1), report(2)
        offer.intent.offerTo, offer.intent.token = 2, 42
        reply.status.poseValid = True
        reply.intent.tactic = team_play.uprightBit
        reply.intent.readyToken = 42
        ctx.teammates[2] = TeammateState(
            2, 1, received_at=1.1, tactics_packet=bytes(team_radio.encode(reply))
        )
        budget = RadioBudget()
        with patch("src.framework.team_radio_budget.due", return_value=False) as due:
            for now, expected in ((1.25, True), (2.31, False)):
                budget.due(ctx, bytes(team_radio.encode(offer)), now, 0, -10.0)
                self.assertIs(due.call_args.args[-1], expected)
        self.assertFalse(wall.mock_calls)

    @patch("src.framework.communication.time")
    def test_hardware_keeps_local_wall_and_monotonic_clocks(self, wall):
        wall.time.return_value = 12345.0
        wall.monotonic_ns.return_value = 100 * SECOND
        wall.monotonic.return_value = 100.0
        self.comm = TeammateCommService(1, 1)
        self.comm._sock = Mock()
        self.receive(TeammateState(2, 1).encode())
        mate = self.comm.get_teammates()[2]
        self.assertEqual(mate.received_at, 12345.0)
        self.assertEqual(mate.received_monotonic_ns, 100 * SECOND)
        self.assertTrue(self.comm.send(TeammateState(1, 1)))
        wall.time.return_value += 600
        self.assertFalse(self.comm.send(TeammateState(1, 1)))
        self.assertIn(2, self.comm.get_teammates())
        wall.monotonic.return_value += 0.5
        self.assertTrue(self.comm.send(TeammateState(1, 1)))
        with patch("src.match.inputs.time", wall):
            frame = make_frame(match(), 5, None, simulation=False, monotonic_ns=None)
            self.assertEqual(frame.monotonicNs, 100 * SECOND)

    @patch("src.framework.pending_operation.time")
    def test_retry_waits_for_sim_time_or_rewind(self, wall):
        operation = PendingOperation("test", retry_interval=1, logger=Mock(), clock=lambda: self.ns / SECOND)
        finished = Future()
        finished.set_result(None)
        start = Mock(return_value=finished)
        for self.ns, count in (
            (SECOND, 1),
            (SECOND, 1),
            (2 * SECOND - 1, 1),
            (2 * SECOND, 2),
            (2 * SECOND, 2),
            (SECOND, 3),
        ):
            operation.step(start=start, satisfied=lambda: False)
            self.assertEqual(start.call_count, count)
        self.assertFalse(wall.mock_calls)

    @patch("src.framework.bhuman_backend.time")
    def test_mode_change_timeout_uses_fifteen_simulated_seconds(self, wall):
        backend = BHumanBackend.__new__(BHumanBackend)
        backend._mode_future = Future()
        backend._simulation = True
        backend._mode_started = 1.0
        backend.get_mode = lambda: "stand"
        backend._fresh_status = dict
        backend._seconds = lambda: self.ns / SECOND
        wall.monotonic.return_value = 1000.0
        backend._service_mode()
        self.assertFalse(backend._mode_future.done())
        self.ns = 16 * SECOND
        backend._service_mode()
        self.assertFalse(backend._mode_future.done())
        self.ns += 1
        backend._service_mode()
        self.assertIsInstance(backend._mode_future.exception(timeout=0), TimeoutError)
        self.assertFalse(wall.mock_calls)

    def test_vision_fps_uses_exposure_time_and_resets(self):
        frames = Queue()
        scheduler = LatestFrameScheduler({"test": (2.0, frames.put)}, lambda name, exc: frames.put(exc))
        try:
            scheduler.submit("first", sim_time_ns=SECOND)
            self.assertEqual(frames.get(timeout=1), "first")
            scheduler.submit("paused", sim_time_ns=SECOND)
            scheduler.submit("next", sim_time_ns=SECOND + SECOND // 2)
            self.assertEqual(frames.get(timeout=1), "next")
            scheduler.discard_pending()
            scheduler.submit("rewound", sim_time_ns=SECOND // 2)
            self.assertEqual(frames.get(timeout=1), "rewound")
        finally:
            scheduler.close(timeout=1)
