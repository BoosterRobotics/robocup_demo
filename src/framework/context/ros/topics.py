"""Declare ROS inputs centrally and bind their callbacks."""

import copy
import json
import math
import time
from collections import deque

from geometry_msgs.msg import Pose2D
from nav_msgs.msg import OccupancyGrid
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Float64MultiArray, String
from vision_msgs.msg import Detection2DArray

from .... import param
from ..domains.referee.link import ControllerStream
from ..domains.referee.state import GameState
from ..registration import ContextRegistry, TopicQoS, TopicSpec
from .parsers import (
    parse_agent_game_control,
    parse_camera_info,
    parse_field_dimensions,
    parse_game_control,
)

_STUDIO_PLAYER_LABELS = frozenset({"Teammate", "Opponent", "Person", "Robot", "FallenRobot"})


class _StudioPlayerDetection:
    """Use the same referee snapshot as the strategy, before vision consumes it."""

    def __init__(self):
        self.restart = None
        self.since_ns = None
        self.history = None
        self.filtered = ()

    def update(self, ctx):
        game = ctx.game
        restart = None
        if (param.STUDIO_PLAYER_DETECTION and game is not None
                and game.state in (GameState.READY, GameState.SET, GameState.PLAYING)
                and not (game.is_stopped() or game.is_timeout() or game.is_penalty_shootout())
                and game.is_restart_for_team(ctx.team_id)
                and (game.is_kickoff_for_team(ctx.team_id) or game.is_general_free_kick())):
            # Studio reports NONE for both kickoff and open play. Ball Free
            # clears kicking_team even when the main state stays PLAYING.
            restart = (ctx.team_id, game.set_play)
        tactical = bool(
            param.STUDIO_PLAYER_DETECTION and param.STUDIO_TACTICAL_PLAYER_DETECTION
            and game is not None and game.state == GameState.PLAYING
            and not (game.is_stopped() or game.is_timeout() or game.is_penalty_shootout()
                     or game.has_kicking_team() or game.is_set_play_active())
        )
        if tactical:
            restart = (ctx.team_id, "open")
        ctx.set("studio.tactical_only", tactical)
        if restart != self.restart or (restart is not None and game.arrival_ns < self.since_ns):
            self.restart = restart
            self.since_ns = game.arrival_ns if restart else None
            self.history = None
        ctx.set("studio.players_since_ns", self.since_ns)

        msg = ctx.detections
        if msg is not None:
            stamp = msg.header.stamp
            if tactical or self.since_ns is None or stamp.sec * 10**9 + stamp.nanosec < self.since_ns:
                ctx.detections = copy.copy(msg)
                ctx.detections.detections = [
                    d for d in msg.detections
                    if not d.results or d.results[0].hypothesis.class_id not in _STUDIO_PLAYER_LABELS
                ]

        # Preserve tuple identity between images so the tracking queue can
        # skip unchanged history even when the decision loop runs faster.
        frames = ctx.get("reference.frames", ())
        if frames:
            if frames is not self.history:
                self.history = frames
                def filtered_frame(frame):
                    fresh = self.since_ns is not None and frame["stamp_ns"] >= self.since_ns
                    if fresh and not tactical:
                        return frame
                    return dict(frame, objects=[
                        o for o in frame["objects"] if o["label"] not in _STUDIO_PLAYER_LABELS
                        or (fresh and o["label"] == "Opponent")
                    ])

                self.filtered = tuple(filtered_frame(frame) for frame in frames)
            ctx.set("reference.frames", self.filtered)


def register_topics(registry: ContextRegistry, *, shared_observations=False, link_stats=None, sim_clock_ns=None) -> None:
    """Declare all input keys before ContextTopics creates subscriptions."""
    reference = registry.options.get("motion_backend") == "bhuman"
    simulation = registry.options.get("robot_type") == "sim"
    if simulation and sim_clock_ns is None:
        raise ValueError("Studio subscriptions require a simulation clock")

    def receipt_seconds():
        return sim_clock_ns() / 1e9 if simulation else time.monotonic()

    studio_vision = simulation and registry.options.get("sim_detection", False)
    studio = reference and studio_vision
    if studio_vision:
        registry.state("studio.players_since_ns")
        registry.state("studio.tactical_only")
        registry.observer(_StudioPlayerDetection(), priority=17)
    if shared_observations and (not reference or simulation):
        raise ValueError("Shared observations require native K1 perception")
    # Capture revocations at receipt, including stop -> play between decision ticks.
    stream = ControllerStream() if reference and not simulation else None
    epoch = 0
    previous = None
    def referee_packet(message):
        nonlocal epoch, previous
        ns = sim_clock_ns() if simulation else None
        if ns == 0:  # /clock has not started yet.
            return None
        game = parse_game_control(message, local_receipt=stream is not None, sim_time_ns=ns)
        if link_stats:
            link_stats.emit("gc_ros", session="controller", sequence=game.packet_number)
        player, team = registry.context.identity()
        if stream:
            game = stream.accept(game, team, player)
            if game is None:
                return None
        allowed = game.permits_motion_context(team, player)
        penalized = game.is_under_penalty(team, player)
        moving = allowed and game.allows_body_motion() and not penalized
        if previous and (previous[:2] != (team, player) or
                         (previous[2] and not allowed) or (not previous[3] and penalized)
                         or (previous[4] and not moving)):
            epoch += 1
        previous = (team, player, allowed, penalized, moving)
        game.motion_revocations = epoch
        return game

    registry.topic(
        key="referee.game_controller", topic="/soccer/game_controller",
        msg_type=String, parse=referee_packet,
        # Match the real UDP publisher's history. A STOP/penalty immediately
        # followed by PLAY must reach the revocation counter even in a burst.
        qos=TopicQoS(depth=10 if stream is not None else 1),
    )
    registry.topic(
        key="referee.agent_game", topic="/booster_agent/soccer_game_control",
        msg_type=String, parse=parse_agent_game_control,
    )
    registry.topic(
        key="self_pose", msg_type=Pose2D, parse=copy.copy,
        topic="soccer/localization/robot_pose",
    )
    registry.topic(
        key="camera", msg_type=CameraInfo, parse=parse_camera_info,
        topic=("rgbd_camera/rgb/camera_info" if simulation else
               "/booster_vision/rgb/camera_info" if reference else "/camera/camera_info"),
        qos=TopicQoS(reliable=not reference),
    )
    registry.topic(
        key="field", topic="soccer/localization/field_dimensions",
        msg_type=Float64MultiArray, parse=parse_field_dimensions,
        qos=TopicQoS(transient_local=True),
    )
    frames = deque(maxlen=8)
    if studio:
        from geometry_msgs.msg import PoseStamped

        # The two publishers share the physics timestamp, but DDS can deliver
        # them in either order. Keep integer keys until the exact match.
        poses = {}

        def reset_exposures():
            # Both subscriptions use the camera callback group. A clock reset
            # invalidates both histories, whichever stream restarts first.
            frames.clear()
            poses.clear()
            registry.context.update("reference.frames", ())
            registry.context.update("reference.studio_poses", {})

        def capture_pose(msg):
            stamp = msg.header.stamp
            ns = stamp.sec * 1_000_000_000 + stamp.nanosec
            p, q = msg.pose.position, msg.pose.orientation
            if (ns <= 0 or msg.header.frame_id != "world"
                    or not all(map(math.isfinite, (p.x, p.y, q.x, q.y, q.z, q.w)))
                    or not math.isclose(math.hypot(q.x, q.y, q.z, q.w), 1., abs_tol=1e-3)):
                return None
            yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
            if poses and ns < next(reversed(poses)):
                reset_exposures()
            poses[ns] = (p.x, p.y, yaw)
            if len(poses) > 16:
                poses.pop(next(iter(poses)))
            return poses.copy()

        registry.topic(key="reference.studio_poses", topic="soccer/sim/vision/robot_pose_stamped",
                       msg_type=PoseStamped, parse=capture_pose, default={}, qos=TopicQoS(depth=8, reliable=False))
        registry.state("reference.studio_pose_stamp_ns")

    def capture_detections(msg):
        if reference and simulation:
            objects = []
            for detection in msg.detections:
                if not detection.results:
                    continue
                result = detection.results[0]
                p, box = result.pose.pose.position, detection.bbox
                cov = result.pose.covariance
                # Studio percepts are exact projected positions; its message
                # omits measurement noise. Keep an explicit simulator variance.
                covariance = [cov[i] for i in (0, 1, 6, 7)]
                if not covariance[0] or not covariance[3]:
                    covariance = [.01, 0., 0., .01]
                objects.append(dict(label=result.hypothesis.class_id,
                    confidence=100.*result.hypothesis.score, position=[p.x, p.y],
                    covariance=covariance, bbox=[box.center.position.x-box.size_x*.5,
                    box.center.position.y-box.size_y*.5, box.center.position.x+box.size_x*.5,
                    box.center.position.y+box.size_y*.5], color=""))
            stamp = msg.header.stamp
            frame = dict(objects=objects, _received_monotonic=receipt_seconds())
            if studio:
                ns = stamp.sec * 1_000_000_000 + stamp.nanosec
                if ns <= 0:
                    return msg
                if frames and ns < frames[-1]["stamp_ns"]:
                    reset_exposures()
                frame["stamp_ns"] = ns
                frame["stamp"] = ns / 1e9
            else:
                frame["stamp"] = stamp.sec + stamp.nanosec * 1e-9
            frames.append(frame)
            registry.context.update("reference.frames", tuple(frames))
        return msg

    if reference:
        registry.state('reference.frames', ())
        registry.state('reference.studio_detections', studio)
        from booster_msgs.msg import RpcRespMsg
        odometry = deque(maxlen=300)

        def receive_odom(msg):
            packet = json.loads(msg.body)
            if packet.get('protocol') != 1 or not isinstance(packet.get('runtime_id'), str):
                raise ValueError('invalid reference odometry packet')
            if not isinstance(packet.get('stamp_ns'), int) or len(packet.get('pose', ())) != 3:
                raise ValueError('invalid reference odometry pose/stamp')
            if simulation and odometry and packet['stamp_ns'] < odometry[-1]['stamp_ns']:
                odometry.clear()
            odometry.append(packet)
            return tuple(odometry)

        def receive_frames(msg):
            callback = time.time_ns()
            frame = json.loads(msg.data)
            if (not isinstance(frame, dict)
                    or not isinstance(frame.get('stamp'), (int, float))
                    or not math.isfinite(frame['stamp'])
                    or not isinstance(frame.get('objects'), list)):
                raise ValueError('invalid reference observation frame')
            for obj in frame['objects']:
                if (not isinstance(obj, dict) or not isinstance(obj.get('label'), str)
                        or not isinstance(obj.get('color', ''), str)):
                    raise ValueError('invalid reference observation object')
                for key, length in (('position', 2), ('covariance', 4),
                                    ('covariance_stand', 4), ('bbox', 4)):
                    if key not in obj and key in ('covariance_stand', 'bbox'):
                        continue
                    values = obj.get(key)
                    if (not isinstance(values, (list, tuple)) or len(values) != length
                            or not all(isinstance(v, (int, float)) and math.isfinite(v)
                                       for v in values)):
                        raise ValueError('invalid reference observation ' + key)
                for key, default in (('confidence', None), ('radius', 0.0)):
                    value = obj.get(key, default)
                    if not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError('invalid reference observation ' + key)
            # Do not accept local clock/transport metadata from a ROS peer.
            parsed = dict(stamp=frame["stamp"], objects=frame["objects"],
                          _callback_ns=callback, _received_ns=time.time_ns(),
                          _received_monotonic=time.monotonic())
            for key in ("_bridge_start_ns", "_bridge_ready_ns"):
                value = frame.get(key)
                if type(value) is int and 0 < value < 2**63:
                    parsed[key] = value
            frames.append(parsed)
            return tuple(frames)

        def receive_status(msg):
            packet = json.loads(msg.body)
            if packet.get('protocol') != 2 or packet.get('backend') != 'bhuman':
                raise ValueError('invalid reference motion status')
            packet['_received_monotonic'] = receipt_seconds()
            return packet

        registry.topic(key="reference.odometry", msg_type=RpcRespMsg,
            topic="bhuman_motion/odometry" if simulation else "/bhuman_motion/odometry",
            # Keep only the latest pair waiting for a callback. At ~90 Hz a
            # 100-message backlog on K1 can keep every pose past the 120 ms
            # freshness limit. receive_odom retains the interpolation history.
            parse=receive_odom, qos=TopicQoS(depth=2, reliable=False))
        registry.topic(key="reference.status", msg_type=RpcRespMsg,
            topic="bhuman_motion/status" if simulation else "/bhuman_motion/status",
            parse=receive_status)
        if not simulation:
            from ..domains.localization import parse_estimate
            registry.topic(key="localization.estimate", topic="soccer/localization/estimate",
                           msg_type=String, parse=parse_estimate, qos=TopicQoS(depth=1, reliable=False))
            registry.state("reference.timing", {})
        if not shared_observations and not simulation:
            # The deque above is the capture history. A second 8-deep DDS
            # queue adds up to 133 ms at 60 Hz before the observer sees it.
            registry.topic(key="reference.frames", msg_type=String,
                topic="soccer/reference/observations", parse=receive_frames, qos=TopicQoS(depth=2))

    if not shared_observations:
        registry.topic(
            key="detections", msg_type=Detection2DArray,
            parse=capture_detections,
            topic=("soccer/sim/vision/detections" if registry.options.get("sim_detection", False)
                   else "soccer/vision/detections"),
            qos=TopicQoS(reliable=not (simulation and reference)),
        )
    if not (reference and simulation):
        registry.topic(
            key="obstacle_grid", topic="soccer/vision/obstacle_grid", msg_type=OccupancyGrid,
        )


def _qos(options: TopicQoS) -> QoSProfile:
    return QoSProfile(
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=options.depth,
        reliability=(QoSReliabilityPolicy.RELIABLE if options.reliable
                     else QoSReliabilityPolicy.BEST_EFFORT),
        durability=(QoSDurabilityPolicy.TRANSIENT_LOCAL if options.transient_local
                    else QoSDurabilityPolicy.VOLATILE),
    )


class ContextTopics:
    """Retain subscription handles for the lifetime of the host ROS node."""

    def __init__(self, node, registry: ContextRegistry) -> None:
        self.context = registry.context
        self.logger = node.get_logger()
        # Camera exposures can be consumed concurrently with the high-rate
        # motion and referee subscriptions. Keep each camera's callbacks ordered.
        self._camera_group = (MutuallyExclusiveCallbackGroup()
                              if registry.options.get("motion_backend") == "bhuman" else None)
        camera_key = "detections" if registry.options.get("robot_type") == "sim" else "reference.frames"
        self._subscriptions = [
            node.create_subscription(
                spec.msg_type, spec.topic, self._callback(spec), _qos(spec.qos),
                callback_group=self._camera_group if spec.key in (camera_key, "reference.studio_poses") else None)
            for spec in registry.topics
        ]

    def _callback(self, spec: TopicSpec):
        def receive(msg) -> None:
            try:
                value = spec.parse(msg) if spec.parse is not None else msg
            except Exception as exc:
                self.logger.warning(
                    f"Ignoring invalid context input {spec.key} from {spec.topic}: {exc}")
                return
            if value is not None:
                self.context.update(spec.key, value)

        return receive
