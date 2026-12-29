"""Translation between Studio's K1 Pro 5v5 scene and Brain's ROS interfaces."""
from copy import deepcopy
import math

STATES = ("INITIAL", "READY", "SET", "PLAYING", "FINISHED")
PHASES = ("NORMAL", "PENALTY_SHOOT_OUT", "EXTRA_TIME", "TIMEOUT")
SET_PLAYS = ("NONE", "DIRECT_FREE_KICK", "INDIRECT_FREE_KICK", "PENALTY_KICK",
             "THROW_IN", "GOAL_KICK", "CORNER_KICK")
PENALTIES = ("NONE", "ILLEGAL_POSITIONING", "MOTION_IN_SET", "MOTION_IN_STOP",
             "LOCAL_GAME_STUCK", "INCAPABLE_ROBOT", "PICKED_UP", "BALL_HOLDING",
             "LEAVING_THE_FIELD", "PLAYING_WITH_ARMS_HANDS", "PUSHING", "CAUTIONED",
             "SENT_OFF", "SUBSTITUTE")
FIELD = [14., 9., 2.1, 2.6, 1.5, 3., 6., 1., 4.]
HOME = tuple(f"robot{i}" for i in range(1, 6))
AWAY = tuple(f"robot{i}" for i in range(6, 11))
ROSTERS = {1: HOME, 2: AWAY}


SHIRTS = ("blue", "red", "yellow", "black", "white", "green", "orange", "purple", "brown", "gray")


def studio_shirts(game, team_id):
    # Studio labels affiliation, including keepers, without identifying roles.
    # A keeper's referee colour can equal the other team's field colour.
    colors = {}
    for team in game.teams:
        color = team.field_player_colour
        team.goalkeeper_colour = color
        colors[team.team_number] = SHIRTS[color] if 0 <= color < len(SHIRTS) else ""
    return {"Teammate": colors[team_id], "Opponent": colors[3 - team_id]}


POINTS = {"Penalty_point": "PenaltyPoint", "L_cross": "LCross", "T_cross": "TCross", "X_cross": "XCross"}
LABELS = {"Ball", "Teammate", "Opponent", "Person", "Robot", "FallenRobot", *POINTS}


def decode_vision(frame, shirts, make_object):
    """Select one supported hypothesis per box, in base_footprint metres."""
    ball, objects = None, []
    for detection in frame.detections:
        result = max((r for r in detection.results if r.hypothesis.class_id in LABELS
                      and math.isfinite(r.hypothesis.score)),
                     key=lambda r: r.hypothesis.score, default=None)
        if result is None:
            continue
        label, score = result.hypothesis.class_id, result.hypothesis.score
        pos = result.pose.pose.position
        if not math.hypot(pos.x, pos.y) < 30:
            continue
        if label == "Ball":
            if ball is None:
                ball = [pos.x, pos.y]
            continue
        if not 0 < score <= 1 or not shirts:
            continue
        box = detection.bbox
        x, y = box.center.position.x, box.center.position.y
        w, h = box.size_x, box.size_y
        if not (w > 0 and h > 0 and all(math.isfinite(v) and abs(v) < 1e6 for v in (x, y, w, h))):
            continue
        fallen = label == "FallenRobot" or w > 1.25 * h
        objects.append(make_object(label=POINTS.get(label, "FallenRobot" if fallen else "Robot"),
                                   color=shirts.get(label, ""), confidence=100. * score,
                                   position_projection=[pos.x, pos.y],
                                   xmin=round(x - w / 2), ymin=round(y - h / 2),
                                   xmax=round(x + w / 2), ymax=round(y + h / 2)))
    return ball, objects


def game_message(packet):
    from game_controller_interface.msg import GameControlData, TeamInfo, RobotInfo

    if packet["version"] != 20 or packet["playersPerTeam"] != 5:
        raise ValueError("Expected Studio Pro 5v5 GameController v20")
    if sorted(t["teamNumber"] for t in packet["teams"]) != [1, 2]:
        raise ValueError("Expected teams 1 and 2")
    msg = GameControlData()
    msg.header = list(b"RGme")
    msg.version = 20
    msg.players_per_team = 5
    msg.packet_number = packet["packetNumber"]
    msg.game_type = ("SMALL", "MIDDLE", "LARGE").index(packet["competitionType"])
    msg.stopped = packet["stopped"]
    msg.game_phase = PHASES.index(packet["gamePhase"])
    msg.state = STATES.index(packet["state"])
    msg.set_play = SET_PLAYS.index(packet["setPlay"])
    msg.first_half = int(packet["firstHalf"])
    msg.kick_off_team = packet["kickingTeam"]
    # Match GameControllerNode::handle_packet(v20) and toLegacySecondaryState.
    msg.secondary_state = msg.game_phase or (0, 4, 5, 6, 9, 8, 7)[msg.set_play]
    msg.secondary_state_info = [msg.kick_off_team, 0 if msg.stopped else 1, 0, 0]
    msg.drop_in_team = 255
    msg.drop_in_time = 0xffff
    msg.secs_remaining = packet["secsRemaining"]
    msg.secondary_time = packet["secondaryTime"]
    teams = []
    for raw in packet["teams"]:
        if len(raw["players"]) != 20:
            raise ValueError("Truncated v20 roster")
        team = TeamInfo(team_number=raw["teamNumber"], field_player_colour=raw["fieldPlayerColour"],
                        goalkeeper_colour=raw["goalkeeperColour"], goalkeeper=raw["goalkeeper"],
                        score=raw["score"], penalty_shot=raw["penaltyShot"],
                        single_shots=raw["singleShots"], message_budget=raw["messageBudget"],
                        coach_sequence=0, coach_message=[])
        team.players = [
            RobotInfo(penalty=PENALTIES.index(p["penalty"]), cautions=p["cautions"],
                      number_of_warnings=0, yellow_card_count=p["cautions"],
                      red_card_count=int(p["penalty"] == "SENT_OFF"),
                      secs_till_unpenalised=p["secsTillUnpenalised"], goal_keeper=i == team.goalkeeper)
            for i, p in enumerate(raw["players"], 1)
        ]
        teams.append(team)
    msg.teams = teams
    return msg


def is_opening_ready(game):
    return (game.state == STATES.index("READY") and game.first_half == 1
            and game.game_phase == PHASES.index("NORMAL") and not game.stopped
            and game.set_play == SET_PLAYS.index("NONE") and game.kick_off_team in (1, 2)
            and all(team.score == 0 for team in game.teams))


def missing_initial(previous, game):
    """Studio may publish reset and kickoff together as a single READY."""
    if previous is None or previous.state != STATES.index("FINISHED") or not is_opening_ready(game):
        return None
    initial = deepcopy(game)
    initial.state = STATES.index("INITIAL")
    initial.packet_number = (game.packet_number - 1) % 256
    return initial


def parameters(base, root, jersey, team_id=1):
    """Use a separate fully qualified node name and parameter file per player."""
    name = ROSTERS[team_id][jersey - 1]
    params = deepcopy(base["brain_node"]["ros__parameters"])
    share = root / "install/share/brain"
    overrides = {
        "tree_file_path": str(share / "behavior_trees/game.xml"),
        "vision_config_path": str(root / "vision/vision.yaml"),
        "vision_config_local_path": "",
        "game.team_id": team_id, "game.player_id": jersey,
        "game.player_role": "goal_keeper" if jersey == 1 else "striker",
        "game.number_of_players": 5, "game.field_type": "adult_size",
        "motion.backend": "bhuman", "robot.odom_factor": 1.,
        "strategy.stabilize_duel_direction": True,
        "simulation.loopback_team_com": True, "simulation.native_ball_model": True,
        "simulation.use_simulated_carpet": True, "simulation.field_dimensions": FIELD,
        "localization.continuous_ukf": False, "enable_com": True,
        "game_control_ip": "127.0.0.1", "use_sim_time": False,
        "strategy.kickoff_whistle.enable": False, "sound.enable": False,
        "rerunLog.enable_tcp": False, "rerunLog.enable_file": False,
        "debug.low_frequency_status.mode_enable": False,
        "debug.low_frequency_status.field_ascii_enable": False,
    }
    for key, value in overrides.items():
        parts = key.split(".")
        parent = params
        for part in parts[:-1]:
            parent = parent.setdefault(part, {})
        parent[parts[-1]] = value
    return {f"/k1_demo/{name}/brain_node": {"ros__parameters": params}}


def remaps(name):
    # Brain subscribes to absolute ROS names, even when a node namespace is set.
    ns = f"/k1_demo/{name}"
    mapping = {"__ns": ns, "/robocup/game_controller": "/k1_demo/game_controller",
               "/low_state": f"/{name}/low_state", "/head_pose_stamped": f"/{name}/head_pose_stamped"}
    private = ("bhuman_motion/heartbeat", "bhuman_motion/request", "bhuman_motion/ball_observation",
               "bhuman_motion/status", "bhuman_motion/odometry", "booster_vision/detection",
               "booster_vision/line_segments", "remote_controller_state", "whistle_detected",
               "kick_ball", "simulation/ball_player", "brain/ball_tracking_diagnostics",
               "play_sound", "speak")
    mapping.update({f"/{topic}": f"{ns}/{topic}" for topic in private})
    return [arg for src, dst in mapping.items() for arg in ("-r", f"{src}:={dst}")]


def ball_sample(previous, frame_us, x, y):
    """Differentiate in simulation time. Do not turn a reset into a moving ball."""
    vx = vy = 0.
    if previous is not None:
        dt = (frame_us - previous[0]) * 1e-6
        if 0. < dt <= .25:
            vx, vy = (x - previous[1]) / dt, (y - previous[2]) / dt
            if math.hypot(vx, vy) > 15.:
                vx = vy = 0.
    return frame_us, x, y, vx, vy


class VisionBall:
    """One robot's Studio detections. Empty frames advance time but never last_seen."""

    def __init__(self):
        self.frame = self.seen_us = -1
        self.received_ns = self.seen_ns = 0
        self.relative = None
        self.sample = None
        self.observer = None
        self.observer_velocity = None
        self.shot_pose = None

    def observe(self, frame, relative, ns):
        if frame <= self.frame:
            return
        self.frame, self.received_ns = frame, ns
        if relative is not None:
            self.relative = relative
            self.seen_us, self.seen_ns = frame, ns
            self._project()

    def set_observer(self, frame, pose):
        # The observer and detections have the same simulation stamp, but
        # separate DDS subscriptions can deliver them in either order.
        if self.observer is None or frame > self.observer[0]:
            self.observer_velocity = None
            if self.observer is not None:
                stamp, previous = self.observer
                dt = (frame - stamp) * 1e-6
                if .01 <= dt <= .2:
                    velocity = [(pose[i] - previous[i]) / dt for i in range(2)]
                    if math.hypot(*velocity) <= 3.5:
                        self.observer_velocity = velocity
            self.observer = frame, pose
            self._project()

    def _project(self):
        if self.relative is None or self.observer is None or self.observer[0] != self.seen_us:
            return
        x, y, yaw = self.observer[1]
        self.shot_pose = {"us": self.seen_us, "yaw": yaw, "velocity": self.observer_velocity}
        dx, dy = self.relative
        c, s = math.cos(yaw), math.sin(yaw)
        self.sample = ball_sample(self.sample, self.seen_us, x + c * dx - s * dy, y + s * dx + c * dy)

    def model(self, pose, ns, clock_us):
        model = {"frame_us": clock_us, "detection_us": self.frame, "detection_stamp_ns": self.received_ns,
                 "has_ball": self.frame >= 0 and self.frame == self.seen_us,
                 "seen_stamp_ns": 0, "seen_us": -1, "seen": False,
                 "position": [0., 0.], "velocity": [0., 0.]}
        age_ns, age_us = ns - self.seen_ns, clock_us - self.seen_us
        if self.relative is None or not 0 <= age_ns < 500_000_000 or not 0 <= age_us < 500_000:
            return model
        seen = model["has_ball"] and age_ns < 100_000_000 and age_us < 100_000
        model.update(seen_stamp_ns=self.seen_ns, seen_us=self.seen_us, seen=seen, position=self.relative)
        # Use the measured base_footprint coordinates directly. Neither a
        # missing observer pose nor a late pose should stall a detection.
        if self.sample is not None and self.sample[0] == self.seen_us:
            if seen and self.shot_pose is not None and self.shot_pose["us"] == self.seen_us:
                model["shot_pose"] = self.shot_pose
            x, y, yaw = pose
            _, bx, by, vx, vy = self.sample
            c, s = math.cos(yaw), math.sin(yaw)
            model["velocity"] = [c * vx + s * vy, c * vy - s * vx]
            if not seen:
                dx, dy = bx - x, by - y
                model["position"] = [c * dx + s * dy, c * dy - s * dx]
        return model
