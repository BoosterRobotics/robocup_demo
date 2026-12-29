"""Read-only ROS check of the live Studio K1 match, run inside its ROS environment."""
import argparse
import json
import math
import time
from collections import Counter
from urllib.request import urlopen

import rclpy
from booster_interface.msg import LowCmd, LowState
from booster_msgs.msg import RpcRespMsg
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String


def sample(seconds, require_playing, require_active=False):
    counts = Counter()
    last_received = {}
    latest = {}
    first_clock = None
    initial_angles = {}
    max_joint_change = {}
    sensor_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    field_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                           reliability=ReliabilityPolicy.RELIABLE)

    def subscribe(node, topic, msg_type, extract, qos=sensor_qos):
        def receive(msg):
            try:
                latest[topic] = extract(msg)
            except (KeyError, ValueError, TypeError) as exc:
                latest[topic] = {'error': str(exc)}
            counts[topic] += 1
            last_received[topic] = time.monotonic()
        node.create_subscription(msg_type, topic, receive, qos)

    def read_low(name, msg):
        angles = [joint.q for joint in msg.motor_state_serial]
        if len(angles) != 22 or not all(math.isfinite(a) for a in angles):
            return False
        baseline = initial_angles.setdefault(name, angles)
        change = max(abs(a - b) for a, b in zip(angles, baseline))
        max_joint_change[name] = max(change, max_joint_change.get(name, 0.))
        return True

    def read_joints(msg):
        return (msg.cmd_type == LowCmd.CMD_TYPE_SERIAL and len(msg.motor_cmd) == 22
                and all(math.isfinite(j.q) for j in msg.motor_cmd))

    def read_clock(msg):
        nonlocal first_clock
        stamp = msg.clock.sec + msg.clock.nanosec * 1e-9
        if first_clock is None:
            first_clock = stamp
        return stamp

    def read_referee(msg):
        game = json.loads(msg.data)
        return {'version': game['version'], 'state': game['state'], 'stopped': game['stopped'],
                'players_per_team': game['playersPerTeam'],
                'teams': [t['teamNumber'] for t in game['teams']]}

    def read_red(msg):
        report = json.loads(msg.data)
        return {key: report.get(key) for key in
                ('time', 'player', 'visionSource', 'poseSource', 'robotPose', 'observe', 'custom',
                 'sentJointTime', 'motion', 'phase')}

    def read_blue(msg):
        report = json.loads(msg.body)
        return {key: report.get(key) for key in
                ('simulation', 'robot_mode', 'owns_control', 'ready', 'owner', 'fault', 'recovery_phase')}

    field, clock, referee = '/soccer/field_info', '/clock', '/soccer/game_controller'
    rclpy.init(args=[])
    node = rclpy.create_node('check_studio_5v5')
    try:
        subscribe(node, field, String, lambda m: json.loads(m.data)['dimensions'], field_qos)
        subscribe(node, clock, Clock, read_clock)
        subscribe(node, referee, String, read_referee)
        for i in range(1, 11):
            prefix = f'/robot{i}/'
            subscribe(node, prefix + 'low_state', LowState, lambda m, i=i: read_low(i, m))
            subscribe(node, prefix + 'joint_ctrl', LowCmd, read_joints)
            if i <= 5:
                subscribe(node, prefix + 'bhuman/decision', String, read_red)
            else:
                subscribe(node, prefix + 'bhuman_motion/status', RpcRespMsg, read_blue)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        end = time.monotonic()
    finally:
        node.destroy_node()
        rclpy.shutdown()

    def fresh(topic):
        return counts[topic] >= 2 and end - last_received[topic] <= 3

    checks = []
    dimensions = latest.get(field, {})
    game = latest.get(referee, {})
    if (dimensions.get('length'), dimensions.get('width')) != (14, 9):
        checks.append('missing or incorrect field dimensions')
    if (not fresh(referee) or game.get('players_per_team') != 5
            or sorted(game.get('teams', [])) != [1, 2]):
        checks.append('missing or incorrect referee roster')
    if game.get('version') != 20:
        checks.append('expected GameController v20; regenerate the PySoccer scene and reopen Studio')
    if require_playing and (game.get('state') not in (3, 'PLAYING') or game.get('stopped') is not False):
        checks.append('referee not PLAYING')
    if require_active:
        # Kickoff has already been observed. A goal can legitimately return the
        # referee to READY while these ten robots are being sampled.
        try:
            with urlopen('http://127.0.0.1:38383/status', timeout=4) as response:
                match = json.load(response).get('match') or {}
            game['match_status'] = match.get('status')
        except (OSError, ValueError) as error:
            checks.append(f'cannot read match status: {error}')
        if game.get('match_status') != 'active' or game.get('stopped') is not False:
            checks.append('referee match is not active')
    if not fresh(clock) or latest[clock] <= first_clock:
        checks.append('simulation clock did not advance')

    robots = {}
    for i in range(1, 11):
        name = f'robot{i}'
        prefix = f'/{name}/'
        low, joints = prefix + 'low_state', prefix + 'joint_ctrl'
        status = prefix + ('bhuman/decision' if i <= 5 else 'bhuman_motion/status')
        state = latest.get(status, {})
        errors = []
        if not fresh(low) or latest.get(low) is not True:
            errors.append('low_state')
        if not fresh(joints) or latest.get(joints) is not True:
            errors.append('joint_ctrl')
        if not fresh(status):
            errors.append('decision' if i <= 5 else 'status')
        elif i <= 5:
            if (state.get('player') != i or state.get('custom') is not True
                    or state.get('observe') is not False or state.get('visionSource') != 'studio_detections'
                    or state.get('poseSource') != 'physics_ground_truth' or not state.get('sentJointTime')):
                errors.append('red control')
        elif (state.get('simulation') is not True or state.get('owner') != 'strategy'
              or state.get('robot_mode') != 3 or state.get('owns_control') is not True
              or state.get('ready') is not True or state.get('fault')):
            errors.append('blue control')
        robots[name] = {'low_state_frames': counts[low], 'joint_ctrl_frames': counts[joints],
                        'max_measured_joint_change_rad': round(max_joint_change[i], 4) if i in max_joint_change else None,
                        'report_frames': counts[status], 'report': state, 'errors': errors}
        if errors:
            checks.append(f"{name}: {', '.join(errors)}")

    return {'ok': not checks, 'sim_clock_s': [first_clock, latest.get(clock)],
            'field_m': dimensions, 'referee': game, 'robots': robots, 'errors': checks}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', default=12, type=float, help='wall-clock sample duration')
    parser.add_argument('--require-playing', action='store_true')
    parser.add_argument('--require-active', action='store_true',
                        help='allow an active match to re-enter READY/SET after kickoff')
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds must be finite and positive')
    report = sample(args.seconds, args.require_playing, args.require_active)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report['ok'] else 1)
