import json
import os
import signal
import socket
import struct
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


GAMECONTROLLER_STRUCT_HEADER = b"RGme"
MIN_GAMECONTROLLER_VERSION = 20
MAX_NUM_PLAYERS = 20
KICKING_TEAM_NONE = 255

ROBOT_INFO_STRUCT = struct.Struct("<3B")
TEAM_INFO_STRUCT = struct.Struct(f"<6B H H {MAX_NUM_PLAYERS * ROBOT_INFO_STRUCT.size}s")
GAME_CONTROL_DATA_STRUCT = struct.Struct(f"<4s 10B h h {2 * TEAM_INFO_STRUCT.size}s")
_TIMESPEC = struct.Struct("@ll")
_SO_TIMESTAMPNS = getattr(socket, "SO_TIMESTAMPNS", 35)  # Linux asm-generic/socket.h, 64-bit


def enable_kernel_stamps(sock):
    # Enable timestamping *before* reception. Without it Linux can assign a
    # timestamp on dequeue when SIOCGSTAMPNS is queried, hiding queue time.
    if sys.platform != "linux" or _TIMESPEC.size != 16:
        return False
    try:
        sock.setsockopt(socket.SOL_SOCKET, _SO_TIMESTAMPNS, 1)
    except OSError:
        return False
    return True


def receive_packet(sock, kernel_stamps):
    if not kernel_stamps:
        data, addr = sock.recvfrom(4096)
        return data, addr, time.monotonic_ns()
    data, ancillary, _, addr = sock.recvmsg(4096, socket.CMSG_SPACE(_TIMESPEC.size))
    now = time.monotonic_ns()
    for level, kind, payload in ancillary:
        if level == socket.SOL_SOCKET and kind == _SO_TIMESTAMPNS:
            seconds, nanos = _TIMESPEC.unpack(payload)
            # Map the kernel realtime stamp to the monotonic receipt clock.
            age_ns = time.time_ns() - (seconds * 1_000_000_000 + nanos)
            # A backward clock step must not turn a queued release into fresh permission.
            return data, addr, max(1, now - age_ns) if age_ns >= 0 else 1
    return data, addr, now


def _enum_name(mapping: dict[int, str], value: int, field: str) -> str:
    try:
        return mapping[value]
    except KeyError as exc:
        raise ValueError(f"unknown {field} value: {value}") from exc


def get_competition_type(value: int) -> str:
    return _enum_name(
        {
            0: "SMALL",
            1: "MIDDLE",
            2: "LARGE",
        },
        value,
        "competitionType",
    )


def get_game_phase(value: int) -> str:
    return _enum_name(
        {
            0: "NORMAL",
            1: "PENALTY_SHOOT_OUT",
            2: "EXTRA_TIME",
            3: "TIMEOUT",
        },
        value,
        "gamePhase",
    )


def get_state(value: int) -> str:
    return _enum_name(
        {
            0: "INITIAL",
            1: "READY",
            2: "SET",
            3: "PLAYING",
            4: "FINISHED",
        },
        value,
        "state",
    )


def get_set_play(value: int) -> str:
    return _enum_name(
        {
            0: "NONE",
            1: "DIRECT_FREE_KICK",
            2: "INDIRECT_FREE_KICK",
            3: "PENALTY_KICK",
            4: "THROW_IN",
            5: "GOAL_KICK",
            6: "CORNER_KICK",
        },
        value,
        "setPlay",
    )


def get_penalty(value: int) -> str:
    return _enum_name(
        {
            0: "NONE",
            1: "ILLEGAL_POSITIONING",
            2: "MOTION_IN_SET",
            3: "MOTION_IN_STOP",
            4: "LOCAL_GAME_STUCK",
            5: "INCAPABLE_ROBOT",
            6: "PICKED_UP",
            7: "BALL_HOLDING",
            8: "LEAVING_THE_FIELD",
            9: "PLAYING_WITH_ARMS_HANDS",
            10: "PUSHING",
            11: "CAUTIONED",
            12: "SENT_OFF",
            13: "SUBSTITUTE",
        },
        value,
        "penalty",
    )


class RobotInfo:
    def __init__(self):
        self.penalty = 0
        self.secsTillUnpenalised = 0
        self.cautions = 0

    @staticmethod
    def unpack(data):
        info = RobotInfo()
        info.penalty, info.secsTillUnpenalised, info.cautions = ROBOT_INFO_STRUCT.unpack(data)
        return info


class TeamInfo:
    def __init__(self):
        self.teamNumber = 0
        self.fieldPlayerColour = 0
        self.goalkeeperColour = 0
        self.goalkeeper = 0
        self.score = 0
        self.penaltyShot = 0
        self.singleShots = 0
        self.messageBudget = 0
        self.players = [RobotInfo() for _ in range(MAX_NUM_PLAYERS)]

    @staticmethod
    def unpack(data):
        info = TeamInfo()
        (
            info.teamNumber,
            info.fieldPlayerColour,
            info.goalkeeperColour,
            info.goalkeeper,
            info.score,
            info.penaltyShot,
            info.singleShots,
            info.messageBudget,
            players_data,
        ) = TEAM_INFO_STRUCT.unpack(data)

        for i in range(MAX_NUM_PLAYERS):
            start = i * ROBOT_INFO_STRUCT.size
            info.players[i] = RobotInfo.unpack(players_data[start:start + ROBOT_INFO_STRUCT.size])
        return info


class RoboCupGameControlData:
    def __init__(self):
        self.header = b""
        self.version = 0
        self.packetNumber = 0
        self.playersPerTeam = 0
        self.competitionType = 0
        self.stopped = 0
        self.gamePhase = 0
        self.state = 0
        self.setPlay = 0
        self.firstHalf = 0
        self.kickingTeam = KICKING_TEAM_NONE
        self.secsRemaining = 0
        self.secondaryTime = 0
        self.teams = [TeamInfo(), TeamInfo()]

    def unpack(self, data):
        if len(data) < 5 or data[:4] != GAMECONTROLLER_STRUCT_HEADER:
            raise ValueError("invalid GameController header")
        version = data[4]
        if version < MIN_GAMECONTROLLER_VERSION:
            raise ValueError(f"unsupported GameController version: {version}")
        if len(data) != self.sizeof():
            raise ValueError(f"v{version} invalid length={len(data)}, expected={self.sizeof()}")
        (
            self.header,
            self.version,
            self.packetNumber,
            self.playersPerTeam,
            self.competitionType,
            self.stopped,
            self.gamePhase,
            self.state,
            self.setPlay,
            self.firstHalf,
            self.kickingTeam,
            self.secsRemaining,
            self.secondaryTime,
            teams_data,
        ) = GAME_CONTROL_DATA_STRUCT.unpack(data)

        if not 1 <= self.playersPerTeam <= MAX_NUM_PLAYERS:
            raise ValueError(f"invalid playersPerTeam: {self.playersPerTeam}")

        self.teams[0] = TeamInfo.unpack(teams_data[:TEAM_INFO_STRUCT.size])
        self.teams[1] = TeamInfo.unpack(teams_data[TEAM_INFO_STRUCT.size:])

    @staticmethod
    def sizeof():
        return GAME_CONTROL_DATA_STRUCT.size


class GameControllerNode(Node):
    def __init__(self, name):
        from game_controller.jerseys import JerseyPalette

        super().__init__(name)
        self._socket = None
        self._thread = None
        self._link_stats = None
        training = os.getenv("SOCCER_K1_JERSEYS") if os.getenv("SOCCER_K1_COMM_RUN") else None
        self._jerseys = JerseyPalette(self.get_logger(), training)

        self.declare_parameter("port", 3838)
        self.declare_parameter("enable_ip_white_list", False)
        self.declare_parameter("ip_white_list", [""])

        self._port = self.get_parameter("port").get_parameter_value().integer_value
        self._enable_ip_white_list = self.get_parameter("enable_ip_white_list").get_parameter_value().bool_value
        self._ip_white_list = self.get_parameter("ip_white_list").get_parameter_value().string_array_value

        self.get_logger().info(f"[get_parameter] port: {self._port}")
        self.get_logger().info(f"[get_parameter] enable_ip_white_list: {self._enable_ip_white_list}")
        self.get_logger().info(f"[get_parameter] ip_white_list(len={len(self._ip_white_list)})")
        for i, ip in enumerate(self._ip_white_list):
            self.get_logger().info(f"[get_parameter]     --[{i}]: {ip}")

        self._publisher = self.create_publisher(String, "/soccer/game_controller", 10)
        self._packet_count = 0
        self._logged_blocked_ips = set()

        self.get_logger().info(
            f"Accepting RoboCupGameControlData v{MIN_GAMECONTROLLER_VERSION}+ "
            f"({RoboCupGameControlData.sizeof()} bytes)"
        )

    def __del__(self):
        if self._socket:
            self._socket.close()
        if self._thread and self._thread.is_alive():
            self._thread.join()

    def init(self):
        if os.getenv("SOCCER_K1_COMM_RUN"):
            from game_controller.link_stats import start_stats
            self._link_stats = start_stats("gc", self.get_logger())
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._kernel_stamps = enable_kernel_stamps(self._socket)
        if not self._kernel_stamps:
            self.get_logger().warning("UDP kernel timestamps unavailable; using socket read time")
        self._socket.bind(("0.0.0.0", self._port))

        self.get_logger().info(f"Listening for UDP broadcast on 0.0.0.0:{self._port}")

        self._thread = threading.Thread(target=self.spin)
        self._thread.daemon = True
        self._thread.start()

    def spin(self):
        while rclpy.ok():
            try:
                data, addr, received_ns = receive_packet(self._socket, self._kernel_stamps)
                remote_ip = addr[0]

                if not self.check_ip_white_list(remote_ip):
                    if remote_ip not in self._logged_blocked_ips:
                        self.get_logger().info(
                            f"received packet from {remote_ip}, but not in ip white list, ignore it"
                        )
                        self._logged_blocked_ips.add(remote_ip)
                    continue

                game_data = RoboCupGameControlData()
                game_data.unpack(data)
                game_data.received_ns = received_ns
                if self._link_stats:
                    self._link_stats.emit("gc_rx", session=remote_ip, sequence=game_data.packetNumber)
                msg = self.handle_packet(game_data, remote_ip)
                self._publisher.publish(msg)

                self._packet_count += 1
                if self._packet_count % 10 == 0:
                    self.get_logger().info(
                        f"handle packet successfully ip={remote_ip}, "
                        f"packet_number={game_data.packetNumber}, total={self._packet_count}"
                    )

            except Exception as e:
                self.get_logger().error(f"receiving UDP message failed: {str(e)}")
                continue

    def check_ip_white_list(self, ip):
        if not self._enable_ip_white_list:
            return True
        return ip in self._ip_white_list

    def handle_packet(self, data, remote_ip=None):
        packet = {
            "sourceIp": remote_ip,
            "receivedMonotonicNs": getattr(data, "received_ns", 0),
            "version": data.version,
            "packetNumber": data.packetNumber,
            "playersPerTeam": data.playersPerTeam,
            "competitionType": get_competition_type(data.competitionType),
            "stopped": bool(data.stopped),
            "gamePhase": get_game_phase(data.gamePhase),
            "state": get_state(data.state),
            "setPlay": get_set_play(data.setPlay),
            "firstHalf": bool(data.firstHalf),
            "kickingTeam": data.kickingTeam,
            "secsRemaining": data.secsRemaining,
            "secondaryTime": data.secondaryTime,
            "teams": [],
        }

        for team in data.teams:
            packet["teams"].append(
                {
                    "teamNumber": team.teamNumber,
                    "fieldPlayerColour": team.fieldPlayerColour,
                    "goalkeeperColour": team.goalkeeperColour,
                    "goalkeeper": team.goalkeeper,
                    "score": team.score,
                    "penaltyShot": team.penaltyShot,
                    "singleShots": team.singleShots,
                    "messageBudget": team.messageBudget,
                    "players": [
                        {
                            "penalty": get_penalty(player.penalty),
                            "secsTillUnpenalised": player.secsTillUnpenalised,
                            "warnings": 0,
                            "cautions": player.cautions,
                        }
                        for player in team.players
                    ],
                }
            )

        if getattr(self, "_jerseys", None):
            self._jerseys.annotate(packet)
        msg = String()
        msg.data = json.dumps(packet)
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = GameControllerNode("game_controller_node")
    node.init()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node._link_stats is not None:
            node._link_stats.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
