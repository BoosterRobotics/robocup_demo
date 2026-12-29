"""Exercise a built red team's native Color -> Cognition pipeline without ROS.

Run under Studio's Python 3.10 with the extracted red .agent directory as argv[1].
"""
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS


def check(agent):
    runtime = agent / "res/bhuman"
    os.chdir(runtime)
    sys.path[:0] = [str(runtime), str(next(agent.glob("agent/**/player.py")).parent)]
    import studio_bhuman
    from player import ExposurePoses, landmarks
    from referee import translate

    player = studio_bhuman.Player(2, True)
    teams = [dict(teamNumber=n, fieldPlayerColour=2-n, goalkeeperColour=2-n,
                  score=0, penaltyShot=0, singleShots=0, messageBudget=1200,
                  players=[dict(penalty=0, secsTillUnpenalised=0, cautions=0)] * 5)
             for n in (1, 2)]
    def referee(ms):
        return translate(dict(version=20, playersPerTeam=5, gamePhase=0, state=3, stopped=False,
                              packetNumber=ms//100 % 256, competitionType=1, setPlay=0, firstHalf=True,
                              kickingTeam=1, secsRemaining=580-ms//1000, secondaryTime=0, teams=teams), 2)[0]

    def detect(label, x, y, score=1.):
        return NS(hypothesis=NS(class_id=label, score=score),
                  pose=NS(pose=NS(position=NS(x=x, y=y))))

    box = NS(center=NS(position=NS(x=320., y=180.)), size_x=30., size_y=50.)
    boxes = [NS(bbox=box, results=results) for results in (
        [detect("Opponent", 2., .5), detect("Teammate", 2., .5, .1)],
        [detect("Teammate", 1., 0.)], [detect("Person", 1., -.5)],
        [detect("Opponent", float('nan'), 0.)], [detect("unused", 2., 2.)])]
    pose = NS(position=NS(x=0., y=0.), orientation=NS(x=0., y=0., z=0., w=1.))

    def submit(msg, received, clock, capture):
        player.detections(ExposurePoses.key(msg) // 10**6, 640, 360, [270., 270., 320., 180.],
                          list(landmarks(msg, studio_bhuman.Landmark)), [], capture)

    pairs = ExposurePoses(submit)

    def run(ms, detections, delay=40, order="pose", x=200., yaw=math.pi/2):
        now = ms + delay
        player.field_pose([x, 0., yaw])
        player.joints(now, [0.]*22, [0.]*22, [0.]*22, [0.]*3, [0.]*3, [0., 0., 9.81], 1.)
        player.clock(now)
        player.referee(now, referee(now))
        header = NS(stamp=NS(sec=ms//1000, nanosec=(ms%1000)*10**6), frame_id="world")
        msg = NS(header=header, detections=detections)
        stamped = NS(header=header, pose=pose)
        if order == "pose":
            pairs.pose(stamped)
        pairs.detections(msg, time.monotonic() - (1. if order == "missing" else 0.), now)
        if order == "detections":
            pairs.pose(stamped)
        assert player.start()
        deadline = time.monotonic() + 5.
        while time.monotonic() < deadline:
            state = player.status()
            if state["time"] == 100000 + ms:
                assert state["playerPosePaired"] == (order != "missing")
                return state["obstaclesRelativeMm"], state["opponentsOnFieldMm"]
            time.sleep(.002)
        raise AssertionError(player.status())

    for ms, order in ((1000, "pose"), (1050, "detections")):
        bodies, rivals = run(ms, boxes, order=order)
        assert len(rivals) == 1 and math.dist(rivals[0], (2000, 500)) < .1
        assert len(bodies) == 3
        for actual, expected in zip(bodies, [(500, -1800, 2), (0, -800, 3), (-500, -800, 1)]):
            assert math.dist(actual, expected) < .1
    assert run(1100, []) == ([], [])
    bodies, rivals = run(1150, boxes, order="missing")
    assert math.dist(bodies[0], (2000, 500, 2)) < .1 and math.dist(rivals[0], (-300, 2000)) < .1
    assert run(1200, boxes, delay=301) == ([], [])
    assert run(1550, boxes, x=3000.) == ([], [])
    assert run(1600, boxes, delay=300)[1]

    # Keep the ball and the observer stationary. Only change the blocking
    # player. The high-level request can remain 'shoot' in all three cases.
    pose.position.x = 4.55
    ball = NS(bbox=box, results=[detect("Ball", .45, 0.)])
    blocker = NS(bbox=box, results=[detect("Opponent", 1.05, .10)])
    directions = []
    ms = 2000
    for count, objects in ((350, [ball]), (170, [ball, blocker]), (130, [ball])):
        for _ in range(count):
            run(ms, objects, delay=0, x=4550., yaw=0.)
            ms += 20
        state = player.status()
        assert state["state"] == "playing" and state["motion"] == "walkToBallAndKick", state
        assert state["ballLastSeen"] == state["time"]
        directions.append(math.degrees(state["targetDirectionRad"]))
    print("Kick direction in degrees (clear, blocked, clear)", directions)
    assert abs(directions[1] - directions[0]) > 5. and abs(directions[2] - directions[0]) < 1.
    print("Native Studio player model checks passed.")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
