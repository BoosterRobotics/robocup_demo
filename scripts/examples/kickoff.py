"""Compare a confirmed pass with a lost reply using two real strategy sessions.

Run from the repository root: python3 -S -m scripts.examples.kickoff
No network, motion service, physics simulator or camera model is involved.
"""

from math import cos, sin

from src.framework.perception.brain.strategy import Frame, Peer, Pose2D, Session

from .decision import adult_pitch

READY, SET, PLAYING = 1, 2, 3
TAKER, RECEIVER = 2, 3


def observation(player, pose, tick, state, pitch):
    """Both robots see the same stationary ball at the origin of the field."""
    now = 10.0 + tick * 0.1
    stamp_ns = round(now * 1e9)
    c, s = cos(pose.theta), sin(pose.theta)
    return Frame(
        pitch=pitch,
        pose=pose,
        self_id=player,
        team=1,
        keeper=1,
        roster=(1 << TAKER) | (1 << RECEIVER),
        state=state,
        kickingTeam=1,
        remaining=600,
        firstHalf=True,
        regulation=True,
        secondary=10 if state == PLAYING else 0,
        # One synthetic GameController packet per tick provides a shared clock.
        now=now,
        monotonicNs=stamp_ns,
        packetNumber=tick,
        refereeNs=stamp_ns,
        known=True,
        detected=True,
        ballUsable=True,
        confidence=100.0,
        bx=0.0,
        by=0.0,
        rx=-pose.x * c - pose.y * s,
        ry=pose.x * s - pose.y * c,
    )


def kickoff(*, drop_replies, pitch=None):
    pitch = pitch or adult_pitch()
    players = {n: Session(session=n) for n in (TAKER, RECEIVER)}
    poses = {TAKER: Pose2D(-1.45, -0.8), RECEIVER: Pose2D(-1.45, 2.0)}
    inbox = {}
    preparation = [READY] * 5 + [SET] * 2
    for tick, state in enumerate(preparation + [PLAYING] * 30):
        outgoing = {}
        for number, session in players.items():
            frame = observation(number, poses[number], tick, state, pitch)
            decision = session.step(frame, inbox.get(number, ()))
            if state == READY:
                poses[number] = decision.target  # Assume the player reached its assigned start.
            if state == PLAYING and number == TAKER and decision.skill == "pass":
                elapsed = (tick - len(preparation)) * 0.1
                target = "player 3" if decision.token else "open space"
                return f"{elapsed:.1f} s, target={target}, token={decision.token}"

            # A successful send and delivery to the peer are different events.
            session.confirmSend()
            if drop_replies and number == RECEIVER and state == PLAYING:
                continue
            other = RECEIVER if number == TAKER else TAKER
            outgoing[other] = [
                Peer(id_=number, lag=0.1, receivedNs=frame.monotonicNs, packet=decision.packet)
            ]
        inbox = outgoing
    raise RuntimeError("No kickoff decision within three seconds")


if __name__ == "__main__":
    print("Reply delivered:", kickoff(drop_replies=False))
    print("Reply lost:     ", kickoff(drop_replies=True))
