"""Run a synthetic decision and a referee stop without opening ROS or hardware."""

from dataclasses import replace

from src.framework.perception.brain.strategy import Frame, Pitch, Pose2D, Session
from src.framework.perception.localization.localization.field_dimensions import FD_M_FIELD


def adult_pitch():
    """Dimensions in metres. Both examples use the same field."""
    return Pitch(*FD_M_FIELD.to_list())


def main():
    session = Session(session=77)  # Fixed for reproducibility. Reuse the session across ticks.
    # Player 1 faces +x, with the ball 40 cm ahead and 3 m from goal.
    playing = Frame(
        pitch=adult_pitch(),
        pose=Pose2D(3.6, 0.0, 0.0),
        now=100.0,
        simulation=True,
        team=70,
        self_id=1,
        keeper=5,
        roster=sum(1 << n for n in range(1, 6)),
        state=3,
        kickingTeam=255,
        remaining=600,
        firstHalf=True,
        regulation=True,
        known=True,
        detected=True,
        ballUsable=True,
        confidence=100.0,
        bx=4.0,
        rx=0.4,
    )
    paused = replace(playing, now=100.1, stopped=True)
    for label, frame in (("PLAYING", playing), ("STOP", paused)):
        decision = session.step(frame)
        print(f"{label}: skill={decision.skill}, speed={decision.speed:.2f} m/s")
        # No radio here. In a real transport, call confirmSend() only after a successful send.


if __name__ == "__main__":
    main()
