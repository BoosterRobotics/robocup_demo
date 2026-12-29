"""Five-a-side off-ball positions, adapted from the K1 team-play formations."""
import math
from dataclasses import dataclass, field
from itertools import permutations


def slot_homes(pitch, tactic):
    area = -pitch.length / 2 + pitch.penaltyAreaLength
    forward = pitch.length / 4
    post = pitch.goalWidth / 2
    circle = pitch.circleRadius
    if tactic == 2:  # defender, forward, two midfielders
        return ((area + circle, .35), (forward, 0.), (0., 1.), (-circle, -1.))
    if tactic == 3:  # defender, forward, midfielder, forward
        return ((area + circle, -post), (forward, pitch.width * .24),
                (0., 0.), (forward, -pitch.width * .24))
    # Two defenders, one forward and one midfielder, in assignment priority order.
    return ((area + circle, -post), (forward, 0.), (area, post), (-circle, 0.))


@dataclass
class FivePlayerFormation:
    tactic: int = 1
    pending: int = 0
    since: float = 0.
    mirrored: bool = False
    slots: dict[int, int] = field(default_factory=dict)
    targets: dict[int, tuple[float, float]] = field(default_factory=dict)

    def update_tactic(self, count, ball, half_length, now):
        next_tactic = self.tactic
        delay = 1.5
        if count < 3:
            next_tactic, delay = 1, 0.
        elif self.tactic == 3 and count < 4:
            next_tactic, delay = 2, 0.
        elif ball:
            x = ball[0] / half_length
            if self.tactic == 1 and x > .15:
                next_tactic = 2
            elif self.tactic == 2 and x < -.15:
                next_tactic = 1
            elif self.tactic == 2 and count == 4 and x > .52:
                next_tactic, delay = 3, 2.
            elif self.tactic == 3 and x < .24:
                next_tactic = 1 if x < -.15 else 2
        if next_tactic == self.tactic:
            self.pending = 0
            return
        if next_tactic != self.pending or now < self.since:
            self.pending, self.since = next_tactic, now
        if now - self.since >= delay:
            self.tactic, self.pending = next_tactic, 0
            self.slots.clear()

    def update(self, pitch, roster, positions, ball, now):
        self.update_tactic(len(roster), ball, pitch.length / 2, now)
        homes = slot_homes(pitch, self.tactic)
        # All formations prioritize the first defender and forward. In tactic
        # two either midfield slot is eligible when only three shirts remain.
        limit = 4 if self.tactic == 2 and len(roster) == 3 else len(roster)
        best = None
        for mirrored in (self.mirrored, not self.mirrored):
            layout = tuple((x, -y if mirrored else y) for x, y in homes)
            for order in permutations(range(limit), len(roster)):
                if limit > len(roster) and (0 not in order or 1 not in order):
                    continue
                costs = []
                for nominal, (pid, slot) in enumerate(zip(roster, order)):
                    # Unheard shirts retain a nominal position in the shared layout.
                    pose = positions.get(pid, homes[nominal])
                    retained = mirrored == self.mirrored and self.slots.get(pid) == slot
                    costs.append(math.dist(pose, layout[slot]) - float(retained))
                score = sorted(costs, reverse=True)
                if best is None or score < best[0]:
                    best = score, mirrored, order, layout
        _, self.mirrored, order, layout = best
        self.slots = dict(zip(roster, order))
        self.targets = {pid: layout[slot] for pid, slot in self.slots.items()}
