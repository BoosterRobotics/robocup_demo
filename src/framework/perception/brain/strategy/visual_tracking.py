"""Reference visual/radio association from brain_team_play.cpp.

Trajectory positions remain in odometry coordinates until publication. A known
own shirt without a radio identity blocks a lane but cannot receive a pass.
"""

from dataclasses import dataclass
import math
from typing import NamedTuple

from .utils import team_play
from .utils.play_ball import team_colors, types


@dataclass
class MovingRival(team_play.Point):
    """Field speed is only actionable for a recent, classified, upright rival."""

    vx: float = 0.
    vy: float = 0.


def rival_point(track, age, side):
    p = track.posToField
    vx, vy = track.velocity
    if (side == team_colors.Shirt_opponent and track.sightings >= 4 and age <= .25
            and not track.fallen and track.confidence >= 60. and .20 <= math.hypot(vx, vy) <= 1.65):
        return MovingRival(p.x, p.y, vx, vy)
    return team_play.Point(p.x, p.y)


class Players(NamedTuple):
    opponents: list
    anonymous_teammates: list
    visible: list
    tactical: list
    nearby_rivals: list


def associate(session, mates, *, observations=None):
    observed = []
    for track in session.data.robots:
        age = session.msecsSince(track.timePoint) * 0.001
        shirt = team_colors.shirt(
            track.color, session.data.teamShirtColors, session.data.opponentShirtColors
        )
        if track.post:
            # Never count a post as a running rival or a receiver.
            continue
        if (
            not session.world.allows_track(track.timePoint.value)
            or age < 0.0
            or (
                age > 0.65
                and (
                    (not track.fallen and track.sightings < 3)
                    or track.expected_misses >= 5
                    or (not track.fallen and shirt == team_colors.Shirt_unknown and age > .85)
                    or track.teammate
                    or shirt == team_colors.Shirt_own
                    or age > 2.2
                )
            )
        ):
            continue
        observed.append((track, rival_point(track, age, shirt), age, shirt))
    edges = []
    previous = getattr(session, "visualAssociations_", {})
    for k, (track, p, age, shirt) in enumerate(observed):
        if track.fallen or age > 0.65:
            continue
        old = (
            previous.get(track.track_id, track.teammate)
            if track.track_id
            else track.teammate
        )
        keeper = team_colors.keeper_shirt(track.color, session.data.teamShirtColors)
        for mate in mates:
            radio_age = session.teamReportAge(session.data.tmStatus[mate.id_ - 1])
            if not 0. <= radio_age <= 2.3:
                continue
            distance = team_play.distance(p, mate.position)
            same = old == mate.id_
            # Do not detach a *known* radio teammate on a single
            # contradictory crop, or acquire an identity by proximity
            # to an opposing shirt. Keep the one-to-one match below.
            if shirt == team_colors.Shirt_opponent and not (
                session.config.physicalK1 and same and track.track_id and radio_age <= .30
                and age <= .15 and distance < .25
            ):
                continue
            if distance < (0.62 if same else 0.40):
                # Prefer compatible shirts in a crowd. A replacement keeper
                # may still wear their regular kit, so this is a soft cue.
                cost = distance - (.16 if same else 0.)
                if shirt == team_colors.Shirt_own:
                    cost -= .14
                    if keeper is not None and keeper != mate.keeper:
                        cost += .24
                edges.append((cost, k, mate.id_))
    matches, used = {}, set()
    for _, k, pid in sorted(edges):
        if k not in matches and pid not in used:
            matches[k] = pid
            used.add(pid)
    opponents, own, visible, tactical, centers = [], [], [], [], []
    associations = {}
    recent = getattr(session, "recent_challengers", {})
    challengers = {}
    for k, (track, p, age, shirt) in enumerate(observed):
        pid = matches.get(k, 0)
        track.teammate = pid
        if pid and shirt == team_colors.Shirt_opponent:
            shirt = team_colors.Shirt_unknown
        if track.track_id:
            associations[track.track_id] = pid
        if observations is not None:
            observations.append((track, p, age, shirt))
        # Field points are owned by this frame. Consumers may copy a target
        # into a plan but must not mutate the common tactical inputs.
        obstacle = types.Obstacle(p, 2.0 * track.posToField.z, age, pid,
                                  own_shirt=(shirt == team_colors.Shirt_own), static=track.fallen)
        tactical.append(obstacle)
        if track.fallen:
            if age <= 2.:
                visible.append(obstacle)
            continue
        if age <= 0.65:
            visible.append(obstacle)
            if not pid and shirt != team_colors.Shirt_own:
                centers.append(p)
                if (session.config.physicalK1 and track.track_id and track.sightings >= 3
                        and track.confidence >= 60. and age <= .18 and not track.expected_misses):
                    challengers[track.track_id] = (track.timePoint.value, p)
            elif not pid and track.track_id in recent and session.duelActive_:
                # A newly blue shirt still blocks every shot and step.
                # Keep the existing contest briefly, without promoting
                # that body to an opponent or renewing the observation.
                when, old_point = recent[track.track_id]
                if (0. <= session.nowSeconds - when <= .18 and team_play.distance(p, old_point) < .25
                        and team_play.distance(p, session.data.ball.posToField) < .75):
                    challengers[track.track_id] = (when, old_point)
                    centers.append(p)
        if not pid:
            (own if shirt == team_colors.Shirt_own else opponents).append(p)
    session.visualAssociations_ = associations
    session.recent_challengers = challengers
    return Players(opponents, own, visible, tactical, centers)
