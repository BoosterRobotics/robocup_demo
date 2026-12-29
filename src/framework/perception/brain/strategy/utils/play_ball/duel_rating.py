"""Frame-local Zweikampf potential field. See LICENSE and LICENSE.bhuman."""

import math
from dataclasses import dataclass

from ..._runtime import Record, clamp, divide
from ..team_play import Point, angle, distance
from .geometry import bearing, polar, scale
from .types import degree


@dataclass
class DuelEndpointRating(Record):
    value: float = 0.
    teammate: int = 0


@dataclass(frozen=True)
class _Outlet:
    player: int
    position: Point
    wanted: bool
    direction: float
    lead: Point
    approach: float
    separation: float


def _edge(d, radius):
    if d >= radius:
        return 0.
    return (radius - (d if d > 0. else 0.)) * (1. / 3.)


class DuelField:
    """Prepare geometry once per search, never across poses or camera frames."""

    def __init__(self, ball, robot, field, obstacles, mates, requested):
        self.ball, self.robot, self.field = ball, robot, field
        self.goal = Point(field.x, 0.)
        self.goal_heading = bearing(ball, self.goal)
        self.half = field.goalWidth * .5
        self.post_margin = self.half - field.postRadius
        self.posts = (Point(field.x, self.half), Point(field.x, -self.half))
        self.attraction = math.hypot(2. * field.x, field.y)
        self.attraction_factor = divide(1.5, self.attraction)
        self.obstacles = [o.position for o in obstacles if abs(o.position.x) <= field.x]
        self.back = -.5 * field.x - .5
        self.clipped = Point(max(ball.x, self.back), ball.y)
        self.outlets = []
        for mate in mates:
            if mate.id_ <= 0:
                continue
            pos = mate.position
            direction = bearing(pos, self.goal)
            lead = polar(pos, .3, direction)
            self.outlets.append(_Outlet(
                mate.id_, pos, mate.id_ == requested, direction, lead, bearing(ball, lead),
                scale(distance(pos, self.clipped) - .5, 0., 2.),
            ))
        self.top = clamp(field.y - ball.y, .001, 3.)
        self.bottom = clamp(field.y + ball.y, .001, 3.)
        self.left = clamp(ball.x + field.x, .001, 3.)
        self.right = clamp(field.x - ball.x, .001, 3.)

    def _border_and_goal(self, end):
        f, half, y = self.field, self.half, self.ball.y
        forward = max(0., f.x - end.x)
        border = (_edge(f.y - end.y, self.top if end.y < y else 3.)
                  + _edge(f.y + end.y, self.bottom if end.y > y else 3.)
                  + _edge(end.x + f.x, self.left if end.x > self.ball.x else 3.))
        if abs(end.y) > half - 1.5 * f.postRadius:
            border += _edge(f.x - end.x, self.right if end.x < self.ball.x else 3.)
        value = min(1., border)
        in_goal = abs(end.y) < half
        near_post = abs(end.y) > self.post_margin and end.x > f.x - 2. * f.postRadius
        if in_goal and not near_post:
            value -= 3. if end.x > f.x else max(0., (self.attraction - forward) * self.attraction_factor)
        elif in_goal or forward > 3.:
            d = math.hypot(end.x - f.x, end.y - math.copysign(self.post_margin, end.y))
            value -= max(0., (self.attraction - d) * self.attraction_factor)
        if end.x > f.x - f.penaltyLength and abs(end.y) >= self.post_margin:
            value += max(0., (f.penaltyLength - forward) * divide(1., f.penaltyLength))
        return value

    def _repel(self, end, pos, d, closest, repel_range, post=False):
        if d > closest:
            return 0.
        # The angular term can only shrink the radius. Most distant
        # endpoints need neither a bearing nor a repulsion calculation.
        radius = .35 * (d + (min(1., closest) if post else closest))
        rating = 0.
        if d < radius:
            turn = scale(abs(bearing(end, pos)), 60. * degree, 150. * degree)
            radius *= 1. - .5 * turn
            rating = max(0., (repel_range - max(0., d - radius + repel_range)) * (1. / repel_range))
        ball = self.ball
        side = pos.y + (.2 if pos.y > ball.y else -.2)
        if (end.y - side) * (ball.y - side) < 0. and pos.x < end.x:
            rating = max(rating, .3 * scale(abs(ball.y - pos.y), 0., .2)
                         * scale(abs(end.y - side), 0., .1) * scale(pos.x + .3 - ball.x, 0., .3))
        return rating

    def _teammates(self, end, nearest):
        if not self.outlets:
            return 0., 0
        own_half = scale(end.x, self.back, self.back + 1.)
        clipped = self.clipped
        total = strongest = 0.
        target = 0
        for outlet in self.outlets:
            pos, wanted = outlet.position, outlet.wanted
            if not wanted and (pos.x < self.back or end.x < clipped.x
                               or abs(angle(bearing(pos, end) - outlet.direction)) > 90. * degree):
                continue
            lead_distance = distance(outlet.lead, end)
            if lead_distance > 3.000001:  # upper bound for every outlet's reach
                continue
            diff = abs(angle(bearing(outlet.lead, end) - outlet.approach)) / degree
            ratio = .5 + .5 * scale(diff, 45., 135.) if diff > 45. else diff / 90.
            reach = 3. - 2. * ratio
            if wanted:
                reach = reach * ratio + 3. * (1. - ratio)
            rating = -max(0., (reach - lead_distance) * ((2. if wanted else .6) / 3.)) * own_half
            if rating >= 0.:
                continue
            half = -.5 * scale(-rating, 0., .05)
            if end.x <= 0.:
                x = scale(-end.x, 0., .75)
                half *= scale(pos.x - clipped.x, 0., .75) * x + (1. - x)
            rating += outlet.separation * half
            rating *= scale(distance(clipped, end) - distance(pos, end), .5, 2.)
            if not wanted:
                rating *= min(1., nearest)
            if end.x > clipped.x - .3:
                rating *= scale(end.x - clipped.x, 0., .3)
            total += rating
            if rating < strongest:
                strongest, target = rating, outlet.player
        return total, target

    def rate(self, end, cutoff=math.inf):
        value = self._border_and_goal(end)
        if end.x >= self.field.x and abs(end.y) < self.half:
            return DuelEndpointRating(value)
        turn = abs(angle(bearing(self.ball, end) - self.goal_heading)) / degree
        length = distance(self.ball, end)
        near = .5 * scale(abs(length - clamp(length, 2.5, 3.5)), 0., .5) - .25
        progress = near + (.25 - near) * scale(turn, 100., 110.)
        # Without a receiving outlet, every remaining potential is
        # nonnegative. A losing endpoint cannot recover through repulsion.
        if not self.outlets and value + progress >= cutoff:
            return None
        closest = distance(end, self.robot)
        for outlet in self.outlets:
            d = distance(end, outlet.position)
            if d < closest:
                closest = d
        repel_range = .125 + 1.375 * (1. - scale(distance(end, self.goal), 0., 2.))
        nearest = math.inf
        for pos in self.obstacles:
            d = distance(pos, end)
            if d < nearest:
                nearest = d
            if d <= closest:
                value += self._repel(end, pos, d, closest, repel_range)
        left, right = self.posts
        value += (self._repel(end, left, distance(left, end), closest, repel_range, True)
                  + self._repel(end, right, distance(right, end), closest, repel_range, True))
        if not self.outlets:
            return DuelEndpointRating(value + progress)
        support, target = self._teammates(end, nearest)
        value += support + (min(0., progress) if support < 0. else progress)
        return DuelEndpointRating(value, target)
