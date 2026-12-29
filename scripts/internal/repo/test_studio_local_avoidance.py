"""Close-range Studio duel tangents and their motion guards."""

import math
import unittest
from dataclasses import replace

from src.framework.perception.brain.strategy.state import Pitch, Pose2D
from src.framework.perception.brain.strategy.utils import visual_avoidance as avoidance
from src.framework.perception.brain.strategy.utils.team_play import Point


class StudioLocalAvoidanceTest(unittest.TestCase):
    rival = avoidance.Obstacle(Point(.75, .03), .27, .18, roughSetup=True)
    ball = Point(1.18, 0.)
    pitch = Pitch(length=14., width=9.)

    def plan(self, *bodies, previous=0, stalled=False, kick=0., pose=None, ball=None):
        ball = ball or self.ball
        memory = avoidance.KickApproach(side=previous)
        side = avoidance.walkingKickApproachSide(
            bodies, ball, kick, False, memory=memory, simulation=True, studioDuel=True,
        )
        return avoidance.race_tangent(
            bodies, ball, side, previous, studio=True, kick_direction=kick,
            pose=pose or Pose2D(), pitch=self.pitch, stalled=stalled,
        )

    def test_nearest_edge_is_measured_from_the_kick_pose(self):
        side, route = self.plan(self.rival)
        self.assertEqual((side, route.kind), (-1, "upright"))
        angle = math.atan2(route.waypoint_y, route.waypoint_x)
        x, y = self.rival.center.x, self.rival.center.y
        self.assertAlmostEqual(angle, math.atan2(y, x) - math.asin(.46 / math.hypot(x, y)))
        self.assertGreaterEqual(avoidance.clearance([self.rival], angle), .95)
        # A shot to the right moves the waiting pose to the left of this rival.
        self.assertEqual(self.plan(self.rival, kick=-.5)[0], 1)

    def test_no_progress_releases_the_previous_side(self):
        held, left = self.plan(self.rival, previous=1)
        new, right = self.plan(self.rival, previous=1, stalled=True)
        self.assertEqual((held, new), (1, -1))
        self.assertGreater(left.waypoint_y, 0.)
        self.assertLess(right.waypoint_y, 0.)

    def test_unrelated_teammate_still_guards_the_chosen_edge(self):
        mate = avoidance.Obstacle(Point(.76, -1.5), .27, .18, teammate=True)
        side, route = self.plan(self.rival, mate)
        self.assertEqual(side, -1)
        self.assertEqual(route.guards, ((.76, -1.5, .45),))
        mate = replace(mate, center=Point(.76, -.6))
        for bodies in ((mate, self.rival), (self.rival, mate)):
            # The right edge is now obstructed. Memory must not override it.
            side, route = self.plan(*bodies, previous=-1)
            self.assertEqual(side, 1)
            angle = math.atan2(route.waypoint_y, route.waypoint_x)
            self.assertGreaterEqual(avoidance.clearance(bodies, angle), .95)
            for body in bodies:
                vx = route.speed_limit * math.cos(angle)
                vy = route.speed_limit * math.sin(angle)
                self.assertTrue(math.isinf(avoidance.collision_time(body, vx, vy)))

    def test_no_shortcut_around_hard_moving_or_unverified_blockers(self):
        for change in (dict(fallen=True), dict(fixed=True), dict(virtual=True), dict(vx=.3),
                       dict(teammate=True), dict(anonymous=True), dict(roughSetup=False)):
            with self.subTest(change=change):
                self.assertIsNone(self.plan(replace(self.rival, **change), stalled=True)[1])
        self.assertIsNone(self.plan(*([self.rival] * 10))[1])
        self.assertEqual(self.plan(replace(self.rival, center=Point(1.35, 0.))), (0, None))

    def test_both_waypoints_must_fit_on_the_field(self):
        side, route = self.plan(self.rival, previous=1, pose=Pose2D(y=4.))
        self.assertEqual(side, -1)
        self.assertLess(route.waypoint_y, 0.)
        self.assertEqual(self.plan(self.rival, pose=Pose2D(x=6.6)), (2, None))
        # At a 90 degree rotation the same restriction is on the touchline.
        self.assertEqual(self.plan(self.rival, pose=Pose2D(y=4.1, theta=math.pi / 2)), (2, None))

    def test_default_tangent_and_final_contact_keep_their_limits(self):
        _, route = avoidance.race_tangent([self.rival], self.ball, -1, 0)
        self.assertAlmostEqual(math.atan2(route.waypoint_y, route.waypoint_x), -.95)
        close = avoidance.Obstacle(Point(.45, .25), .18, .18, roughSetup=True)
        ball = Point(.78, 0.)
        self.assertIsNone(avoidance.race_tangent([close], ball, -1, 0)[1])
        self.assertIsNotNone(self.plan(close, ball=ball, kick=-1.)[1])
        self.assertIsNone(self.plan(close, ball=Point(.72, 0.), kick=-1.)[1])

    def test_recorded_fallen_detours_limit_side_travel_and_increase_clearance(self):
        # Blue 1 at 07:39–07:42 in the rendered 2026-12-29 14:40 match.
        for ball, center in ((Point(.2825, .2772), Point(.3476, -.1497)),
                             (Point(.5050, .0619), Point(.2031, -.5558)),
                             (Point(.4389, -.2491), Point(-.0740, -.7103))):
            fallen = avoidance.Obstacle(center, .46, .39, fallen=True)
            original = avoidance.constrain_approach([fallen], ball, 1)[1]
            self.assertGreater(math.hypot(original.waypoint_x, original.waypoint_y), .68)
            side, route = avoidance.constrain_approach(
                [fallen], ball, 1, studio=True, pose=Pose2D(), pitch=self.pitch,
            )
            self.assertEqual((side, route.kind, route.speed_limit), (1, "fallen", .22))
            self.assertAlmostEqual(route.radius, .85)
            self.assertAlmostEqual(math.hypot(route.waypoint_x, route.waypoint_y), .18)
            distance = math.hypot(ball.x, ball.y)
            ux, uy = ball.x / distance, ball.y / distance
            vx, vy = 1.45 * route.waypoint_x, 1.45 * route.waypoint_y
            trim = max(0., vx * ux + vy * uy - 1.25 * (distance - .50))
            for x, y in ((vx, vy), (vx - trim * ux, vy - trim * uy)):
                self.assertLess(x * center.x + y * center.y, 0.)
                self.assertTrue(math.isinf(avoidance.collision_time(fallen, x, y)))

    def test_fallen_escape_does_not_reopen_a_blocked_side(self):
        ball = Point(.45, 0.)
        fallen = avoidance.Obstacle(Point(.20, -.50), .46, .39, fallen=True)
        other = avoidance.Obstacle(Point(.15, .36), .27, .18, teammate=True)
        for side in (1, 2):
            sign, route = avoidance.constrain_approach(
                [fallen, other], ball, side, studio=True, pose=Pose2D(), pitch=self.pitch,
            )
            self.assertEqual((sign, route.kind, route.speed_limit), (2, "fallen", 0.))
        post = replace(fallen, fixed=True, fallen=False)
        self.assertEqual(avoidance.constrain_approach([post], ball, 1),
                         avoidance.constrain_approach([post], ball, 1, studio=True,
                                                      pose=Pose2D(), pitch=self.pitch))


if __name__ == "__main__":
    unittest.main()
