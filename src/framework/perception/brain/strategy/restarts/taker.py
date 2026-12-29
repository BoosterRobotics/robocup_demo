"""Evaluate, stage and commit the elected taker’s kick. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

import math

from ...... import param
from .. import state
from ..search_cache import coordinates
from ..pass_protocol import ack_reason, next_token
from .._runtime import clamp, copy_value, divide
from ..robocup_common import ball_speed
from ..utils import pass_plan, team_play
from ..utils import set_play as rules
from ..utils.play_ball import clearance as clearance_rules
from ..utils.play_ball import dribble, geometry, passing, types
from ..utils.play_ball import shot as shooting
from . import staging as approach
from .lineup import Layout
from .model import RestartFrame, xy
from .scene import Scene, inspect_lane

ADJUSTMENT_SECONDS = 7.0


class KickPlanner:
    """A single tick's geometry, candidate actions and final lane check."""

    def __init__(self, frame: RestartFrame, layout: Layout, scene: Scene):
        self.frame = frame
        self.layout = layout
        self.scene = scene
        session = frame.session
        self.release_allowed = self._release_allowed(frame)
        self.shot_blockers = scene.obstacles + scene.teammate_poses
        self.allow_direct = rules.directAllowed(frame.kind)
        self.direct_threshold = 0.2 if frame.goal_kick or frame.kind == rules.Kind_direct else 0.5
        self.can_pass = session.config.enableCom and session.config.kickSpeedSupported
        preference = (param.STUDIO_PREFER_SET_PLAY_PASS if session.config.studioTactics
                      else session.config.preferSetPlayPass)
        self.prefer_pass = preference and self.can_pass
        # On grass the forecast wall is a reserved lane, not a measured
        # defender who can also sprint to every target before the ball rolls
        # there. Keep every observed rival in the race, including at commit.
        self.delivery_rivals = scene.obstacles
        self.delivery_bodies = [types.Obstacle(m.position, 0.34, 0.0, m.id_) for m in scene.mates]
        if session.config.k1Tactics:
            self.delivery_rivals = scene.racing_rivals
            self.delivery_bodies.extend(scene.static_bodies)
            if scene.wall is not None:
                self.delivery_bodies.append(types.Obstacle(scene.wall, 1.20))

    @staticmethod
    def _release_allowed(frame: RestartFrame) -> bool:
        session = frame.session
        # B-Human reserves seven seconds to adjust and kick. If real robot
        # avoidance prevents reaching the stand pose, transfer to the kick's
        # own approach before spending the entire restart on the same waypoint.
        # For a goal kick the ordinary 10% waiting budget made the keeper
        # clear instantly with up to 70 s left, before an outlet could reply.
        half_time_waiting_factor = 1.0 if frame.goal_kick else 0.1
        return bool(
            session.restart_.secondsRemaining > 0
            and session.restart_.secondsRemaining <= ADJUSTMENT_SECONDS
            or (
                session.data.teamSecondsRemaining > 0
                and session.data.teamSecondsRemaining * half_time_waiting_factor <= ADJUSTMENT_SECONDS
            )
        )

    def evaluate_shot(self):
        frame = self.frame
        session = frame.session
        scene = self.scene
        if not self.allow_direct:
            return types.Kick(), 0.0
        shot = shooting.shot(
            session.restart_.anchor,
            scene.pass_field,
            [types.Obstacle(p) for p in self.shot_blockers],
            not session.restart_.direct or session.restart_.strong,
            session.restart_.target if session.restart_.direct else None,
            restart=True,
            max_range=session.shot_range,
        )
        if shot.rating <= 0.0:
            return shot, 0.0
        rating = shooting.goalRating(session.restart_.anchor, scene.pass_field, self.shot_blockers, False)
        return shot, rating

    def receiver_ready(self, id_, token):
        frame = self.frame
        session = frame.session
        if id_ <= 0 or not token:
            return False
        return (frame.same_restart(session.data.tmStatus[id_ - 1])
                and not ack_reason(session, id_, token, session.policy.receiver_age))

    def clear_kick(self, origin):
        frame = self.frame
        session = frame.session
        scene = self.scene
        layout = self.layout
        if frame.kind == rules.Kind_throwIn and origin.x > frame.pitch.x - 1.5:
            return clearance_rules.attackingCornerOutlet(
                origin,
                scene.pass_field,
                scene.mates,
                scene.obstacles,
                session.passRolloutDeceleration_,
                scene.exit_challengers,
            )
        # A free kick without a receiver needs a reachable endpoint. Deep
        # clearance accounts for the carpet and touchline overrun; ordinary
        # ClearBall can rate a point 8 m away yet stop short at the wall.
        if (
            frame.goal_kick
            or (frame.kind == rules.Kind_throwIn and origin.x < 0.0)
            or (frame.kind == rules.Kind_indirect and origin.x < -frame.pitch.penX)
        ):
            return clearance_rules.deepRestartClear(
                origin,
                scene.pass_field,
                scene.mates,
                scene.obstacles,
                session.passRolloutDeceleration_,
                scene.exit_challengers,
                goalKick=frame.goal_kick,
            )

        def unaddressed(target):
            length = team_play.distance(origin, target) * session.passRolloutDeceleration_
            return types.Kick(target, length / ball_speed.nativeBallDeceleration)

        if frame.corner:
            end = rules.passOutlet(
                origin,
                team_play.Point(
                    frame.pitch.penX - 0.9,
                    math.copysign(frame.pitch.penY - 0.5, origin.y),
                ),
                layout.max_travel,
                frame.pitch,
                False,
            )
            inward = passing.evaluate(origin, end, 0, scene.pass_field, scene.mates, scene.obstacles, True)
            if inward.free:
                return unaddressed(inward.target)
        clearance = clearance_rules.clear(
            origin, scene.pass_field, scene.mates, scene.obstacles, float("nan"), session.passRolloutDeceleration_
        )
        # PassToTeammate::abort chooses ClearBall, then DribbleToGoal
        # whenever ClearTarget cannot find a legal lane.
        return unaddressed(
            clearance.target
            if clearance.rating > 0.0
            else dribble.dribbleTarget(origin, scene.pass_field, scene.obstacles)
        )

    def _select(self, keep_offer: bool) -> None:
        frame = self.frame
        session = frame.session
        scene = self.scene
        layout = self.layout
        session.restart_.planAt = frame.now
        previous = session.restart_.receiver
        previous_target = copy_value(session.restart_.target)
        previous_length = session.restart_.passLength
        previous_ready = bool(self.receiver_ready(previous, session.restart_.token))
        # Allow the first offer to make a radio round trip. This is a
        # planning preference only: it is never a substitute for an ACK.
        awaiting = (
            previous
            and session.restart_.token
            and session.config.coordinateClaims
            and self.prefer_pass
            and not self.release_allowed
            and 0.0 <= frame.now - session.restart_.planChangedAt < session.policy.receiver_age
            and session.peer_quality(previous - 1).receiver
        )
        stable = previous_ready or awaiting
        session.restart_.receiver = 0
        shot, shot_rating = self.evaluate_shot()
        immediate_shot = shot_rating > self.direct_threshold
        change_penalty = 0.8 - 0.7 * clamp(divide(session.data.ball.range_ - 0.2, 0.1), 0.0, 1.0)
        shot_floor = (shot_rating if self.allow_direct else 0.01) - (change_penalty if previous else 0.0)
        # PlayBall::findPassTarget compares against both the current best
        # action and twice the original shot score. Pass-first ranks only
        # physically valid deliveries, even with an open shot.
        best = -math.inf if self.prefer_pass else max(shot_floor, 2.0 * shot_floor)
        keeper_outlet = frame.goal_kick and self.prefer_pass
        decay = session.passRolloutDeceleration_
        session.restart_.passRating = 0.0
        if self.can_pass and (self.prefer_pass or not immediate_shot):
            min_length = 3.0
            if self.prefer_pass:
                min_length = 1.25 if frame.goal_kick else 1.0
            # Evaluate an acknowledged endpoint first. A still safe, settled
            # route should not move the receiver on every 350 ms replan.
            candidates = sorted(scene.mates, key=lambda m: m.id_ != previous) if stable else scene.mates
            for p in candidates:
                if p.keeper or not p.available:
                    continue
                length = team_play.distance(session.restart_.anchor, p.position)
                margin = 0.3 if p.id_ == previous else 0.0
                if length < min_length - margin or length > min(20.0 + margin, layout.max_travel + 1.65):
                    continue
                old = previous_target if p.id_ == previous else None
                old_speed = (
                    ball_speed.nativeSpeedForLength(previous_length) if old and not keep_offer else 0.0
                )
                keep = copy_value(
                    passing.passDelivery(
                        session.restart_.anchor,
                        old,
                        p.position,
                        scene.pass_field,
                        self.delivery_rivals,
                        decay,
                        False,
                        frame.goal_kick,
                        True,
                        self.delivery_bodies,
                        p.id_,
                        old_speed,
                        restart=True,
                        cushion=session.config.cushionPasses,
                        studioScale=session.config.studioCushionScale,
                    )
                    if old
                    else passing.PassDelivery()
                )
                delivery = copy_value(
                    keep
                    if stable and keep.valid()
                    else passing.searchDelivery(
                        session.restart_.anchor,
                        p,
                        scene.pass_field,
                        scene.mates,
                        self.delivery_rivals,
                        self.delivery_bodies,
                        decay,
                        False,
                        frame.goal_kick,
                        old,
                        old_speed,
                        True,
                        cushion=session.config.cushionPasses,
                        studioScale=session.config.studioCushionScale,
                    )
                )
                if not delivery.valid():
                    continue
                evaluation = passing.passRating(
                    session.restart_.anchor, delivery.target, scene.pass_field, scene.obstacles
                )
                tactical = (
                    0.15
                    + 0.25 * evaluation
                    + 0.60 * passing.goalKickValue(session.restart_.anchor, delivery, scene.pass_field)
                    if keeper_outlet
                    else evaluation
                    * shooting.goalRating(p.position, scene.pass_field, scene.obstacles, True)
                    * shooting.opponentRating(p.position, scene.pass_field)
                )
                score = tactical * delivery.race - (
                    change_penalty if not keeper_outlet and previous and (p.id_ != previous) else 0.0
                )
                rank = score + (
                    (0.15 if previous_ready and keep.valid() else 0.08)
                    if keeper_outlet and p.id_ == previous
                    else 0.0
                )
                if rank > best:
                    best = rank
                    session.restart_.receiver = p.id_
                    session.restart_.target = copy_value(delivery.target)
                    session.restart_.passRating = evaluation * delivery.race
                    session.restart_.passLength = delivery.length
                    if (
                        self.prefer_pass
                        and stable
                        and keep.valid()
                        and delivery.race >= (0.80 if awaiting and approach.sideline(frame) else 0.95)
                        and (awaiting or team_play.distance(p.position, delivery.target) <= 0.45)
                    ):
                        break
        session.restart_.direct = not session.restart_.receiver and (
            immediate_shot or (self.allow_direct and shot_floor >= 0.3)
        )
        session.restart_.strong = bool(session.restart_.direct and shot.strong)
        if session.restart_.direct:
            session.restart_.target = copy_value(shot.target)
        if session.restart_.receiver:
            if not session.restart_.offerSince:
                session.restart_.offerSince = frame.now
            if (
                session.restart_.receiver != previous
                or not session.restart_.token
                or team_play.distance(previous_target, session.restart_.target) > 0.28
            ):
                session.restart_.token = next_token(session)
                session.restart_.planChangedAt = frame.now
            session.data.teamIntent.offerTo = session.restart_.receiver
            session.data.teamIntent.token = session.restart_.token
            session.data.teamIntent.targetX = team_play.coordinate(session.restart_.target.x)
            session.data.teamIntent.targetY = team_play.coordinate(session.restart_.target.y)
            session.restart_.target = team_play.target(session.data.teamIntent)
        else:
            session.data.teamIntent.token = 0
            session.restart_.token = session.data.teamIntent.token
            session.data.teamIntent.offerTo = 0
            if not session.restart_.direct:
                session.restart_.target = self.clear_kick(session.restart_.anchor).target
        session.restart_.kickHeading = geometry.bearing(session.restart_.anchor, session.restart_.target)

    def _commit(self, ready: bool, *, fallback=False) -> bool:
        frame = self.frame
        session = frame.session
        scene = self.scene
        session.restart_.approachOdom = session.restart_.approachOdomKey = None
        # The normal wait gives the receiver time to adopt the endpoint.
        # A lost ACK can be tolerated for a settled, current radio pose;
        # a last-moment/stale plan must never be kicked as an announced pass.
        planned_receiver = session.restart_.receiver
        if planned_receiver and (not ready):
            report = session.data.tmStatus[planned_receiver - 1]
            age = session.teamReportAge(report)
            position = session.world.receiver(planned_receiver) or report.trackedPosition
            error = team_play.angle(geometry.bearing(position, frame.ball) - report.robotPoseToField.theta)
            settled = (
                pass_plan.settledReceiver(frame.ball, session.restart_.target, position, error)
                if session.config.k1Tactics
                else team_play.distance(position, session.restart_.target) <= 0.7 and abs(error) <= 0.8
            )
            if frame.now - session.restart_.planChangedAt < 0.65 or age < 0.0 or age > 1.6 or not settled:
                session.restart_.receiver = 0
                session.data.teamIntent.offerTo = 0
                session.data.teamIntent.token = session.data.teamIntent.offerTo
                session.restart_.token = session.data.teamIntent.token
        # A radio acknowledgement confirms the intended receiver, not an open
        # passing lane. Check the final wire target on this tick for every
        # addressed restart, before handing it to VisualKick.
        if session.restart_.receiver:
            mate = next((m for m in scene.mates if m.id_ == session.restart_.receiver and m.available), None)
            delivery = copy_value(
                passing.PassDelivery()
                if mate is None
                else passing.passDelivery(
                    frame.ball,
                    session.restart_.target,
                    mate.position,
                    scene.pass_field,
                    self.delivery_rivals,
                    session.passRolloutDeceleration_,
                    False,
                    frame.goal_kick,
                    True,
                    self.delivery_bodies,
                    session.restart_.receiver,
                    ball_speed.nativeSpeedForLength(session.restart_.passLength),
                    restart=True,
                    attackingRestartTransfer=session.config.attackingRestartTransfer if ready else None,
                )
            )
            if delivery.valid():
                session.restart_.passLength = delivery.length
            else:
                session.restart_.receiver = 0
                session.data.teamIntent.offerTo = 0
                session.data.teamIntent.token = session.data.teamIntent.offerTo
                session.restart_.token = session.data.teamIntent.token
                if not self.release_allowed and session.restart_.secondsRemaining > ADJUSTMENT_SECONDS:
                    # A new observation invalidated a previously advertised route.
                    # Withdraw the offer first so the next tick can ask a different
                    # receiver instead of kicking before they can switch jobs.
                    session.data.restartKick = False
                    session.restart_.restartGate = "lane_changed"
                    session.restart_.planAt = session.restart_.offerSince = 0.0
                    if fallback:
                        session.restart_.planAt = frame.now
                        session.restart_.direct = session.restart_.strong = False
                    return False
        if planned_receiver and not session.restart_.receiver:
            # A withdrawn offer must never turn into a kick at the old
            # receiver. Recheck the goal against this frame's blockers.
            shot, shot_rating = self.evaluate_shot()
            if shot_rating > self.direct_threshold or shot_rating >= 0.3:
                session.restart_.direct = True
                session.restart_.strong = shot.strong
                session.restart_.target = shot.target
        if not session.restart_.receiver and not session.restart_.direct:
            # With only one other robot, its radio can expire before the
            # normal four-second fallback. Use the same checked kick-in
            # lanes; do not convert a short dribble target into a pass.
            if (session.config.k1Tactics and frame.kind == rules.Kind_throwIn
                    and 0. < frame.ball.x < frame.pitch.x - 1.5):
                fallback = True
            checked_sideline = session.config.k1Tactics and approach.sideline(frame)
            if checked_sideline and scene.racing_rivals:
                fallback = True
            goal_outlet = frame.goal_kick and session.config.k1Tactics
            if goal_outlet:
                clearance = approach.goal_outlet(frame, scene)
            else:
                clearance = approach.outlet(frame, scene) if fallback else self.clear_kick(frame.ball)
            if clearance is None:
                session.restart_.restartGate = "no_safe_outlet"
                session.data.restartKick = False
                return False
            # All K1 goal clearances need the same per-tick lane checks as
            # recovery outlets. They have no pass token for the radio guard.
            session.restart_.shortOutlet = fallback or goal_outlet or checked_sideline
            session.restart_.target, session.restart_.passLength = clearance.target, clearance.length
            if session.restart_.shortOutlet and approach.cutoff(
                frame.ball, geometry.bearing(frame.ball, clearance.target),
                team_play.distance(frame.ball, clearance.target),
                ball_speed.nativeSpeedForLength(clearance.length), session.passRolloutDeceleration_,
                session.world.groups.nearby_rivals, goal_kick=goal_outlet,
            ):
                # Every open lane was contested at selection time.
                # Repeating that same search would only delay the release.
                session.restart_.outlet_reconsidered = True
        elif session.restart_.direct:
            session.restart_.passLength = ball_speed.maximum
        # The placement anchor is shared with receivers. It can predate
        # several changes of outlet and is not a measurement at kick time.
        plan = session.restart_
        if frame.goal_kick and session.config.k1Tactics:
            plan.kickOrigin = (frame.ball.x, frame.ball.y)
            plan.departureSample = -1.
            sample = session.flightSample_
            if (session.odomKey_ is not None and session.odomBall_ is not None
                    and sample and 0. <= frame.now - sample.stamp <= .23):
                plan.approachOdom, plan.approachOdomKey = session.odomBall_, session.odomKey_
        session.restart_.readySince = frame.now
        session.restart_.requestedAfter = max(1, state.Stamp(session.nowSeconds).nanoseconds())
        session.restart_.kickHeading = geometry.bearing(frame.ball, session.restart_.target)
        session.data.teamCoordination.restartCommitted = True
        return True

    def update(self, keep_offer: bool) -> None:
        frame = self.frame
        session = frame.session
        scene = self.scene
        plan = session.restart_
        plan.restartGate = ""
        if approach.recovery(frame):
            return
        retry = plan.withdrawnAt >= 0.
        if retry:
            # The original recipient and ray lost authorization. Keep the
            # same taker, but only use a newly checked unaddressed outlet.
            plan.planAt = 0.
            plan.restartGate = "new_outlet"
        deadline = approach.near_wait(frame)
        if deadline and not retry:
            plan.restartGate = "near_deadline"
        staging_ball = copy_value(frame.ball if frame.near_placement else session.restart_.anchor)
        # PassToTeammate stages behind the ball facing upfield. Make the
        # waiting pose independent of selection so a new outlet cannot reset
        # a goalkeeper's route or waiting timer halfway through the approach.
        # In the attacking half the outlet can be behind us along the line.
        # Stage facing infield so that a wall there is not outside the camera
        # even when looking at the edge of the intended lane.
        if frame.kind == rules.Kind_throwIn and session.restart_.anchor.x > 0.0:
            waiting_heading = math.copysign(math.pi * 0.5, -staging_ball.y)
        else:
            waiting_heading = geometry.bearing(staging_ball, team_play.Point(frame.pitch.x, 0.0))
        waiting = rules.waitingPose(staging_ball, waiting_heading, frame.pitch)
        taker = xy(session.data.robotPoseToField)
        key = (coordinates((taker, waiting, staging_ball)), frame.pitch.x, frame.pitch.y,
               session.restart_.approachSide, coordinates(self.shot_blockers))
        staging, session.restart_.approachSide = session.searches.evaluate(
            session, "staging", key, rules.approachWaitingPose, taker, waiting, staging_ball,
            frame.pitch, session.restart_.approachSide, self.shot_blockers)

        ball_range = team_play.distance(taker, staging_ball)
        pose_error = team_play.distance(taker, waiting)
        if (
            not session.restart_.approachProgressAt
            or pose_error < session.restart_.approachProgressRange - 0.2
        ):
            session.restart_.approachProgressAt = frame.now
            session.restart_.approachProgressRange = pose_error
        error = abs(team_play.angle(waiting_heading - session.data.robotPoseToField.theta))
        waiting_pose_reached = bool(
            rules.waitingPoseReached(taker, waiting, staging_ball, error, session.restart_.stagedAt > 0.0)
        )
        session.data.restartLook = state.Pose2D(staging_ball.x, staging_ball.y, 0.0)
        if waiting_pose_reached and not plan.stagedAt:
            plan.stagedAt = frame.now
        elif not waiting_pose_reached:
            plan.stagedAt = 0.0
        elapsed = max(0.0, frame.now - session.restart_.unpaused)
        stalled = bool(
            frame.now - session.restart_.approachProgressAt > 3.2
            and (not waiting_pose_reached)
            and (ball_range < 2.15)
            and frame.near_placement
        )
        if retry:
            plan.direct = plan.strong = False
        elif not plan.planAt or frame.now - plan.planAt > session.policy.restart_replan:
            self._select(keep_offer)
        wait = frame.now - session.restart_.stagedAt if session.restart_.stagedAt > 0.0 else 0.0
        # GoToBallWaitAndKick waits 2 seconds once the position is reached.
        # The PassToTeammate minimum/maximum include those two seconds.
        ready = bool(self.receiver_ready(session.restart_.receiver, session.restart_.token))
        useful_pass = bool(
            session.restart_.receiver
            and ready
            and (wait >= (1.2 if frame.goal_kick and session.restart_.target.x >= -frame.pitch.penX else 2.7))
            and (session.restart_.passRating >= rules.waitRating(elapsed, session.restart_.secondsRemaining))
        )
        await_reply = bool(
            frame.kind == rules.Kind_throwIn
            and rules.kickInReplyWindow(
                session.data.teamSecondsRemaining,
                session.restart_.secondsRemaining,
                frame.now - session.restart_.offerSince,
                session.restart_.offerSince > 0.0 and session.restart_.receiver and session.restart_.token,
                ready,
                sinceChange=frame.now - session.restart_.planChangedAt,
                stagedWait=wait,
            )
        )
        throw_in = frame.kind == rules.Kind_throwIn
        inspect_lane(frame, staging_ball, pose_error, wait, scene)
        # The half-clock budget can expire with 70 s still to play. Keep
        # updating an addressed throw-in while approaching from the field,
        # then allow a camera update. A real deadline or blockage still wins.
        approaching_throw = bool(
            throw_in
            and session.restart_.offerSince > 0.0
            and wait < 0.40
            and not stalled
            and session.data.teamSecondsRemaining > ADJUSTMENT_SECONDS
            and session.restart_.secondsRemaining > ADJUSTMENT_SECONDS
        )
        stopped_waiting = bool(
            not await_reply
            and (
                wait >= 4.0
                or (self.release_allowed and not approaching_throw)
                or (
                    stalled
                    and (
                        session.restart_.direct
                        or ready
                        or frame.now - session.restart_.approachProgressAt > 6.0
                    )
                )
            )
        )
        can_start = bool(
            frame.placed_local
            and team_play.distance(frame.ball, session.restart_.anchor) < 0.58
            and session.bhumanBallUsable()
        )
        # Two robots may see the placement before receiving the first
        # post-STOP radio packet. A distant provisional taker keeps
        # approaching, but must remain eligible for a keeper handoff.
        if frame.goal_kick and session.config.k1Tactics and frame.player != frame.keeper:
            can_start = can_start and (ball_range <= 1.5 or stalled)
        session.data.restartKick = bool(
            can_start
            and (
                (plan.direct and waiting_pose_reached and (not self.prefer_pass or wait >= 2.0))
                or useful_pass
                or deadline
                or retry
                or stopped_waiting
                or (not plan.receiver and not scene.mates and wait >= 2.0)
            )
        )
        approach_heading = rules.stagingHeading(taker, staging, waiting, staging_ball, waiting_heading)
        session.data.restartTarget = state.Pose2D(staging.x, staging.y, approach_heading)
        session.data.restartMove = not session.data.restartKick and not plan.stagedAt
        session.data.restartStagingWaypoint = bool(rules.isStagingWaypoint(staging, waiting))

        if session.data.restartKick:
            fallback = retry or deadline or (approach.sideline(frame) and wait >= 4.0)
            if not self._commit(ready, fallback=fallback):
                return
            if retry:
                plan.withdrawnAt = -1.
                plan.withdrawalExecuted = False
        if not plan.restartGate:
            plan.restartGate = ("committed" if plan.readySince else "await_reply" if await_reply
                                else "waiting" if plan.stagedAt else "approach")
        session.data.restartDirect = session.restart_.direct
