"""K1 localization snapshot aligned to the same odometry as the ball filter."""

from dataclasses import dataclass, replace
import json
import math

from ...perception.brain.reference_perception.timeline import compose, relative


@dataclass(frozen=True, slots=True)
class PoseEstimate:
    stamp: float
    key: tuple[str, int]
    transform: tuple[float, float, float]
    quality: str
    covariance: tuple[float, ...] | None
    last_match: float | None
    ambiguous: bool = False


def parse_estimate(message):
    data = json.loads(message.data)
    pose, odom = data["pose"], data["odom"]
    cov = data["covariance"]
    if (len(pose) != 3 or len(odom) != 3 or not all(map(math.isfinite, (*pose, *odom)))
            or not isinstance(data["runtime_id"], str) or not data["runtime_id"]
            or type(data["generation"]) is not int or type(data["stamp_ns"]) is not int
            or data["stamp_ns"] <= 0 or data["quality"] not in ("seed", "normal", "good", "poor")
            or (cov is not None and (len(cov) != 9 or not all(map(math.isfinite, cov))
                                     or min(cov[0], cov[4], cov[8]) < 0.))
            or (data["quality"] in ("normal", "good") and (cov is None or data["last_match"] is None))
            or (data["last_match"] is not None and not math.isfinite(data["last_match"]))):
        raise ValueError("invalid pose estimate")
    transform = compose(pose, relative(odom, (0., 0., 0.)))
    return PoseEstimate(
        data["stamp_ns"] * 1e-9, (data["runtime_id"], data["generation"]), transform,
        data["quality"], tuple(cov) if cov is not None else None, data["last_match"],
        data.get("ambiguous") is True,
    )


class PoseAlignment:
    def __init__(self):
        self.previous = None
        self.jump_at = -math.inf

    def apply(self, ctx, key, odom, latest_time):
        estimate = ctx.get("localization.estimate")
        if estimate is None:
            return "missing"
        if estimate.key != key:
            return "origin"
        if not -.05 <= ctx.now - estimate.stamp <= .25 or abs(latest_time - estimate.stamp) > .25:
            return "stale"
        old = self.previous
        if old is not None and old.key == key:
            if estimate.stamp < old.stamp:
                return "reordered"
            # Compare both transforms at the same robot pose. A fast walk
            # or turn alone must not be mistaken for a localization jump.
            x, y, yaw = relative(compose(old.transform, odom), compose(estimate.transform, odom))
            if math.hypot(x, y) > .45 or abs(math.remainder(yaw, math.tau)) > .18:
                self.jump_at = ctx.now
        self.previous = estimate
        pose = compose(estimate.transform, odom)
        if ctx.self_pose is not None:
            ctx.self_pose.x, ctx.self_pose.y = pose[:2]
            ctx.self_pose.theta = math.remainder(pose[2], math.tau)
        if self.jump_at == ctx.now and ctx.match.localization_valid:
            ctx.set("match", replace(ctx.match, ball_replaced=True))
        if ctx.now - self.jump_at < .25:
            return "jump"
        return estimate.quality
