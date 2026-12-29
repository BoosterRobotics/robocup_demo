"""K1 movement gates. Use consumed exposures, never poll or callback frequency."""

from dataclasses import dataclass

ODOM_MAX_AGE = .12
IMAGE_LIMIT = .22
IMAGE_TIMEOUT = .50


@dataclass(frozen=True, slots=True)
class Health:
    reason: str = "ok"
    hold: bool = False

    @property
    def limited(self):
        return not self.hold and self.reason != "ok"


def assess(ctx, stamp, odom_stamp):
    if not ctx.get("reference.active", True) or not -1e-6 <= ctx.now - odom_stamp <= ODOM_MAX_AGE:
        return Health("odometry", True)
    quality = ctx.get("localization.quality", "normal")
    if quality not in ("good", "normal", "seed", "placement"):
        return Health(quality, True)
    if not stamp or not 0. <= ctx.now - stamp <= IMAGE_TIMEOUT:
        return Health("camera", True)
    if ctx.now - stamp > IMAGE_LIMIT:
        return Health("image_late")
    if quality == "seed":
        return Health("seed")
    return Health()


class HealthObserver:
    def __init__(self):
        self.remaining = 0
        self.last = 0.

    def register_context(self, context):
        context.register("perception.health")

    def update(self, ctx):
        stamp = ctx.get("reference.aligned_stamp", 0.)
        health = assess(ctx, stamp, ctx.get("reference.odom_stamp", 0.))
        if health.hold:
            self.remaining = 3
            self.last = stamp
        elif self.remaining:
            if ctx.now - stamp > IMAGE_LIMIT or stamp < self.last:
                self.remaining = 3
            elif stamp > self.last:
                self.remaining -= 1
            self.last = stamp
            if self.remaining:
                health = Health("recovering", True)
        ctx.set("perception.health", health)
        if health.hold:
            ctx.ball.is_known = ctx.ball.is_currently_detected = False
        if health.hold or health.limited:
            ctx.ball.reference_usable = False
            ctx.set("reference.flight_sample", None)
            ctx.set("reference.odom_ball", None)
