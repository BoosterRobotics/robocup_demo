"""Prefer valid official referee data over Agent commands."""


import time
from dataclasses import replace

from .link import controller_status


class RefereeObserver:
    def __init__(self, *, native=False):
        self.native = native

    def register_context(self, context) -> None:
        context.register("game")
        context.register("referee.link")

    def update(self, ctx) -> None:
        controller = ctx.get("referee.game_controller")
        agent = ctx.get("referee.agent_game")
        if controller is not None:
            if ctx.get("studio.simulation") and controller.arrival_ns > round(ctx.now * 1e9):
                # Never carry PLAY permission from a later time across a scene reset.
                ctx.game = None
                return
            ctx.game = controller
            if self.native:
                status = controller_status(controller, time.monotonic_ns())
                ctx.set("referee.link", status)
                if status in ("offline", "resync"):
                    ctx.game = replace(controller, stopped=True)
        elif agent is not None:
            ctx.game = agent
