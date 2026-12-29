"""Python ownership of the reference BallStateEstimator and FieldPoseTracker."""

import ctypes as C
from functools import lru_cache
import os
import math
from pathlib import Path
import warnings
import weakref

from .physics import ROLL_DECELERATION


@lru_cache(maxsize=1)
def library():
    override = os.environ.get("SOCCER_REFERENCE_PERCEPTION_LIBRARY")
    if override:
        path = Path(override)
    else:
        from ament_index_python.packages import get_package_prefix

        path = (
            Path(get_package_prefix("brain")) / "lib/libsoccer_reference_perception.so"
        )
    lib = C.CDLL(str(path))
    ptr = C.POINTER(C.c_double)
    signatures = {
        "ball_create": ([C.c_double], C.c_void_p),
        "ball_destroy": ([C.c_void_p], None),
        "ball_reset": ([C.c_void_p], None),
        "ball_observe": ([C.c_void_p, ptr, C.c_int, C.c_int], C.c_int),
        "ball_miss": ([C.c_void_p, C.c_double, ptr], None),
        "ball_miss_feet": ([C.c_void_p, C.c_double, ptr, ptr], None),
        "ball_estimate": ([C.c_void_p, C.c_double, ptr, ptr], None),
        "ball_reason": ([C.c_void_p], C.c_char_p),
        "field_create": ([], C.c_void_p),
        "field_destroy": ([C.c_void_p], None),
        "field_clear": ([C.c_void_p], None),
        "field_seed": ([C.c_void_p, ptr, ptr], None),
        "field_quality": ([C.c_void_p, ptr], C.c_int),
        "field_observe": (
            [
                C.c_void_p,
                ptr,
                ptr,
                C.c_int,
                ptr,
                C.c_int,
                ptr,
                C.c_int,
                ptr,
                C.c_int,
                C.c_double,
                C.c_double,
                ptr,
            ],
            C.c_int,
        ),
    }
    if hasattr(lib, "soccer_ball_contacts"):
        signatures["ball_contacts"] = ([C.c_void_p], C.c_uint64)
    if hasattr(lib, "soccer_field_observe_at"):
        signatures["field_observe_at"] = (signatures["field_observe"][0] + [C.c_double], C.c_int)
    for name, (args, result) in signatures.items():
        function = getattr(lib, "soccer_" + name)
        function.argtypes, function.restype = args, result
    return lib


def array(values):
    return (C.c_double * len(values))(*values)


def checked(values, length):
    values = tuple(values)
    if len(values) != length or not all(math.isfinite(v) for v in values):
        raise ValueError(f"Expected {length} finite reference filter values")
    return values


class BallFilter:
    def __init__(self, friction=-ROLL_DECELERATION):
        self.lib = library()
        self.handle = self.lib.soccer_ball_create(friction)
        if not self.handle:
            raise ValueError("Invalid reference ball tracking parameters")
        weakref.finalize(self, self.lib.soccer_ball_destroy, self.handle)

    def reset(self):
        self.lib.soccer_ball_reset(self.handle)

    def observe(
        self,
        position,
        covariance,
        stamp,
        odom,
        *,
        feet=None,
        guessed=False,
        kicking=False,
    ):
        position, covariance, odom = (
            checked(position, 2),
            checked(covariance, 4),
            checked(odom, 3),
        )
        checked((stamp,), 1)
        foot = (
            (stamp, *checked(feet, 4))
            if feet is not None
            else (0.0, 0.0, 0.0, 0.0, 0.0)
        )
        values = array((*position, *covariance, stamp, *odom, *foot))
        return bool(self.lib.soccer_ball_observe(self.handle, values, guessed, kicking))

    def miss(self, stamp, odom, *, feet=None):
        checked((stamp,), 1)
        self.lib.soccer_ball_miss_feet(
            self.handle,
            stamp,
            array(checked(odom, 3)),
            array(checked(feet, 4)) if feet is not None else None,
        )

    def contacts(self):
        # Older binaries still provide all 12 state values.
        read = getattr(self.lib, "soccer_ball_contacts", None)
        return read(self.handle) if read else 0

    def estimate(self, now, odom):
        out = array([0.0] * 12)
        checked((now,), 1)
        self.lib.soccer_ball_estimate(self.handle, now, array(checked(odom, 3)), out)
        return dict(
            valid=bool(out[0]),
            rolling=bool(out[1]),
            position=tuple(out[2:4]),
            velocity=tuple(out[4:6]),
            covariance=tuple(out[6:10]),
            stamp=out[10],
            seen=out[11],
            reason=self.lib.soccer_ball_reason(self.handle).decode(),
        )


class FieldFilter:
    def __init__(self):
        self.lib = library()
        self._observe_at = getattr(self.lib, "soccer_field_observe_at", None)
        if self._observe_at is None:
            warnings.warn("Rebuild brain to enable exposure-based localization checks", RuntimeWarning)
        self.handle = self.lib.soccer_field_create()
        if not self.handle:
            raise MemoryError("Could not create reference field tracker")
        weakref.finalize(self, self.lib.soccer_field_destroy, self.handle)

    def clear(self):
        self.lib.soccer_field_clear(self.handle)

    def seed(self, field, odom):
        self.lib.soccer_field_seed(
            self.handle, array(checked(field, 3)), array(checked(odom, 3))
        )

    def quality(self):
        covariance = (C.c_double * 9)()
        result = self.lib.soccer_field_quality(self.handle, covariance)
        return (tuple(covariance), result == 2) if result else (None, False)

    def observe(
        self, odom, lines, marks, map_lines, map_marks, half_length, half_width, *, exposure=None
    ):
        def flat(rows, width):
            return array(tuple(v for row in rows for v in checked(row, width)))

        checked((half_length, half_width), 2)
        out = array([0.0] * 3)
        args = (
            self.handle,
            array(checked(odom, 3)),
            flat(lines, 4),
            len(lines),
            flat(marks, 3),
            len(marks),
            flat(map_lines, 4),
            len(map_lines),
            flat(map_marks, 3),
            len(map_marks),
            half_length,
            half_width,
            out,
        )
        if exposure is not None and self._observe_at is not None:
            if not math.isfinite(exposure) or exposure <= 0.:
                raise ValueError("Invalid field exposure timestamp")
            accepted = self._observe_at(*args, exposure)
        else:
            accepted = self.lib.soccer_field_observe(*args)
        return accepted, tuple(out)
