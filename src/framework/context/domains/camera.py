"""Camera parameters available through Context."""

from dataclasses import dataclass
import math


@dataclass
class CameraParams:
    """Head tracking and projection share intrinsics from CameraInfo.K. Use rad_per_pixel for approximate
    aiming and field of view for visibility checks.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    rad_per_pixel_x: float
    rad_per_pixel_y: float
    fov_x: float   # Horizontal field of view in radians: 2*atan(w/(2*fx))
    fov_y: float   # Vertical field of view in radians: 2*atan(h/(2*fy))

    @property
    def horizontal_half_view(self) -> float | None:
        """Smaller field angle from the optical axis to either image edge."""
        if (not math.isfinite(self.fx) or self.fx <= 0.
                or not (0. < self.cx < self.width)):
            return None
        return math.atan2(min(self.cx, self.width - self.cx), self.fx)
