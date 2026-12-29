from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FieldDimensions:
    """Measure length perpendicular to the goal line and width parallel to it. Width can exceed length."""

    length: float
    width: float
    penalty_dist: float # Distance from the penalty mark to the goal line
    goal_width: float # Goal width
    circle_radius: float # Center-circle radius
    penalty_area_length: float
    penalty_area_width: float
    goal_area_length: float
    goal_area_width: float

    def to_list(self) -> list[float]:
        """Serialize dimensions in wire order for Float64MultiArray."""
        return [float(v) for v in (
            self.length, self.width, self.penalty_dist, self.goal_width,
            self.circle_radius, self.penalty_area_length, self.penalty_area_width,
            self.goal_area_length, self.goal_area_width,
        )]

    @staticmethod
    def from_list(data: list[float]) -> FieldDimensions:
        """Deserialize dimensions from a list in wire order."""
        return FieldDimensions(*data[:9])


FD_S_FIELD = FieldDimensions(
    length=9, width=6, penalty_dist=1.5, goal_width=2.6,
    circle_radius=0.75, penalty_area_length=2, penalty_area_width=5,
    goal_area_length=1, goal_area_width=3,
)

FD_M_FIELD = FieldDimensions(
    length=14, width=9, penalty_dist=2.1, goal_width=2.6,
    circle_radius=1.5, penalty_area_length=3, penalty_area_width=6,
    goal_area_length=1, goal_area_width=4,
)

FD_L_FIELD = FieldDimensions(
    length=22, width=14, penalty_dist=2.5, goal_width=3.0,
    circle_radius=2.0, penalty_area_length=3.5, penalty_area_width=7.0,
    goal_area_length=1.0, goal_area_width=5.0,
)

DEFAULT_FIELD_TYPE = "MField"
FIELD_PRESETS: dict[str, FieldDimensions] = {
    "SField": FD_S_FIELD,
    "MField": FD_M_FIELD,
    "LField": FD_L_FIELD,
}


@dataclass
class FieldMarker:
    """Field marker: X (crossing), P (penalty mark), T (junction) or L (corner)."""

    type: str
    x: float
    y: float
    confidence: float = 0.0


def calc_field_markers(fd: FieldDimensions) -> list[FieldMarker]:
    """Compute standard landmark positions in field coordinates."""
    markers: list[FieldMarker] = []
    hl = fd.length / 2
    hw = fd.width / 2

    # Center-circle crossings
    markers.append(FieldMarker("X", 0.0, -fd.circle_radius))
    markers.append(FieldMarker("X", 0.0, fd.circle_radius))

    # Penalty marks
    markers.append(FieldMarker("P", hl - fd.penalty_dist, 0.0))
    markers.append(FieldMarker("P", -hl + fd.penalty_dist, 0.0))

    # Halfway line and touchline junctions
    markers.append(FieldMarker("T", 0.0, hw))
    markers.append(FieldMarker("T", 0.0, -hw))

    # Penalty area corners and goal line junctions
    pal = fd.penalty_area_length
    paw = fd.penalty_area_width
    for sign_x in (1, -1):
        for sign_y in (1, -1):
            markers.append(FieldMarker("L", sign_x * (hl - pal), sign_y * paw / 2))
            markers.append(FieldMarker("T", sign_x * hl, sign_y * paw / 2))

    # Goal area corners and goal line junctions
    gal = fd.goal_area_length
    gaw = fd.goal_area_width
    for sign_x in (1, -1):
        for sign_y in (1, -1):
            markers.append(FieldMarker("L", sign_x * (hl - gal), sign_y * gaw / 2))
            markers.append(FieldMarker("T", sign_x * hl, sign_y * gaw / 2))

    # Corner flags
    markers.append(FieldMarker("L", hl, hw))
    markers.append(FieldMarker("L", hl, -hw))
    markers.append(FieldMarker("L", -hl, hw))
    markers.append(FieldMarker("L", -hl, -hw))

    return markers
