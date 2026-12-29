"""Vision detection classes and field landmark sets."""

from enum import Enum

class DetectionClass(Enum):
    """Semantic class IDs produced by vision."""

    BALL = "Ball"
    GOALPOST = "Goalpost"
    PERSON = "Person"
    LCROSS = "L_cross"
    TCROSS = "T_cross"
    XCROSS = "X_cross"
    PENALTY_POINT = "Penalty_point"
    OPPONENT = "Opponent"
    BRMARKER = "BR_marker"


MARKER_CLASS_SET = [DetectionClass.LCROSS.value, DetectionClass.TCROSS.value, DetectionClass.XCROSS.value, DetectionClass.PENALTY_POINT.value]
