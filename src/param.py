"""Match tuning parameters"""

import math

# Navigation thresholds in meters, radians, m/s and rad/s.
ARRIVE_DIST = 0.12
ARRIVE_ANGLE = math.radians(35)  # Ignore small heading errors after arrival.
# Resume motion beyond the entry tolerance plus this hysteresis.
ARRIVE_DIST_HYSTERESIS = 0.08
ARRIVE_ANGLE_HYSTERESIS = 0.075
# Replanning only. Always accept new goal positions and headings.
NAV_RETARGET_DIST_M = 0.12
MIN_LINEAR = 0.3
MAX_LINEAR = 2.0
MIN_ANGULAR = 0.4
MAX_ANGULAR = 0.8
LINEAR_GAIN = 1.0
ANGULAR_GAIN = 2.0
NEAR_DIST = 1.5
NEAR_HYSTERESIS = 0.5
TURN_THRESHOLD = 0.5
WAYPOINT_NEAR_DIST = 0.45
WAYPOINT_NEAR_HYSTERESIS = 0.2

# Monotonic retry interval for recovery and mode changes. Never overlap requests.
GET_UP_RETRY_INTERVAL_SEC = 1.0
MODE_RETRY_INTERVAL_SEC = 1.0

# Use different entry and exit distances to avoid toggling visual kick mode.
KICK_ENTER_M = 2.5
KICK_EXIT_M = 3.0
CHASE_BEHIND_M = 0.4
# Simulation ball tracking and motion publishing share the odometry age limit.
SIM_BALL_ODOMETRY_MAX_AGE_S = 0.50
# Studio master switch for our restarts and open-play tactical observations.
# False disables them throughout the match. K1 vision and team radio are independent.
STUDIO_PLAYER_DETECTION = True
# Opponent tracks for decisions only. Leave open-play walking guards unchanged.
STUDIO_TACTICAL_PLAYER_DETECTION = True

# Own free kicks, throws, corners and goal kicks in 5v5:
# Prefer safe passes if enabled; otherwise compare shots and passes by B-Human ratings.
PREFER_SET_PLAY_PASS = True
# Studio compares the pass and shot ratings. Other platforms keep the default above.
STUDIO_PREFER_SET_PLAY_PASS = False

# Field margins for positioning, ball avoidance and navigation.
POSITION_BALL_CLEARANCE_M = 0.4
POSITION_ESCAPE_ARRIVE_DIST_M = 0.01
NAV_FIELD_MARGIN_M = 0.15

# Convert tactical distance to SDK VisualKick power.
DEFAULT_KICK_DISTANCE = 2.0  # Fallback distance in meters
VISUAL_KICK_POWER_SCALE = 0.6  # Scale power for all actions.
VISUAL_PASS_MIN_POWER = 2.0
VISUAL_PASS_MAX_POWER = 4.9
VISUAL_PASS_METERS_PER_POWER = 1.0
VISUAL_SHOT_MIN_POWER = 5.0
VISUAL_SHOT_MAX_POWER = 9.0
VISUAL_SHOT_METERS_PER_POWER = 1.2

# Search turn rate, memory and observation durations, and gaze limits.
SEARCH_ANGULAR_SPEED = 0.6  # rad/s
SEARCH_MEMORY_SEC = 8.0
SEARCH_FOCUS_SEC = 1.2
SEARCH_HEAD_YAW_LIMIT_RAD = 0.8

# Basic tactics: distances in meters, report lifetime in seconds.
TEAMMATE_STALE_SEC = 2.0
ATTACKER_KEEP_DIST_MARGIN_M = 0.4
SUPPORT_DIST_M = 2.0
# 3v3 support: retreat behind halfway for 1; penalty margin and lateral clearance for 2.
FORWARD_SUPPORT_RETREAT_M = 0.3
MIDFIELDER_SUPPORT_MARGIN_M = 0.3
MIDFIELDER_SUPPORT_SIDE_M = 0.8
RESTART_KICK_FORWARD_M = 0.8
RESTART_KICK_SIDE_M = 0.6
STRATEGY_FIELD_MARGIN_M = 0.25
