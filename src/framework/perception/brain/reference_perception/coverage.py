"""Visibility memory for the K1 searcher. Distances in metres, time in seconds."""

import math


class SearchCoverage:
    """A small deterministic field grid; a camera observation is negative evidence
    only inside the measured view and outside every possible obstacle shadow.
    """

    def __init__(self):
        self.bounds = None
        self.cells = ()
        self.last = -math.inf

    def observe(self, bounds, pose, head, camera, tracks, stamp):
        if bounds != self.bounds:
            self.bounds = bounds
            # Keep the centre cell and roughly two metres between search points.
            nx, ny = (max(1, int(half // 2)) for half in bounds)
            self.cells = tuple((bounds[0]*i/(nx+.5), bounds[1]*j/(ny+.5), -math.inf)
                               for i in range(-nx, nx+1) for j in range(-ny, ny+1))
            self.last = -math.inf
        half = getattr(camera, "horizontal_half_view", None)
        vertical = getattr(camera, "fov_y", 0.) * .5
        if not half or not head or vertical < .15 or stamp - self.last < .10:
            return
        self.last = stamp
        yaw, pitch = head
        x, y, theta = pose
        shadows = []
        for ox, oy, radius in tracks:
            d = math.hypot(ox-x, oy-y)
            shadows.append((d, math.atan2(oy-y, ox-x), math.atan2(radius + .12, d)))

        def visible(cx, cy):
            d = math.hypot(cx-x, cy-y)
            if not .6 < d < 4.5 or abs(math.atan2(.81, d) - pitch) + .10 >= vertical:
                return False
            bearing = math.atan2(cy-y, cx-x)
            return (abs(math.remainder(bearing-theta-yaw, math.tau)) + .12 < half
                    and not any(r < d+.15 and abs(math.remainder(bearing-a, math.tau)) < width
                                for r, a, width in shadows))

        self.cells = tuple((cx, cy, stamp if visible(cx, cy) else old)
                           for cx, cy, old in self.cells)


def patrol(cells, pose, now, teammates):
    """Prefer nearby unseen regions, spread visits, leave occupied areas to peers."""
    if not cells or all(t == -math.inf for _, _, t in cells):
        return []
    scores = []
    for x, y, stamp in cells:
        distance = math.hypot(x-pose.x, y-pose.y)
        if distance < .8:
            continue
        cost = distance + .8 * abs(math.remainder(math.atan2(y-pose.y, x-pose.x) - pose.theta, math.tau))
        cost += 1.6 * max(0., 6. - (now-stamp))
        if any(m.trusted and 0. <= now-m.stamp < 1. and math.hypot(x-m.x, y-m.y) < 1.8
               for m in teammates):
            cost += 4.
        scores.append((cost, x, y))
    selected = []
    for _, x, y in sorted(scores):
        if all(math.hypot(x-a, y-b) > 2.5 for a, b in selected):
            selected.append((x, y))
            if len(selected) == 4:
                break
    return selected
