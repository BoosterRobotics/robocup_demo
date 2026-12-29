"""Small per-player memo for pure geometric searches, never for decisions."""

from ._runtime import copy_value


def coordinates(points):
    return tuple((p.x, p.y) for p in points)


class SearchCache:
    def __init__(self):
        self.entries = {}
        self.hits = self.misses = 0

    def evaluate(self, session, name, key, fn, *args):
        now = session.nowSeconds
        window = session.policy.repeat_window
        entry = self.entries.get(name)
        if entry and window and 0 <= now - entry[0] <= window and entry[1] == key:
            self.hits += 1
            return copy_value(entry[2])
        self.misses += 1
        result = fn(*args)
        if window:
            self.entries[name] = now, key, copy_value(result)
        return result
