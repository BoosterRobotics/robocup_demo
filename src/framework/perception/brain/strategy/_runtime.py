"""Small numeric and collection helpers shared by the Python strategy.

Rounding, fixed-width integers and value copies keep the team radio protocol
and the state machines consistent with the original B-Human implementation.
"""

import copy
import functools
import math
from dataclasses import dataclass
from dataclasses import field as field


def copy_value(value):
    if isinstance(value, Iterator):
        value = deref(value)
    if type(value) in _SCALAR_TYPES:
        return value
    # Record owns its deep-copy protocol and populates the memo before
    # descending. Avoid dispatching through pickle for every root point.
    if isinstance(value, Record):
        return value.__deepcopy__({})
    return copy.deepcopy(value)


def identity(value):
    return value


def clamp(value, low, high):
    return min(high, max(low, value))


def lround(value):
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def signed(value, bits):
    value = int(value) & ((1 << bits) - 1)
    return value - (1 << bits) if value >= (1 << (bits - 1)) else value


def divide(a, b):
    if b:
        return a / b
    if a == 0:
        return float("nan")
    return math.copysign(float("inf"), a * math.copysign(1.0, b))


def trunc_div(a, b):
    return int(a / b)


def set_attr(obj, name, value):
    setattr(obj, name, value)
    return value


def set_item(obj, index, value):
    obj[index] = value
    return value


def bump_attr(obj, name, delta, prefix):
    old = getattr(obj, name)
    setattr(obj, name, old + delta)
    return old + delta if prefix else old


_SCALAR_TYPES = frozenset((int, float, bool, str, bytes, type(None)))


class Record:
    """Strategy records store all state, including optional fields, in __dict__."""

    def __deepcopy__(self, memo):
        # Most fields are scalar coordinates/flags. Avoid the generic pickle
        # reconstruction and dispatch for them; retain deepcopy's ownership
        # and alias semantics for nested records, containers and other types.
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        values = self.__dict__.copy()
        clone.__dict__ = values
        for key, value in values.items():
            if type(value) not in _SCALAR_TYPES:
                values[key] = copy.deepcopy(value, memo)
        return clone


def replace(target, value):
    target = deref(target)
    value = copy_value(value)
    target.__dict__ = value.__dict__.copy()
    return target


@dataclass(order=True)
class Pair:
    first: object
    second: object

    def __iter__(self):
        return iter((self.first, self.second))


class Iterator:
    """A position in a list, used by the geometry searches and permutations."""

    def __init__(self, data, index=0, step=1):
        self.data, self.index, self.step = data, index, step

    def __eq__(self, other):
        return (
            isinstance(other, Iterator)
            and self.data is other.data
            and self.index == other.index
        )

    def __ne__(self, other):
        return not self == other

    def __add__(self, count):
        return Iterator(self.data, self.index + self.step * count, self.step)

    def __sub__(self, other):
        return (
            self.index - other.index
            if isinstance(other, Iterator)
            else Iterator(self.data, self.index - other)
        )

    def __getitem__(self, index):
        return self.data[self.index + index]

    def __getattr__(self, name):
        return getattr(self.data[self.index], name)


def deref(value):
    return value.data[value.index] if isinstance(value, Iterator) else value


def iter_begin(data):
    return Iterator(data)


def iter_end(data):
    return Iterator(data, len(data))


def iter_offset(position, offset):
    return position + offset


def any_of(start, end, predicate):
    return any(predicate(x) for x in start.data[start.index : end.index])


def all_of(start, end, predicate):
    return all(predicate(x) for x in start.data[start.index : end.index])


def none_of(start, end, predicate):
    return not any_of(start, end, predicate)


def find_if(start, end, predicate):
    for i in range(start.index, end.index):
        if predicate(start.data[i]):
            return Iterator(start.data, i)
    return end


def find_value(start, end, value):
    return find_if(start, end, lambda item: item == value)


def count_if(start, end, predicate):
    return sum(bool(predicate(x)) for x in start.data[start.index : end.index])


def remove_if(start, end, predicate):
    kept = [x for x in start.data[start.index : end.index] if not predicate(x)]
    start.data[start.index : start.index + len(kept)] = kept
    return Iterator(start.data, start.index + len(kept))


def erase(data, start, end=None):
    del data[start.index : (end.index if end is not None else start.index + 1)]


def fill(data, value):
    data[:] = [copy_value(value) for _ in data]


def fill_range(start, end, value):
    for i in range(start.index, end.index):
        start.data[i] = copy_value(value)


def copy_range(start, end, target):
    values = start.data[start.index : end.index]
    target.data[target.index : target.index + len(values)] = copy_value(values)


def equal_range(start, end, other, predicate=None):
    if not isinstance(other, Iterator):
        other = iter_begin(other)
    a = start.data[start.index : end.index]
    b = other.data[other.index : other.index + len(a)]
    return len(a) == len(b) and all(
        predicate(x, y) if predicate else x == y for x, y in zip(a, b)
    )


def _compare(predicate):
    return functools.cmp_to_key(
        lambda a, b: -1 if predicate(a, b) else 1 if predicate(b, a) else 0
    )


def sort_range(start, end, predicate=None):
    start.data[start.index : end.index] = sorted(
        start.data[start.index : end.index],
        key=_compare(predicate) if callable(predicate) else None,
        reverse=predicate is True,
    )


def min_element(start, end, predicate=None):
    best = start
    for i in range(start.index + 1, end.index):
        if (
            predicate(start.data[i], deref(best))
            if predicate
            else start.data[i] < deref(best)
        ):
            best = Iterator(start.data, i)
    return best if start.index < end.index else end


def max_element(start, end, predicate=None):
    return min_element(start, end, lambda a, b: predicate(b, a) if predicate else a > b)


def next_permutation(start, end):
    data = start.data
    i = end.index - 2
    while i >= start.index and data[i] >= data[i + 1]:
        i -= 1
    if i < start.index:
        data[start.index : end.index] = reversed(data[start.index : end.index])
        return False
    j = end.index - 1
    while data[j] <= data[i]:
        j -= 1
    data[i], data[j] = data[j], data[i]
    data[i + 1 : end.index] = reversed(data[i + 1 : end.index])
    return True


def accumulate(start, end, initial):
    return initial + sum(start.data[start.index : end.index])


class Random:
    """MT19937 engine with the seed and canonical doubles used by libstdc++."""

    def __init__(self):
        self.seed(5489)

    def seed(self, value):
        self.state = [int(value) & 0xFFFFFFFF]
        for i in range(1, 624):
            old = self.state[-1]
            self.state.append((1812433253 * (old ^ (old >> 30)) + i) & 0xFFFFFFFF)
        self.index = 624

    def integer(self):
        if self.index >= 624:
            for i in range(624):
                y = (self.state[i] & 0x80000000) | (
                    self.state[(i + 1) % 624] & 0x7FFFFFFF
                )
                self.state[i] = (
                    self.state[(i + 397) % 624]
                    ^ (y >> 1)
                    ^ (0x9908B0DF if y & 1 else 0)
                )
            self.index = 0
        y = self.state[self.index]
        self.index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & 0xFFFFFFFF

    def canonical(self):
        low, high = self.integer(), self.integer()
        return min(
            (low + high * 4294967296.0) / 18446744073709551616.0,
            math.nextafter(1.0, 0.0),
        )


class Normal:
    def __init__(self, mean=0.0, stddev=1.0):
        self.mean, self.stddev, self.saved = mean, stddev, None

    def __call__(self, engine):
        if self.saved is not None:
            result, self.saved = self.saved, None
        else:
            while True:
                x, y = 2.0 * engine.canonical() - 1.0, 2.0 * engine.canonical() - 1.0
                radius = x * x + y * y
                if 0.0 < radius <= 1.0:
                    break
            multiplier = math.sqrt(-2.0 * math.log(radius) / radius)
            self.saved = x * multiplier
            result = y * multiplier
        return self.mean + self.stddev * result


def count_value(start, end, value):
    return sum(x == value for x in start.data[start.index : end.index])


def lower_bound(start, end, value):
    import bisect

    return Iterator(
        start.data, bisect.bisect_left(start.data, value, start.index, end.index)
    )


def resize(data, size, value=0):
    del data[size:]
    data.extend(copy_value(value) for _ in range(size - len(data)))


def reverse_begin(data):
    return Iterator(data, len(data) - 1, -1)


def reverse_end(data):
    return Iterator(data, -1, -1)


def insert_range(data, position, source, end=None):
    values = source.data[source.index : end.index] if end is not None else source
    data[position.index : position.index] = copy_value(values)
