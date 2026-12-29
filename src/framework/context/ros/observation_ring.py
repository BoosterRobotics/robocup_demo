"""Snapshot reader for the K1 vision process. One mapping per match, no ROS executor."""
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
import struct
import time
import weakref

# Mirrors observation_ring.cpp; only plain fixed-size fields cross processes.
_HEADER = struct.Struct("<qqQ")
_OBJECT = struct.Struct("<32s16s12d4q")
_MAX_OBJECTS = 1000
_SLOTS = 8
_CAPACITY = _SLOTS * (_HEADER.size + _MAX_OBJECTS * _OBJECT.size)


def _library():
    from ament_index_python.packages import get_package_prefix

    prefix = Path(get_package_prefix("k1_reference_vision"))
    lib = C.CDLL(str(prefix / "lib/libk1_observation_ring.so"))
    lib.k1_frames_open.argtypes = [C.c_char_p, C.c_bool]
    lib.k1_frames_open.restype = C.c_void_p
    lib.k1_frames_close.argtypes = [C.c_void_p]
    lib.k1_frames_close.restype = None
    lib.k1_frames_read.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.POINTER(C.c_uint64)]
    lib.k1_frames_read.restype = C.c_int
    return lib


def initialize(path):
    lib = _library()
    handle = lib.k1_frames_open(os.fsencode(path), True)
    if not handle:
        raise OSError(f"Cannot initialize K1 observation ring: {path}")
    lib.k1_frames_close(handle)


@lru_cache(maxsize=128)
def _name(raw: bytes) -> str:
    # Labels and jersey colours repeat across objects and across exposures.
    return raw.rstrip(b'\0').decode()


def _objects(data):
    return [
        dict(label=_name(v[0]), color=_name(v[1]), position=v[2:4],
             confidence=v[4], radius=v[5], covariance=v[6:10],
             covariance_stand=v[10:14], bbox=v[14:18])
        for v in _OBJECT.iter_unpack(data)
    ]


class ObservationReader:
    def __init__(self, path):
        self.lib = _library()
        self.handle = self.lib.k1_frames_open(os.fsencode(path), False)
        if not self.handle:
            raise OSError(f"Cannot open K1 observation ring: {path}")
        self._release = weakref.finalize(self, self.lib.k1_frames_close, self.handle)
        self.buffer = C.create_string_buffer(_CAPACITY)
        self._view = memoryview(self.buffer)
        self.skipped = C.c_uint64()
        self.frames = ()

    def close(self):
        """Release after the decision timer has stopped, even on a warm restart."""
        self._release()
        self.handle = None

    def snapshot(self):
        if self.handle is None:
            raise RuntimeError("K1 observation reader is closed")
        # Copy only unconsumed frame prefixes. No native slot remains pinned
        # while Python converts the objects or runs the filters.
        size = self.lib.k1_frames_read(self.handle, self.buffer, _CAPACITY, C.byref(self.skipped))
        if size < 0:
            raise RuntimeError("Incompatible K1 observation buffer")
        if not size:
            return self.frames
        read_at = time.monotonic()
        offset, frames = 0, []
        while offset < size:
            capture, published, count = _HEADER.unpack_from(self.buffer, offset)
            offset += _HEADER.size
            if count > _MAX_OBJECTS or offset + count * _OBJECT.size > size:
                raise ValueError("Invalid K1 observation length")
            end = offset + count * _OBJECT.size
            objects = _objects(self._view[offset:end])
            offset = end
            sec, ns = divmod(capture, 1_000_000_000)
            frames.append(dict(stamp=sec + ns * 1e-9, objects=objects, _published_ns=published,
                               _received_monotonic=read_at, _skipped=self.skipped.value))
        self.frames = (self.frames + tuple(frames))[-_SLOTS:]
        return self.frames
