"""Verify bundled K1 wheels and repair missing or damaged files from PyPI."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from urllib.request import urlopen


CACHE = Path(__file__).resolve().parents[3] / "deps/wheels/aarch64"
# Pin the exact PyPI artifacts, independent of the downloading host's platform.
WHEELS = {
    "rerun-sdk": (
        "https://files.pythonhosted.org/packages/5d/b5/883ccf8a08506b90bd1f761adb1aefbc60e11cc379b686a798fb7ab77d46/"
        "rerun_sdk-0.20.1-cp38-abi3-manylinux_2_31_aarch64.whl",
        "2922d34f3167f47918198638d67bbfcd7980cdfd10d0036cca2a7236707967bf",
    ),
    "pyarrow": (
        "https://files.pythonhosted.org/packages/81/3c/0580626896c842614a523e66b351181ed5bb14e5dfc263cd68cea2c46d90/"
        "pyarrow-17.0.0-cp310-cp310-manylinux_2_28_aarch64.whl",
        "fa3c246cc58cb5a4a5cb407a18f193354ea47dd0648194e6265bd24177982fe8",
    ),
    "scipy": (
        "https://files.pythonhosted.org/packages/d8/df/cdb6be5274bc694c4c22862ac3438cb04f360ed9df0aecee02ce0b798380/"
        "scipy-1.14.1-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
        "2ff0a7e01e422c15739ecd64432743cf7aae2b03f3084288f399affcefe5222d",
    ),
}

_display_lock = Lock()
_bars = {}


def _interactive():
    return sys.stderr.isatty() and os.environ.get("TERM") != "dumb"


def _report(name, text, *, live=False):
    """Keep active downloads below permanent messages from all workers."""
    with _display_lock:
        if not _interactive():
            print(text, file=sys.stderr)
            return

        # Clear the previous rows, then redraw without wrapping at the right edge.
        clear = "\033[F\033[2K" * len(_bars)
        if live:
            _bars[name] = text
            message = ""
        else:
            _bars.pop(name, None)
            message = text + "\n"
        width = max(1, shutil.get_terminal_size().columns - 1)
        rows = "".join(row[:width] + "\n" for row in _bars.values())
        print(clear + message + rows, end="", file=sys.stderr, flush=True)


def _copy_with_progress(name, response, output):
    length = getattr(response, "headers", {}).get("Content-Length", "")
    total = int(length) if length.isdecimal() else 0
    received = 0
    start = monotonic()
    interval = 0.25 if _interactive() else 10

    def show(*, live):
        speed = received / max(monotonic() - start, 0.001) / 1024
        if total:
            percent = min(100, received * 100 // total)
            bar = ("#" * (percent // 5)).ljust(20, "-")
            size = f"[{bar}] {percent:3d}%  {received / 2**20:.1f}/{total / 2**20:.1f} MiB"
        else:
            size = f"{received / 2**20:.1f} MiB"
        _report(name, f"{name:9} {size}  {speed:.0f} KiB/s", live=live)

    show(live=True)
    next_update = start + interval
    try:
        while chunk := response.read(64 * 1024):
            output.write(chunk)
            received += len(chunk)
            if monotonic() >= next_update and received != total:
                show(live=True)
                next_update = monotonic() + interval
    finally:
        show(live=False)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_wheel(name, *, offline=False):
    url, expected = WHEELS[name]
    path = CACHE / url.rsplit("/", 1)[1]
    if path.is_file() and sha256(path) == expected:
        _report(name, f"Verified cached wheel: {path.name}")
        return path

    reason = "SHA256 mismatch" if path.exists() else "Missing wheel"
    if offline:
        raise ValueError(f"{reason}: {path}. Run git lfs pull and make assets on the "
                         "workstation and copy deps/wheels/aarch64/ to the K1.")

    CACHE.mkdir(parents=True, exist_ok=True)
    _report(name, f"{reason}; downloading from PyPI: {path.name}")
    # Publish only complete, verified files, even if a download is interrupted.
    with TemporaryDirectory(dir=CACHE) as staging:
        temp = Path(staging) / path.name
        with urlopen(url, timeout=90) as response, temp.open("wb") as output:
            _copy_with_progress(name, response, output)
        if sha256(temp) != expected:
            raise ValueError(f"SHA256 mismatch after download: {path.name}")
        temp.replace(path)
    _report(name, f"Verified download: {path.name}")
    return path


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(ensure_wheel, WHEELS))
    except (OSError, HTTPException, ValueError) as exc:
        sys.exit(f"K1 wheel download failed: {exc}")
    print(f"K1 wheels ready: {CACHE}")
