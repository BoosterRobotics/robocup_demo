#!/usr/bin/env python3
"""Read existing colcon timings and estimate the slowest Make compile steps."""
import argparse
from pathlib import Path
import re


JOB = re.compile(r"^\[([\d.]+)\] \(([^)]+)\) Job(Started|Ended):")
STAMP = re.compile(r"^\[([\d.]+)s\] ")
COLOR = re.compile(r"\x1b\[[0-9;]*m")
OBJECT = re.compile(r"Building \w+ (?:object|precompiled header) (.+\.(?:o|gch|pch))$")


def package_times(events):
    starts = {}
    for line in events:
        match = JOB.match(line)
        if match:
            stamp, name, event = match.groups()
            if event == "Started":
                starts[name] = float(stamp)
            elif name in starts:
                yield name, starts[name], float(stamp)


def compile_times(log, build):
    """Align the last log entry with the log mtime, then use object mtimes as ends."""
    marker = build / "colcon_build.rc"
    if not log.is_file() or not marker.is_file():
        return
    end = log.stat().st_mtime
    if abs(marker.stat().st_mtime - end) > 5:
        return  # Build tree was reused, or timestamps were lost during transfer.
    starts = {}
    with log.open(errors="replace") as stream:
        for line in stream:
            stamp = STAMP.match(line)
            if stamp:
                last = float(stamp[1])
                obj = OBJECT.search(COLOR.sub("", line).rstrip())
                if obj:
                    starts[Path(obj[1])] = last
    for path, start in starts.items():
        output = build / path
        if path.is_absolute() or ".." in path.parts or not output.is_file():
            continue
        finished = output.stat().st_mtime
        duration = finished - (end - last + start)
        if finished <= end and duration > 0:
            yield duration, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=Path("log/latest_build"))
    parser.add_argument("--build-base", type=Path, default=Path("build"))
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    try:
        with (args.log_dir / "events.log").open(errors="replace") as events:
            jobs = sorted(package_times(events), key=lambda job: job[1])
    except OSError as exc:
        parser.error(str(exc))
    if not jobs:
        parser.error("No completed colcon jobs found in events.log")

    print(f"{'Package':28} {'Start':>8} {'End':>8} {'Elapsed':>8}  (seconds)")
    objects = []
    for name, start, end in jobs:
        print(f"{name:28} {start:8.1f} {end:8.1f} {end - start:8.1f}")
        stream = args.log_dir / name / "streams.log"
        for duration, path in compile_times(stream, args.build_base / name):
            objects.append((duration, name, path))
    nodes = [(start, end) for name, start, end in jobs if name in ("brain", "vision")]
    if len(nodes) == 2:
        overlap = min(end for _, end in nodes) - max(start for start, _ in nodes)
        print(f"brain / vision overlap: {max(0, overlap):.1f}s")
    if not objects:
        print("No matching Make object timings. Use the original build tree and its logs.")
        return
    print("\nSlowest compile steps (estimated wall seconds; parallel steps overlap):")
    for duration, name, path in sorted(objects, reverse=True)[:args.top]:
        print(f"{duration:7.1f}  {name}/{path}")


if __name__ == "__main__":
    main()
