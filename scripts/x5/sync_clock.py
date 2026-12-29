"""Executed on X5 over SSH. Only step the camera clock, never the Orin clock."""
import os
import subprocess
import sys
import time

MIN_DATE = 1704067200  # 2024-01-01 UTC


def chronyc(*args):
    return subprocess.check_output(["chronyc", "-n", "-c", *args], text=True, timeout=4).strip()


def tracking():
    # chronyc -c tracking: refid, source, stratum, reference time, system offset, ..., leap
    fields = chronyc("tracking").split(",")
    if len(fields) < 14:
        raise ValueError("Invalid chronyc tracking response")
    return fields[1], float(fields[3]), float(fields[4]), fields[-1]


def sync(orin, start):
    if start < MIN_DATE:
        raise ValueError("Orin date is invalid; correct it before synchronizing X5")
    print(f"X5 before: {time.strftime('%F %T UTC', time.gmtime())}; expected source: {orin}", flush=True)
    # After Orin jumps from 1970, old samples can keep chrony from selecting
    # it for several polling intervals. Rebuild the sample set on a cold X5.
    if time.time() < MIN_DATE:
        print("X5 clock unset; discarding old samples and resampling Orin.", flush=True)
        chronyc("reset", "sources")
        chronyc("burst", "4/6", orin)
    else:
        chronyc("burst", "2/4")
    deadline = time.monotonic() + 12
    while True:
        source, reference, offset, leap = tracking()
        if source == orin and leap == "Normal" and start - 1 <= reference <= start + 20:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"No fresh Orin sample (source={source}, leap={leap}, ref={reference})")
        time.sleep(.5)

    if abs(offset) > .001:
        chronyc("makestep")
    source, reference, remaining, leap = tracking()
    print(f"X5 after: {time.strftime('%F %T UTC', time.gmtime())}; source={source}, "
          f"correction={offset:.6f}s, remaining={remaining * 1000:.3f}ms", flush=True)
    if (source != orin or leap != "Normal" or not abs(remaining) <= .010
            or not start - 1 <= time.time() <= start + 25):
        raise RuntimeError("X5 clock verification failed")


if __name__ == "__main__":
    try:
        sync(os.environ["SSH_CONNECTION"].split()[0], int(sys.argv[1]))
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"X5 clock: {exc}")
