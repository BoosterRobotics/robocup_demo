"""Start the local Studio referee after the two teams have been deployed."""
import json
import sys
import time
from urllib.request import Request, urlopen


def referee(path, method="GET"):
    request = Request("http://127.0.0.1:38383/" + path, method=method)
    with urlopen(request, timeout=4) as response:
        return json.load(response)


def start():
    deadline = time.monotonic() + 40
    while True:
        status = referee("status")
        control, game = status["gameControl"], status["game"]
        if game["playersPerTeam"] != 5:
            raise RuntimeError("Expected a five-a-side referee. Match not started.")
        if control["ready"] and all(control["checks"].get(t) for t in ("team1", "team2")):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"The referee has not confirmed both teams: {control['checks']}")
        time.sleep(1)
    if (status.get("match") or {}).get("status") != "active":
        if not referee("match/start", "POST").get("ok"):
            raise RuntimeError("The referee rejected the start request.")
    previous = None
    deadline = time.monotonic() + 240  # READY can take 45 simulated seconds on a busy host.
    while time.monotonic() < deadline:
        status = referee("status")
        game = status["game"]
        if game["state"] != previous:
            previous = game["state"]
            print(f"Referee: {previous.upper()}", flush=True)
        if (previous == "playing" and not game["stopped"]
                and (status.get("match") or {}).get("status") == "active"):
            return
        time.sleep(1)
    raise RuntimeError(f"Timed out waiting for PLAYING. Current state: {previous}.")


if __name__ == "__main__":
    try:
        start()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        sys.exit(f"Could not start the Studio match: {error}")
