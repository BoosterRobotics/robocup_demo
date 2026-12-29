"""Hold the performance profile for each running instance of one Studio robot."""

import subprocess
import sys
import time


def wait_for_start(name, since):
    # Replay starts between taking the timestamp and inspecting the container.
    command = ["docker", "events", "--since", str(since), "--filter", "type=container",
               "--filter", "event=start", "--format", "{{.Actor.Attributes.name}}"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as events:
        try:
            for line in events.stdout:
                if line.rstrip() == name:
                    return
            raise RuntimeError("Docker event stream closed")
        finally:
            events.terminate()


def watch(name):
    while True:
        since = int(time.time())
        rows = subprocess.check_output(
            ["docker", "ps", "--no-trunc", "--filter", f"name={name}",
             "--format", "{{.Names}} {{.ID}}"], text=True)
        container_id = next((row.split()[1] for row in rows.splitlines()
                             if row.split()[0] == name), None)
        if container_id is None:
            wait_for_start(name, since)
            continue

        # Pin docker wait to this instance. The replacement can have the same name.
        print(f"Holding performance for {name} {container_id[:12]}", flush=True)
        subprocess.run(["powerprofilesctl", "launch", "--profile", "performance",
                        "--appid", "booster-studio-5v5", "--reason", f"Booster Studio {name}",
                        "docker", "wait", container_id], check=True)
        print(f"Released performance for {name} {container_id[:12]}", flush=True)


if __name__ == "__main__":
    watch(sys.argv[1])
