#!/usr/bin/python3
"""Record a Booster Studio match window in the background on Ubuntu."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4

import dbus
from dbus.mainloop.glib import DBusGMainLoop
import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402 - require the Gst ABI first.


UNIT = "booster-studio-recorder.service"
AUTO_OUTPUT_DIRECTORY = Path.home() / "Videos" / "studio"
WINDOW_SEARCH_TIMEOUT = 45
PORTAL = "org.freedesktop.portal.Desktop"
SCREENCAST = "org.freedesktop.portal.ScreenCast"
WINDOW = 2  # org.freedesktop.portal.ScreenCast source type
ENCODING = (
    " ! queue max-size-buffers=3 max-size-bytes=0 max-size-time=0 leaky=downstream"
    " ! videorate ! video/x-raw,framerate=20/1"
    " ! videoconvertscale add-borders=true"
    " ! video/x-raw,format=I420,width=1280,height=720,pixel-aspect-ratio=1/1"
    " ! vp8enc deadline=1 cpu-used=8 threads=2 target-bitrate=2500000"
    " ! webmmux ! filesink name=file"
)


def service_status():
    result = subprocess.run(["systemctl", "--user", "show", UNIT,
                             "-p", "ActiveState", "-p", "StatusText"],
                            text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Cannot query the recording service.")
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def recording_exists():
    status = service_status()
    state = status.get("ActiveState")
    if state == "deactivating":
        raise RuntimeError("Recording is stopping. Try start again later.")
    if state not in ("active", "activating", "reloading"):
        return False
    if state == "activating":
        print("Recording is starting. Finish selecting the window first.")
    else:
        print("A background recording is already running.")
    if status.get("StatusText"):
        print(status["StatusText"])
    return True


def recording_path(status):
    text = status.get("StatusText", "")
    prefix = "Recording "
    return text[len(prefix):] if text.startswith(prefix) else ""


def x11_window_name(window_id):
    result = subprocess.run(
        ["xprop", "-id", str(window_id), "_NET_WM_NAME", "WM_NAME"],
        text=True, capture_output=True,
    )
    if result.returncode:
        return ""
    match = re.search(r'_NET_WM_NAME\(UTF8_STRING\)\s*=\s*"(.*)"', result.stdout)
    if match:
        return match.group(1)
    match = re.search(r'WM_NAME\(STRING\)\s*=\s*"(.*)"', result.stdout)
    return match.group(1) if match else ""


def find_simulator_window(timeout=WINDOW_SEARCH_TIMEOUT):
    # Studio exposes localized window titles through the desktop API.
    simulator_title = re.compile(r"^(?:Simulator|仿真)(?:\s*[-–:]\s+.+)?$", re.IGNORECASE)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = subprocess.run(
            ["xdotool", "search", "--onlyvisible", "--class", "^booster[- ]studio$"],
            text=True, capture_output=True,
        )
        if result.returncode not in (0, 1):
            raise RuntimeError(result.stderr.strip() or "Cannot query X11 windows.")
        matches = [int(value) for value in result.stdout.splitlines()
                   if value.isdecimal() and simulator_title.fullmatch(x11_window_name(value))]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise RuntimeError("Multiple Studio simulation windows found. Close the ones you do not want to record.")
        time.sleep(0.5)
    raise RuntimeError("No Booster Studio 3D window found. Open the K1 5v5 field first.")


def window_exists(window_id):
    return bool(x11_window_name(window_id))


def notify_systemd(message):
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notify_socket:
        destination = address.replace("@", "\0", 1) if address.startswith("@") else address
        notify_socket.connect(destination)
        notify_socket.sendall(message.encode())


def validate_video(output):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height",
         "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1", str(output)],
        text=True, capture_output=True,
    )
    return result.returncode == 0 and output.is_file() and output.stat().st_size > 0


def record_x11_window(output, window_id, display):
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "warning", "-nostats",
        "-f", "x11grab", "-draw_mouse", "0", "-framerate", "15",
        "-window_id", str(window_id), "-i", display, "-an",
        "-vf", "scale=w='min(1280,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "29",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    log_path = output.with_suffix(".log")
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=log, start_new_session=True,
        )
        stop_requested = False

        def request_stop(_signum, _frame):
            nonlocal stop_requested
            stop_requested = True

        previous_handler = signal.signal(signal.SIGTERM, request_stop)
        previous_interrupt = signal.signal(signal.SIGINT, request_stop)
        try:
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Cannot record the Studio window. See {log_path}")
                if output.is_file() and output.stat().st_size > 0:
                    break
                time.sleep(0.1)
            if process.poll() is not None or not output.is_file() or output.stat().st_size == 0:
                raise RuntimeError(f"ffmpeg could not start recording. See {log_path}")
            notify_systemd(f"READY=1\nSTATUS=Recording {output}")
            while process.poll() is None and window_exists(window_id) and not stop_requested:
                time.sleep(0.5)
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            process.wait(timeout=20)
        except BaseException:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
            signal.signal(signal.SIGINT, previous_interrupt)
    if not validate_video(output):
        raise RuntimeError(f"Could not finalize the video. See {log_path}")
    try:
        log_path.unlink()
    except OSError:
        pass


def start_auto_recording(directory=AUTO_OUTPUT_DIRECTORY):
    status = service_status()
    state = status.get("ActiveState")
    if state == "deactivating":
        raise RuntimeError("The previous recording is still being saved. Try again later.")
    if state in ("active", "activating", "reloading"):
        path = recording_path(status)
        print(f"EXISTING={path or UNIT}")
        return

    display = os.environ.get("DISPLAY")
    if not display or os.environ.get("XDG_SESSION_TYPE") == "wayland":
        raise RuntimeError(
            "Automatic capture requires X11. On Wayland, use "
            "python3 scripts/internal/studio/record_studio.py start to select a window."
        )
    window_id = find_simulator_window()
    directory = directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / datetime.now().strftime("soccer-5v5-%Y%m%d-%H%M%S-%f.mp4")
    unit = UNIT.removesuffix(".service")
    command = [
        "systemd-run", "--user", "--quiet", "--collect", f"--unit={unit}",
        "--service-type=notify", "-p", "KillMode=mixed", "-p", "Nice=8",
        "-p", "TimeoutStartSec=1min", "-p", "TimeoutStopSec=30s",
        f"--setenv=DISPLAY={display}",
    ]
    if os.environ.get("XAUTHORITY"):
        command.append(f"--setenv=XAUTHORITY={os.environ['XAUTHORITY']}")
    command.extend([
        "/usr/bin/python3", str(Path(__file__).resolve()),
        "_record_x11", str(output), str(window_id), display,
    ])
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        if result.stderr.strip():
            print(result.stderr.strip(), file=sys.stderr)
        if service_status().get("ActiveState") in ("active", "activating"):
            print(f"EXISTING={recording_path(service_status()) or UNIT}")
            return
        raise RuntimeError("Could not start the Studio recording service.")
    print(f"STARTED={output}")


def portal_request(bus, method, *args, **options):
    # Subscribe before calling. A fast portal can signal before the call returns.
    token = "studio_" + uuid4().hex
    sender = bus.get_unique_name()[1:].replace(".", "_")
    path = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
    loop = GLib.MainLoop()
    reply = []

    def receive(code, results):
        reply.extend((code, results))
        loop.quit()

    match = bus.add_signal_receiver(receive, "Response", "org.freedesktop.portal.Request",
                                    bus_name=PORTAL, path=path)
    try:
        method(*args, dbus.Dictionary(dict(options, handle_token=token), signature="sv"))
        if not reply:
            loop.run()
    finally:
        match.remove()
    code, results = reply
    if code:
        raise RuntimeError("Window selection canceled." if code == 1 else "The desktop could not share the selected window.")
    return results


def record(output):
    Gst.init(None)
    DBusGMainLoop(set_as_default=True)
    bus = dbus.SessionBus()
    desktop = bus.get_object(PORTAL, "/org/freedesktop/portal/desktop")
    portal = dbus.Interface(desktop, SCREENCAST)
    pipeline = Gst.parse_launch("pipewiresrc name=window do-timestamp=true" + ENCODING)
    source = pipeline.get_by_name("window")
    pipeline.get_by_name("file").set_property("location", str(output))
    session = portal_request(bus, portal.CreateSession, session_handle_token="s" + uuid4().hex)
    handle = dbus.ObjectPath(session["session_handle"])
    portal_request(bus, portal.SelectSources, handle, types=dbus.UInt32(WINDOW))
    selection = portal_request(bus, portal.Start, handle, "")
    (node, properties), = selection["streams"]
    if properties.get("source_type", WINDOW) != WINDOW:
        raise RuntimeError("The desktop did not return a single window.")
    fd = portal.OpenPipeWireRemote(handle, dbus.Dictionary(signature="sv")).take()
    source.set_property("fd", fd)
    if "pipewire-serial" in properties and source.find_property("target-object"):
        source.set_property("target-object", str(properties["pipewire-serial"]))
    else:
        source.set_property("path", str(node))
    if source.find_property("keepalive-time"):
        source.set_property("keepalive-time", 250)

    loop = GLib.MainLoop()
    errors = []

    def finish(*_):
        pipeline.send_event(Gst.Event.new_eos())
        return GLib.SOURCE_REMOVE

    def on_message(_bus, message):
        if message.type == Gst.MessageType.ERROR:
            error, _debug = message.parse_error()
            errors.append(error.message)
            loop.quit()
        elif message.type == Gst.MessageType.EOS:
            loop.quit()
        elif message.type == Gst.MessageType.ASYNC_DONE and message.src == pipeline:
            address = os.environ.get("NOTIFY_SOCKET")
            if address:
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                    sock.connect(address.replace("@", "\0", 1) if address.startswith("@") else address)
                    sock.sendall(f"READY=1\nSTATUS=Recording {output}".encode())

    gst_bus = pipeline.get_bus()
    gst_bus.add_signal_watch()
    gst_bus.connect("message", on_message)
    bus.add_signal_receiver(finish, "Closed", "org.freedesktop.portal.Session",
                            bus_name=PORTAL, path=handle)
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, finish)
    output.touch(exist_ok=False)
    try:
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Could not start the recording pipeline.")
        loop.run()
        if errors:
            raise RuntimeError(errors[0])
    finally:
        pipeline.set_state(Gst.State.NULL)
        os.close(fd)
        if output.stat().st_size == 0:
            output.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "stop"), help="Start, inspect or stop recording")
    parser.add_argument("--auto", action="store_true",
                        help="Automatically record the open Booster Studio 3D window")
    parser.add_argument("--output-dir", type=Path, default=AUTO_OUTPUT_DIRECTORY,
                        help="Automatic recording directory (default: %(default)s)")
    args = parser.parse_args()
    ctl = ["systemctl", "--user"]
    if args.action == "status":
        status = service_status()
        print("No recording in progress." if status.get("ActiveState") == "inactive" else
              "\n".join(f"{key}={value}" for key, value in status.items()))
    elif args.action == "stop":
        subprocess.run(ctl + ["stop", UNIT], check=True)
        print("Recording stopped.")
    else:
        if args.auto:
            start_auto_recording(args.output_dir)
            return
        if recording_exists():
            return
        videos = GLib.get_user_special_dir(GLib.UserDirectory.DIRECTORY_VIDEOS)
        folder = (Path(videos) if videos else Path.home() / "Videos") / "Booster Studio"
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / datetime.now().strftime("match-%Y%m%d-%H%M%S-%f.webm")
        print("Select the Booster Studio window showing the 3D field in the system dialog.", flush=True)
        result = subprocess.run(["systemd-run", "--user", "--quiet", "--collect", f"--unit={UNIT}",
                                 "--service-type=notify", "-p", "Nice=8", "-p", "TimeoutStartSec=3min",
                                 "/usr/bin/python3", str(Path(__file__).resolve()), "_record", str(output)],
                                text=True, capture_output=True)
        if result.returncode:
            if recording_exists():
                return
            if result.stderr.strip():
                print(result.stderr.strip(), file=sys.stderr)
            sys.exit(f"No new recording started. Run status or journalctl --user -u {UNIT} -n 15 for details.")
        print(f"Background recording started. You can switch apps with Alt+Tab. Keep the field window open and avoid minimizing it.\nVideo: {output}")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 5 and sys.argv[1] == "_record_x11":
            record_x11_window(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
        elif len(sys.argv) == 3 and sys.argv[1] == "_record":
            record(Path(sys.argv[2]))
        else:
            main()
    except (OSError, RuntimeError, GLib.Error, dbus.DBusException, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
