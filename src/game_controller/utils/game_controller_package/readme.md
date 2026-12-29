# Standalone GameController and joystick services

The [normal demo](../../../../README.md) launches its own receiver. Use this
package only when the receiver and joystick must run independently of the
demo. Two receivers cannot own the same UDP port. Stop the standalone services
before starting the supervised demo.

## Run a single receiver

From a built workspace, source ROS 2 Humble and the overlay, then set the
address to the referee's **sender IPv4 address**.

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch game_controller launch.py gc_ip:=192.168.30.236 port:=3838
```

The example shows the standalone defaults. The launch file accepts one sender
and validates the port range (1 to 65535). Running `game_controller_node`
directly disables sender filtering by default. In a separate sourced terminal,
check the published state with `ros2 topic echo /robocup/game_controller`.
The receiver decodes legacy Humanoid and v20 packets. Set the brain's
`game_control_ip` to the same address for return traffic when launching it
separately. The supervised demo uses `gc_ip` for both directions.

## Build the optional installer

Build on the target architecture with only the ROS 2 Humble underlay sourced.
Review [the Fast DDS interface list](service/fastdds.xml) on each robot before
packaging. Its non-loopback address must match a local network interface.

Run these commands from the repository root. They stage a separate, relocatable
install tree and create a self-extracting archive with `makeself`.

```bash
source /opt/ros/humble/setup.bash
work=$(mktemp -d)
bundle="$work/game_controller_package"
mkdir -p "$bundle"
cp -R src/game_controller/utils/game_controller_package/{install.sh,service} "$bundle/"
colcon build --packages-up-to game_controller \
  --build-base "$work/build" --install-base "$bundle/install"
makeself "$bundle" "$work/game_controller.run" "Booster GameController" ./install.sh
printf 'Installer written to %s\n' "$work/game_controller.run"
```

## Install and operate

On a systemd robot with ROS 2 Humble, `joy`, and a `booster` account with
joystick device access, run the trusted installer as a user with sudo access.
The installer replaces **both** `/opt/robocup/install` and
`/opt/robocup/service` and enables two services. It prints the backup directory
under `/opt/robocup/.previous.*` before moving any existing files. Record this
path for recovery. The service units wait 30 seconds at startup.

Use `sudo systemctl edit robocup_game_controller.service` for a local override.

```ini
[Service]
Environment=GC_IP=192.168.30.236
Environment=GC_PORT=3838
```

```bash
sudo systemctl restart robocup_game_controller.service
systemctl status robocup_game_controller.service robocup_joystick.service
journalctl -u robocup_game_controller.service -n 50
sudo systemctl disable --now robocup_game_controller.service robocup_joystick.service
```

To roll back, stop both services, move the current installation aside and
restore the saved `install` and `service` directories to `/opt/robocup`.
Restore saved unit files to `/etc/systemd/system`, run
`sudo systemctl daemon-reload`, then re-enable only the services you need.
