#!/bin/sh
# Install the optional, standalone GameController and joystick services.
set -eu

usage() {
    printf '%s\n' \
        "Usage: ${0##*/} [-h|--help]" \
        "With no arguments, replace /opt/robocup/install and /opt/robocup/service," \
        "then enable and start the GameController and joystick systemd services." \
        "Requires a built package, ROS 2 Humble, joy, the booster account and sudo."
}

if [ "$#" -gt 0 ]; then
    if [ "$#" -eq 1 ] && { [ "$1" = -h ] || [ "$1" = --help ]; }; then
        usage
        exit 0
    fi
    usage >&2
    exit 2
fi

package=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
prefix=/opt/robocup
units=/etc/systemd/system
controller=robocup_game_controller.service
joystick=robocup_joystick.service

for path in install/setup.bash service/fastdds.xml service/start_game_controller.sh \
            service/start_joystick.sh "service/$controller" "service/$joystick"; do
    if [ ! -f "$package/$path" ]; then
        echo "Missing $path. Build and package the standalone workspace first." >&2
        exit 1
    fi
done
if [ ! -x "$package/install/game_controller/lib/game_controller/game_controller_node" ] &&
   [ ! -x "$package/install/lib/game_controller/game_controller_node" ]; then
    echo "The package does not contain a runnable game_controller_node." >&2
    exit 1
fi
if [ ! -r /opt/ros/humble/setup.bash ] || ! id booster >/dev/null 2>&1; then
    echo "These services require ROS 2 Humble and the booster user." >&2
    exit 1
fi

# Stage on the destination filesystem so a failed or incomplete copy cannot
# displace the running installation.
sudo install -d -m 0755 "$prefix"
stage=$(sudo mktemp -d "$prefix/.staging.XXXXXXXX")
echo "Staging files in $stage"
sudo cp -a --no-preserve=ownership "$package/install" "$package/service" "$stage/"
sudo chmod -R go-w "$stage/install" "$stage/service"

backup=$(sudo mktemp -d "$prefix/.previous.XXXXXXXX")
echo "Keeping the previous installation in $backup"
for unit in "$controller" "$joystick"; do
    if [ -f "$units/$unit" ]; then
        sudo cp -a "$units/$unit" "$backup/"
    fi
    if systemctl is-active --quiet "$unit"; then
        sudo systemctl stop "$unit"
    fi
done

for path in install service; do
    if [ -e "$prefix/$path" ] || [ -L "$prefix/$path" ]; then
        sudo mv "$prefix/$path" "$backup/"
    fi
    sudo mv "$stage/$path" "$prefix/"
done
sudo rmdir "$stage"
sudo install -m 0644 "$prefix/service/$controller" "$prefix/service/$joystick" "$units/"
sudo systemctl daemon-reload
sudo systemctl enable --now "$controller" "$joystick"
echo "Installed GameController and joystick services."
