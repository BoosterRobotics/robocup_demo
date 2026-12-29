#!/usr/bin/env bash
# Start a standalone ROS 2 RealSense publisher. The main demo has its own camera transport.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
preview=false
for argument in "$@"; do
    case "$argument" in
        --help|-h)
            echo "Usage: start_realsense.sh [ROS launch arguments...]"
            echo "Start RealSense in the background. Use --show-args to inspect launch settings."
            echo "Set ROBOCUP_REALSENSE_SETUP to the camera workspace setup.bash."
            exit 0
            ;;
        --show-args|--show-arguments|--print|--print-description) preview=true ;;
        -?*)
            # ros2 launch accepts combined short flags such as -ds and -dp.
            if [[ $argument =~ ^-[adnps]+$ && $argument == *[ps]* ]]; then preview=true; fi
            ;;
    esac
done
setup=${ROBOCUP_REALSENSE_SETUP:-"$HOME/ThirdParty/realsense-ros/install/setup.bash"}
if [[ -z ${ROBOCUP_REALSENSE_SETUP:-} && ! -f "$setup" ]]; then
    setup=${ROBOCUP_ROS_SETUP:-/opt/ros/humble/setup.bash}
fi
if [[ ! -f "$setup" ]]; then
    echo "RealSense setup not found: $setup. Set ROBOCUP_REALSENSE_SETUP." >&2
    exit 1
fi
source "$setup"
set -u
ros2 pkg prefix realsense2_camera >/dev/null
launch=(ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true "$@")
if [[ "$preview" == true ]]; then
    exec "${launch[@]}"
fi
mkdir -p log
pid_file=log/realsense.pid
log_file=log/realsense_log
if [[ -s "$pid_file" ]]; then
    pid=$(<"$pid_file")
    if [[ "$pid" =~ ^[1-9][0-9]*$ ]] && kill -0 "$pid" 2>/dev/null; then
        echo "PID $pid in $pid_file is still running. Check it before restarting." >&2
        exit 1
    fi
    rm -f "$pid_file"
fi

printf '\n--- RealSense start %s ---\n' "$(date -Is)" >> "$log_file"
nohup "${launch[@]}" \
    </dev/null >> "$log_file" 2>&1 &
pid=$!
sleep 1
if ! kill -0 "$pid" 2>/dev/null; then
    echo "RealSense exited during startup. See $PWD/$log_file." >&2
    wait "$pid" || exit $?
    exit 1
fi
echo "$pid" > "$pid_file"
echo "RealSense launch PID $pid. Check camera readiness in $PWD/$log_file."
echo "Stop this launcher with kill -TERM $pid."
