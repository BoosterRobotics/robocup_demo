#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "This script must be sourced: source scripts/internal/k1/setup_booster_env.sh" >&2
  exit 1
fi

prepend_path() {
  local var_name="$1"
  local path_value="$2"
  local current_value="${!var_name:-}"

  [[ -d "$path_value" ]] || return 0

  case ":$current_value:" in
    *":$path_value:"*) ;;
    *)
      if [[ -n "$current_value" ]]; then
        export "$var_name=$path_value:$current_value"
      else
        export "$var_name=$path_value"
      fi
      ;;
  esac
}

if [[ -f /opt/ros/humble/setup.bash ]]; then
  source /opt/ros/humble/setup.bash
else
  echo "warning: /opt/ros/humble/setup.bash not found; ROS2 environment was not sourced" >&2
fi

# booster-robotics-sdk-python builds native extensions that link Fast DDS.
# Some Booster Docker images place those libraries outside the compiler's
# default search paths, so expose them explicitly for compile-time linking.
prepend_path LIBRARY_PATH /usr/local/lib
prepend_path LIBRARY_PATH /opt/ros/humble/lib/x86_64-linux-gnu
prepend_path LIBRARY_PATH /opt/ros/humble/lib
prepend_path LIBRARY_PATH /opt/booster/frame_work/lib

# Runtime library search path for the built extension and ROS2 tools.
prepend_path LD_LIBRARY_PATH /opt/ros/humble/lib/x86_64-linux-gnu
prepend_path LD_LIBRARY_PATH /opt/ros/humble/lib
prepend_path LD_LIBRARY_PATH /opt/booster/frame_work/lib

# Virtual K1 supplies LowState/LowCmd as an existing ROS underlay.
if [[ -f /opt/booster/BoosterRos2Interface/install/setup.bash ]]; then
  source /opt/booster/BoosterRos2Interface/install/setup.bash
fi
