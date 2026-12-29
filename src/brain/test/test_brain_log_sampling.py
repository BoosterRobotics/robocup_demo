#!/usr/bin/env python3
"""Exercise the production BrainLog templates with only ROS/Rerun transport stubbed."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

RERUN = r'''
#pragma once
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <sys/types.h>
namespace rerun {
struct TextLogLevel {
    std::string value;
    const char *c_str() const { return value.c_str(); }
};
struct TextLog { std::string text; std::optional<TextLogLevel> level; };
struct Scalar { double value; };
struct EncodedImage {};
struct Clear {};
struct LineStrip2D {};
struct Points2D {};
inline std::map<std::string, int> writes;
struct RecordingStream {
    explicit RecordingStream(const char *) {}
    template <typename... T> void log(std::string_view path, const T &...) const {
        ++writes[std::string(path)];
    }
};
}
'''

HARNESS = r'''
#include "brain_log.h"
#include <iostream>
#include <stdexcept>
struct Brain { bool enabled; };
BrainLog::BrainLog(Brain *b) : brain(b), enable_log_file(b->enabled), log_tcp("tcp"), log_file("file") {}
static void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
int main() {
    Brain brain{true}; BrainLog log(&brain);
    check(log.debugDue("/debug/angles") && log.debugDue("debug/angles"), "checking a path must not consume its sample");
    for (int i=0; i<10; ++i) {
        log.log("debug/angles", rerun::TextLog{"changing " + std::to_string(i), {}});
        log.log("performance/tick", rerun::Scalar{double(i)});
        log.log("image/img", rerun::EncodedImage{});
        log.log("depth/depth_points", rerun::Points2D{});
    }
    for (const auto *path : {"debug/angles", "performance/tick", "image/img", "depth/depth_points"})
        check(rerun::writes[path] == 1, "ordinary records must not reach sink at full rate");
    log.log("/debug/angles", rerun::TextLog{"another", {}});
    check(!log.debugDue("/debug/angles"), "skip formatting after an ordinary sample");
    check(rerun::writes["debug/angles"] == 1, "leading slash must not bypass limiter");
    log.log("field/objects", rerun::Points2D{});
    log.log("field/objects", rerun::Clear{});
    log.log("field/objects", rerun::Clear{});
    log.log("field/objects", rerun::Points2D{});
    check(rerun::writes["field/objects"] == 3, "clear and restore must both be recorded");
    for (const auto *level : {"WARN", "ERROR", "CRITICAL"}) {
        log.log("debug/angles", rerun::TextLog{"problem", rerun::TextLogLevel{level}});
    }
    check(rerun::writes["debug/angles"] == 4, "severity events must bypass ordinary text cap");
    for (int i=0; i<3; ++i) {
        log.log("debug/RLVisionKick", rerun::TextLog{"transition", {}});
        log.log("error/communication", rerun::TextLog{"failed", {}});
        log.log("/locate/line/success", rerun::TextLog{"localized", {}});
        log.logEvent("custom/event", rerun::TextLog{"event", {}});
    }
    for (const auto *path : {"debug/RLVisionKick", "error/communication", "locate/line/success", "custom/event"})
        check(rerun::writes[path] == 3, "events must not be sampled");
    log.logState("event/decision", "chase", rerun::TextLog{"chase", {}});
    log.logState("event/decision", "chase", rerun::TextLog{"same", {}});
    log.logState("event/decision", "kick", rerun::TextLog{"kick", {}});
    check(rerun::writes["event/decision"] == 2, "preserve changes and limit stable state");
    Brain disabled{false}; BrainLog off(&disabled);
    check(!off.debugDue("debug/angles"), "disabled logging must also skip formatting");
    off.log("disabled", rerun::Points2D{});
    off.logEvent("disabled", rerun::TextLog{"event", {}});
    off.logState("disabled", "changed", rerun::TextLog{"state", {}});
    check(rerun::writes["disabled"] == 0, "disabled logging must not emit even events");
    std::cout << "PASS: real BrainLog templates preserve critical events and throttle all record types\n";
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix="brain-log-sampling-") as directory:
        work = Path(directory)
        (work / "rclcpp").mkdir()
        (work / "rclcpp/rclcpp.hpp").write_text("#pragma once\nnamespace rclcpp { struct Time {}; }\n")
        (work / "rerun.hpp").write_text(RERUN)
        (work / "test.cpp").write_text(HARNESS)
        binary = work / "test"
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                        "-I" + str(work), "-I" + str(ROOT / "include"), str(work / "test.cpp"),
                        "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    main()
