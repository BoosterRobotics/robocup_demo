#!/usr/bin/env python3
"""CPU regression of the actual brain exit branches and MotionCore stop timing.

Extract the production methods/branches into a small C++ harness to avoid ROS,
Rerun and hardware dependencies. Only transport, clock and BT infrastructure are
stubbed; neither ACK rules nor timeout handling are reimplemented by the test.
Requires g++, Eigen3 and yaml-cpp; uses the bundled JSON header. No DDS/motor commands.
"""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def block(text, marker):
    start = text.index(marker)
    left = text.index("{", start)
    depth, right = 1, left + 1
    while depth:
        depth += (text[right] == "{") - (text[right] == "}")
        right += 1
    return text[start:right]


def main():
    client = (ROOT / "src/brain/src/robot_client.cpp").read_text()
    client_header = (ROOT / "src/brain/include/robot_client.h").read_text()
    action = (ROOT / "src/brain/src/brain_tree_kick.cpp").read_text().split(
        "NodeStatus RLVisionKick::onRunning()", 1)[1]
    source = r'''
#include <cassert>
#include <chrono>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include "booster_interface/third_party/nlohmann_json/json.hpp"
#include "bhuman_motion/core.hpp"
using std::string;
struct Request { string uuid, header, body; };
struct Publisher {
    std::vector<Request> sent;
    void publish(const Request& request) { sent.push_back(request); }
};
struct RobotClient {
    bool bhuman_ = true, motionReady_ = false, visualActive_ = false;
    bool connected = true;
    int owner = 3, exits = 0, damping = 0;
    mutable std::mutex motionMutex_;
    std::chrono::steady_clock::time_point motionStatusTime_ = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point visualPendingSentTime_{};
    string visualAckId_, visualRequestId_, motionState_ = "stopping", fault;
    string motionLease_ = "l", motionOwner_ = "strategy";
    bool visualPendingStart_ = false;
    std::optional<Request> visualPendingRequest_;
    Publisher transport; Publisher* publisher = &transport;
    bool visualKickAcknowledged(bool active) const;
    void retryVisualKick(bool start);
    @RETRY_EXIT@
    void robocupWalk() {
        ++exits;
        visualRequestId_ = "exit-1";
        visualPendingStart_ = false;
        visualPendingRequest_ = Request{"exit-1", R"({"session":"s","lease":"l","sent_at_ns":1})", R"({"start":false})"};
        visualPendingSentTime_ = std::chrono::steady_clock::now();
    }
    void enterDamping() { ++damping; }
    string motionStatus() const { return motionState_; }
    string motionFault() const { return fault; }
    int motionControlState() const { return owner; }
    bool motionConnected() const { return connected; }
};
@ACK@
@RETRY@
enum class NodeStatus { RUNNING, SUCCESS, FAILURE };
struct Brain {
    RobotClient storage; RobotClient* client = &storage; double time = 0.;
    Brain* get_clock() { return this; }
    double now() const { return time; }
    double msecsSince(double t) const { return time - t; }
};
struct Action {
    Brain storage; Brain* brain = &storage;
    bool _pendingRobocupWalk = false, _isDecelerating = true;
    double _motionRequestTime = 0.; int cleared = 0;
    void recordExitTime() {}
    NodeStatus begin() {
        auto logExit = [](const string&) {};
        @BEGIN@;
        return beginExit("backend ended visual kick");
    }
    NodeStatus tick() {
        auto logExit = [](const string&) {};
        auto clearState = [&] { ++cleared; };
        @PENDING@
        return NodeStatus::FAILURE;
    }
};
struct Policy : bhuman_motion::Policy {
    std::array<float, 13> infer(bhuman_motion::PolicyKind, const std::vector<float>&) override { return {}; }
};
int main(int argc, char** argv) {
    assert(argc == 2);
    // Reproduce a real independent stop that outlasts the former deadline.
    Policy policy;
    bhuman_motion::MotionCore core(bhuman_motion::Config::load(argv[1]), policy);
    bhuman_motion::Sensors sensors; sensors.time = 10.;
    for (int j : {10,16}) { sensors.q[j] = -.2f; sensors.q[j+3] = .4f; sensors.q[j+4] = -.25f; }
    core.observe(sensors); core.start(10.);
    for (int i = 1; i <= 250; ++i) core.step(10.+i*.02, {2.f,0.f,0.f}, false, 0, 0);
    for (int i = 1; i <= 125; ++i) core.step(15.+i*.02, Eigen::Vector3f::Zero(), false, 0, 0);
    assert(core.output().walking);

    Action stopped;
    assert(stopped.begin() == NodeStatus::RUNNING);
    assert(!stopped._isDecelerating && stopped.brain->client->exits == 1);
    stopped.begin();
    assert(stopped.brain->client->exits == 1);
    stopped.brain->time = 2600.;
    stopped.brain->client->visualAckId_ = "exit-1";
    assert(!stopped.brain->client->motionReady_);
    assert(stopped.tick() == NodeStatus::SUCCESS); // still stopping, session closed
    assert(stopped.cleared == 1 && stopped.brain->client->damping == 0);

    // Missing ACKs must neither be treated as success nor request damping after
    // 2.5 s. Retries keep the UUID/lease/body, refreshing only the transport age.
    Action delayed;
    delayed.begin();
    for (double t : {600., 2600., 6000., 30000.}) {
        delayed.brain->client->visualPendingSentTime_ = std::chrono::steady_clock::now() - std::chrono::seconds(1);
        delayed.brain->time = t;
        assert(delayed.tick() == NodeStatus::RUNNING);
        assert(delayed.brain->client->damping == 0);
    }
    const auto& sent = delayed.brain->client->transport.sent;
    assert(sent.size() == 4);
    for (const auto& message : sent) {
        const auto header = nlohmann::json::parse(message.header);
        assert(message.uuid == "exit-1" && header["session"] == "s" && header["lease"] == "l");
        assert(header["sent_at_ns"].get<int64_t>() > 1);
        assert(!nlohmann::json::parse(message.body)["start"].get<bool>());
    }
    auto& c = *delayed.brain->client;
    c.visualAckId_ = "old-exit";
    assert(!c.visualKickAcknowledged(false));
    c.visualAckId_ = c.visualRequestId_;
    c.visualActive_ = true;
    assert(!c.visualKickAcknowledged(false));
    assert(!c.visualKickAcknowledged(true)); // entry readiness is still required
    c.motionReady_ = true;
    assert(c.visualKickAcknowledged(true));
    c.visualActive_ = false;
    c.motionStatusTime_ = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    assert(!c.visualKickAcknowledged(false));
    c.motionStatusTime_ = std::chrono::steady_clock::now();
    assert(delayed.tick() == NodeStatus::SUCCESS);
    c.visualRequestId_ = "new-start";
    c.retryVisualKickExit();
    assert(sent.size() == 4); // obsolete cancellation is never retransmitted

    // A cancellation sent during halt can be retransmitted by the client
    // without any further behavior-tree ticks, but only under its live lease.
    RobotClient halted;
    halted.robocupWalk();
    halted.retryVisualKickExit();
    assert(halted.transport.sent.empty()); // avoid immediately repeating it
    halted.visualPendingSentTime_ -= std::chrono::seconds(1);
    halted.motionOwner_ = "manual";
    halted.retryVisualKickExit();
    assert(halted.transport.sent.empty());
    halted.motionOwner_ = "strategy";
    halted.motionStatusTime_ -= std::chrono::seconds(1);
    halted.retryVisualKickExit();
    assert(halted.transport.sent.empty()); // stale ownership does not authorize a retry
    halted.motionStatusTime_ = std::chrono::steady_clock::now();
    halted.retryVisualKick(true);
    assert(halted.transport.sent.empty()); // a start retry cannot send a pending cancellation
    halted.retryVisualKickExit();
    assert(halted.transport.sent.size() == 1 && halted.transport.sent.front().uuid == "exit-1");

    for (bool fault : {false, true}) {
        Action interrupted; interrupted.begin();
        if (fault) interrupted.brain->client->fault = "fall_detected";
        else interrupted.brain->client->owner = 1;
        assert(interrupted.tick() == NodeStatus::FAILURE);
        assert(!interrupted._pendingRobocupWalk && interrupted.brain->client->damping == 0);
    }
    std::cout << "PASS: independent stop ACK, no exit deadline/damping, same-ID retry, stale/mismatched ACK rejection, entry readiness, fault/handoff\n";
}
'''
    for key, value in {
        "@ACK@": block(client, "bool RobotClient::visualKickAcknowledged("),
        "@RETRY@": block(client, "void RobotClient::retryVisualKick("),
        "@RETRY_EXIT@": block(client_header, "void retryVisualKickExit("),
        "@BEGIN@": block(action, "auto beginExit ="),
        "@PENDING@": block(action, "if (_pendingRobocupWalk)"),
    }.items():
        source = source.replace(key, value)
    with tempfile.TemporaryDirectory(prefix="visual-kick-exit-") as directory:
        source_file = Path(directory) / "test.cpp"
        binary = Path(directory) / "test"
        source_file.write_text(source)
        motion = ROOT / "src/bhuman_motion"
        subprocess.run([
            "g++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-pthread",
            "-I", str(motion / "include"),
            "-I", str(ROOT / "src/robocup_common/include"), "-I/usr/include/eigen3",
            "-I", str(ROOT / "src/booster_ros2_interface/include/booster_interface"), str(source_file),
            str(motion / "src/core.cpp"), str(motion / "src/config.cpp"),
            "-lyaml-cpp", "-o", str(binary),
        ], check=True)
        subprocess.run([str(binary), str(motion / "config/k1.yaml")], check=True)


if __name__ == "__main__":
    main()
