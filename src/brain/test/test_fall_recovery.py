#!/usr/bin/env python3
"""Compile the real BHuman recovery/pose gates against small clock and BT fixtures."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def definition(text, start):
    end = text.index('{', start) + 1
    depth = 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]


def main():
    source_dir = ROOT / 'src/brain/src'
    tree = (source_dir / 'brain_tree_maintenance.cpp').read_text()
    brain = '\n'.join((source_dir / name).read_text()
                      for name in ('brain_actions.cpp', 'brain_world_state.cpp'))
    math = (ROOT / 'src/brain/include/utils/math.h').read_text()
    branch = definition(tree, tree.index('    if (brain->client->usesBHuman()) {',
                                         tree.index('NodeStatus CheckAndStandUp::tick()')))
    start = brain.index('void Brain::syncMotionState()')
    recovery = brain[brain.index('        if (recovery.fresh && recovery.needed)', start):
                     brain.index('        updateFallLocalizationHoldState(recovering);', start)]
    recovery += '        updateFallLocalizationHoldState(recovering);'
    odom = brain[brain.index('    if (!isFallLocalizationHoldActive()) {', brain.index('void Brain::applyOdometry')):
                 brain.index('    geometry_msgs::msg::TransformStamped transform;', brain.index('void Brain::applyOdometry'))]
    defs = '\n'.join(definition(brain, brain.index(f'{ty} Brain::{func}(')) for ty, func in (
        ('bool', 'isTrueFallRecoveryState'), ('bool', 'isFallLocalizationHoldActive'),
        ('bool', 'hasBHumanRecoveryOdometry'), ('bool', 'canResumeBHumanStrategy'),
        ('bool', 'canUseLocalizationFrame'), ('void', 'projectOdometryToField')))
    defs = defs + '\nvoid Brain::applyOdomPose() {\n' + odom + '\n}'
    math_defs = '\n'.join(definition(math, math.index(f'inline void {func}(')) if func == 'transCoord'
                          else definition(math, math.index('inline double toPInPI('))
                          for func in ('toPInPI', 'transCoord'))
    source = r'''
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
@MATH@
enum class NodeStatus { SUCCESS, FAILURE };
enum class RobotRecoveryState { IS_READY, IS_FALLING, HAS_FALLEN, IS_GETTING_UP };
struct Stamp {
    int64_t ns = 0;
    int64_t nanoseconds() const { return ns; }
    double seconds() const { return ns*1e-9; }
    Stamp operator-(const Stamp& other) const { return {ns-other.ns}; }
};
struct Clock { Stamp current{1200000000}; Stamp now() const { return current; } };
struct Pose { double x=0., y=0., theta=0.; };
struct RobotClient {
    struct RecoveryStatus {
        bool fresh=true, needed=false, enabled=true, running=false, ready=true, external_localizing=false;
        std::string phase="idle", runtime_id="motion";
        int attempts=0;
        int64_t completed_stamp_ns=0;
    } recovery;
    bool bhuman=true;
    int requests=0;
    bool usesBHuman() const { return bhuman; }
    RecoveryStatus motionRecovery() const { return recovery; }
    std::string motionFault() const { return {}; }
    int standUp() { ++requests; return 0; }
};
struct Tree {
    bool penalty=false, stopped=false;
    template<class T> T getEntry(const std::string& key) { return key=="gc_is_under_penalty" ? penalty : stopped; }
};
struct Parameter { int value; template<class T> T get_value() const { return value; } };
struct Brain {
    struct Data {
        Stamp timeLastOdom;
        Pose robotPoseToOdom{1., 1., .1}, odomToField{2., 3., .5}, robotPoseToField;
        RobotRecoveryState recoveryState=RobotRecoveryState::IS_READY;
        bool shouldExitRLVisionKick=false, isRecoveryAvailable=false, recoveryPerformed=false;
        int recoveryPerformedRetryCount=0;
    } data_storage;
    Data* data=&data_storage;
    RobotClient storage; RobotClient* client=&storage;
    Tree entries; Tree* tree=&entries; int maximum=2;
    Clock clock;
    std::string odomRuntimeId_="motion";
    bool continuousFieldLocalization=false;
    struct { int clears=0; void clear() { ++clears; } } fieldUkf_;
    bool fallLocalizationHoldActive_=false;
    Pose fallLocalizationHoldPose_, fallLocalizationHoldOdomToField_;
    int64_t bhumanLocalizationAfterNs_=0;
    int reanchors=0;
    const Clock* get_clock() const { return &clock; }
    bool usesContinuousFieldLocalization() const { return continuousFieldLocalization; }
    Parameter get_parameter(const char*) { return {maximum}; }
    void resetBallTracking(const char*) {}
    void updateFallLocalizationHoldState(bool hold) { fallLocalizationHoldActive_=hold; }
    void reanchorFrozenPoseToCurrentOdom(const Pose&) { ++reanchors; }
    bool isTrueFallRecoveryState(RobotRecoveryState state) const;
    bool isFallLocalizationHoldActive() const;
    bool hasBHumanRecoveryOdometry(const RobotClient::RecoveryStatus &recovery);
    bool canResumeBHumanStrategy(const RobotClient::RecoveryStatus &recovery);
    bool canUseLocalizationFrame(int64_t stampNs);
    void projectOdometryToField();
    void applyOdomPose();
    void updateRecovery() {
        const auto previousState = data->recoveryState;
        const bool externalLocalizing = client->recovery.external_localizing;
        const auto recovery = client->motionRecovery();
@RECOVERY@
    }
};
@DEFS@
struct CheckAndStandUp {
    Brain* brain;
    NodeStatus tick() {
@BRANCH@
        return NodeStatus::SUCCESS;
    }
};
int main() {
    Brain b; CheckAndStandUp node{&b};
    auto& recovery = b.storage.recovery;
    assert(node.tick()==NodeStatus::SUCCESS);
    recovery.ready=false;
    assert(node.tick()==NodeStatus::FAILURE);
    recovery.needed=true; recovery.phase="fallen";
    assert(node.tick()==NodeStatus::FAILURE && b.storage.requests==1);
    b.entries.penalty=true; node.tick(); assert(b.storage.requests==1);
    b.entries.penalty=false; b.entries.stopped=true; node.tick(); assert(b.storage.requests==1);
    b.entries.stopped=false; b.maximum=0; node.tick(); assert(b.storage.requests==1);
    b.maximum=2; recovery.phase="bhuman_getup";
    assert(node.tick()==NodeStatus::FAILURE && b.storage.requests==1);
    recovery.phase="failed"; node.tick(); assert(b.storage.requests==1);
    recovery.phase="fallen"; recovery.fresh=false;
    assert(node.tick()==NodeStatus::FAILURE && b.storage.requests==1);
    recovery.fresh=true; recovery.enabled=false;
    node.tick(); assert(b.storage.requests==1);

    for (bool odomFirst : {false, true}) {
        Brain run; CheckAndStandUp gate{&run}; auto& status = run.storage.recovery;
        run.continuousFieldLocalization=odomFirst;
        run.projectOdometryToField();
        const Pose beforeFall=run.data->robotPoseToField;
        status.needed=true; status.ready=false; status.phase="fallen";
        run.updateRecovery();
        assert(!run.canUseLocalizationFrame(1100000000));
        const auto ready = [&] {
            status.needed=false; status.ready=true; status.phase="idle";
            status.completed_stamp_ns=1000000000;
            run.updateRecovery();
        };
        const auto odom = [&] {
            run.data->timeLastOdom={1000000000};
            run.data->robotPoseToOdom.theta += 1.5707963267948966;
            run.applyOdomPose();
        };
        if (odomFirst) odom(); else ready();
        assert(gate.tick()==NodeStatus::FAILURE);
        assert(run.data->robotPoseToField.theta==beforeFall.theta);
        if (odomFirst) ready(); else odom();
        run.odomRuntimeId_="old-runtime";
        run.updateRecovery(); assert(gate.tick()==NodeStatus::FAILURE);
        run.odomRuntimeId_="motion";
        run.updateRecovery();
        assert(gate.tick()==NodeStatus::SUCCESS && run.reanchors==0);
        const Pose after=run.data->robotPoseToField;
        assert(std::abs(after.theta-beforeFall.theta-1.5707963267948966)<1e-9);
        assert(after.x==beforeFall.x && after.y==beforeFall.y);
        run.applyOdomPose(); run.updateRecovery();
        assert(run.data->robotPoseToField.theta==after.theta);
        assert(run.fieldUkf_.clears==(run.continuousFieldLocalization ? 0 : 1));
        assert(!run.canUseLocalizationFrame(999999999) && run.canUseLocalizationFrame(1010000000));
        run.clock.current={1800000000};
        assert(gate.tick()==NodeStatus::FAILURE); // previously valid upright odometry is now stale
    }
    std::cout << "Brain recovery: guarded requests, either DDS arrival order, field yaw applied once, fresh landmarks only\n";
}
'''
    for tag, value in dict(BRANCH=branch, RECOVERY=recovery, DEFS=defs, MATH=math_defs).items():
        source = source.replace(f'@{tag}@', value)
    with tempfile.TemporaryDirectory(prefix='brain-recovery-test-') as directory:
        path = Path(directory)
        (path/'test.cpp').write_text(source)
        subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror', str(path/'test.cpp'), '-o', str(path/'test')], check=True)
        subprocess.run([str(path/'test')], check=True)


if __name__ == '__main__':
    main()
