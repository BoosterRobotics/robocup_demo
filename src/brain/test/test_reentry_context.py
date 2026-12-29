#!/usr/bin/env python3
"""Exercise production reentry context methods across a localization callback race.

Only RobotClient storage and the status callback's handoff are stubbed. Compile
the actual context and request-consumption methods; no ROS or robot IO is used.
"""
from pathlib import Path
import subprocess
import tempfile

from test_visual_kick_exit import block

ROOT = Path(__file__).resolve().parents[3]


def main():
    client = (ROOT / 'src/brain/src/robot_client.cpp').read_text()
    source = r'''
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <string>
struct RobotClient {
    std::mutex motionMutex_;
    bool localizationPending_ = false;
    std::string motionLease_ = "old", reentryContextLease_;
    uint64_t gameRevocations_ = 0, recoveryRevocations_ = 0;
    bool recoveryAllowed_ = false, lastHeartbeatAllowed_ = false;
    std::chrono::steady_clock::time_point recoveryPermissionTime_{};
    void setRecoveryAllowed(bool);
    int64_t reentryGameStampNs_ = 0;
    bool reentryPenalized_ = false, reentryAllowed_ = false, stopPlay_ = false, reentryLocalized_ = false;
    std::chrono::steady_clock::time_point reentryContextTime_{};
    void setReentryContext(int64_t, bool, bool, bool, bool stopPlay = false);
    struct { bool external_localizing = false; } recoveryStatus_;
    bool consumeLocalizationRequest(bool* external = nullptr);
};
@CONTEXT@
@CONSUME@
@RECOVERY@
int main() {
    RobotClient client;
    client.setReentryContext(100, true, true, true);
    assert(client.reentryLocalized_ && client.reentryContextLease_ == "old");

    // Brain tick has just checked pending requests. A status callback now
    // arrives before that tick stores its old odom_calibrated=true context.
    assert(!client.consumeLocalizationRequest());
    client.motionLease_ = "new-localization";
    client.localizationPending_ = true;
    assert(client.reentryContextLease_ != client.motionLease_);
    client.setReentryContext(200, true, true, true);
    assert(client.reentryContextLease_ == "new-localization");
    assert(client.gameRevocations_ == 1);
    assert(!client.reentryLocalized_); // old success cannot authorize this lease
    assert(client.localizationPending_);
    assert(client.reentryGameStampNs_ == 200 && client.reentryPenalized_ && client.reentryAllowed_);
    assert(client.reentryContextTime_.time_since_epoch().count() > 0);

    // Next Brain tick consumes the request and clears odom_calibrated before
    // sending context. It must stay unlocalized until the locator succeeds.
    bool external = true;
    assert(client.consumeLocalizationRequest(&external) && !external);
    assert(!client.consumeLocalizationRequest());
    client.recoveryStatus_.external_localizing = client.localizationPending_ = true;
    assert(client.consumeLocalizationRequest(&external) && external);
    client.setReentryContext(300, true, true, false);
    assert(!client.reentryLocalized_);
    client.setReentryContext(400, true, true, true);
    assert(client.reentryLocalized_);

    // Strategy/release lease changes preserve a valid completed localization.
    client.motionLease_ = "strategy";
    client.setReentryContext(500, false, true, true);
    assert(client.reentryLocalized_ && !client.reentryPenalized_);
    assert(client.reentryContextLease_ == "strategy");
    // A full revoke/re-grant between two publishes still changes the watermark.
    client.setReentryContext(600, false, false, true);
    client.setReentryContext(601, false, true, true);
    assert(client.gameRevocations_ == 2 && client.reentryAllowed_);
    client.setRecoveryAllowed(true);
    client.setRecoveryAllowed(false);
    client.setRecoveryAllowed(true);
    assert(client.recoveryRevocations_ == 1 && client.recoveryAllowed_);
    std::cout << "PASS: late localization status cannot carry old calibration into a new lease; fresh success and release preserved\n";
}
'''
    source = source.replace('@CONTEXT@', block(client, 'void RobotClient::setReentryContext('))
    source = source.replace('@CONSUME@', block(client, 'bool RobotClient::consumeLocalizationRequest('))
    source = source.replace('@RECOVERY@', block(client, 'void RobotClient::setRecoveryAllowed('))
    with tempfile.TemporaryDirectory(prefix='brain-reentry-context-') as directory:
        path = Path(directory)
        (path / 'test.cpp').write_text(source)
        subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-pthread',
                        str(path / 'test.cpp'), '-o', str(path / 'test')], check=True)
        subprocess.run([str(path / 'test')], check=True)


if __name__ == '__main__':
    main()
