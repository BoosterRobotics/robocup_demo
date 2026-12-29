#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace booster_vision {

// B-Human X5 protocol, adapted for the demo's left-camera NV12 pipeline.
// See LICENSE.bhuman. Callbacks only enqueue; inference/publishing run elsewhere.
class TcpCameraReceiver {
public:
    struct Calibration {
        uint16_t width = 0, height = 0;
        double fx = 0, fy = 0, cx = 0, cy = 0;
    };
    struct Frame {
        uint32_t id = 0;
        uint64_t timestamp_ns = 0, connection = 0;
        Calibration calibration;
        std::vector<uint8_t> nv12;
    };
    struct Stats {
        uint64_t frames, connections, errors;
    };
    using Callback = std::function<void(Frame &&)>;
    using CalibrationCallback = std::function<void(const Calibration &)>;

    TcpCameraReceiver(std::string host, uint16_t port, Callback callback, CalibrationCallback on_calibration,
                      bool rotate_180 = false);
    ~TcpCameraReceiver();
    void Start();
    void Stop();
    Stats GetStats() const;

private:
    int Connect();
    bool Read(int fd, void *data, size_t size);
    void Run();
    std::string host_;
    uint16_t port_;
    Callback callback_;
    CalibrationCallback on_calibration_;
    const bool rotate_180_;
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> frames_{0}, connections_{0}, errors_{0};
    std::thread thread_;
};

} // namespace booster_vision
