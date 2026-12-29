// Protocol derived from BHumanCodeRelease/Util/X5Camera/include/cam_stream_receiver.cpp.
// Copyright (c) 2026 B-Human. See ../LICENSE.bhuman.
#include "booster_vision/tcp_camera.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace booster_vision {
namespace {
using Clock = std::chrono::steady_clock;
constexpr uint32_t kFrameMagic = 0xC0FFEE42u;
constexpr uint32_t kCalibMagic = 0xCA11B42Eu;
constexpr uint32_t kMaxPayload = 4u * 1024u * 1024u;
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "X5 protocol is little endian");

#pragma pack(push, 1)
struct FrameBody {
    uint8_t channel;
    uint32_t id;
    uint64_t timestamp_ns;
    uint16_t width, height;
    uint32_t length;
};
struct CalibPayload {
    uint16_t width, height;
    char distortion_model[24];
    uint8_t d_num_l, d_num_r;
    double l_fx, l_fy, l_cx, l_cy, l_d[8];
    double r_fx, r_fy, r_cx, r_cy, r_d[8];
    double R[9], T[3];
    uint16_t capture_width, capture_height;
    double rect_fx, rect_fy, rect_cx, rect_cy, rect_baseline, Q[16];
};
// Factory X5 CameraInfo packet for a vertically stacked, rectified NV12 pair.
// Keep unused calibration matrices opaque; P_left describes the delivered image.
struct PackedStereoCalibration {
    uint16_t eye_width, eye_height;
    char distortion_model[24];
    uint8_t left_distortion_count, right_distortion_count;
    uint8_t camera_parameters[432];
    uint16_t packed_width, packed_height;
    double rectified_intrinsics[8], p_left[12], p_right[12], baseline, Q[16];
};
#pragma pack(pop)
static_assert(sizeof(FrameBody) == 21);
static_assert(sizeof(CalibPayload) == 490);
static_assert(sizeof(PackedStereoCalibration) == 858);

void RotateNV12(TcpCameraReceiver::Frame &frame) {
    // Rotate the luma and chroma planes separately, keeping each U,V pair intact.
    auto &data = frame.nv12;
    const size_t pixels = size_t(frame.calibration.width) * frame.calibration.height;
    std::reverse(data.begin(), data.begin() + pixels);
    for (size_t i = pixels, j = data.size() - 2; i < j; i += 2, j -= 2) {
        std::swap(data[i], data[j]);
        std::swap(data[i + 1], data[j + 1]);
    }
}
}

TcpCameraReceiver::TcpCameraReceiver(std::string host, uint16_t port, Callback callback,
                                     CalibrationCallback on_calibration, bool rotate_180)
    : host_(std::move(host)), port_(port), callback_(std::move(callback)),
      on_calibration_(std::move(on_calibration)), rotate_180_(rotate_180) {
    in_addr address{};
    if (!port_ || inet_pton(AF_INET, host_.c_str(), &address) != 1 || !callback_)
        throw std::invalid_argument("TCP camera requires an IPv4 address, port and callback");
}
TcpCameraReceiver::~TcpCameraReceiver() { Stop(); }
void TcpCameraReceiver::Start() {
    if (running_.exchange(true)) return;
    try { thread_ = std::thread(&TcpCameraReceiver::Run, this); }
    catch (...) { running_ = false; throw; }
}
void TcpCameraReceiver::Stop() {
    running_ = false;
    if (thread_.joinable()) thread_.join();
}
TcpCameraReceiver::Stats TcpCameraReceiver::GetStats() const {
    return {frames_.load(), connections_.load(), errors_.load()};
}

int TcpCameraReceiver::Connect() {
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) return -1;
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port_);
    inet_pton(AF_INET, host_.c_str(), &address.sin_addr);
    bool connected = connect(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0;
    if (!connected && errno == EINPROGRESS) {
        const auto deadline = Clock::now() + std::chrono::seconds(1);
        while (running_ && Clock::now() < deadline) {
            pollfd descriptor{fd, POLLOUT, 0};
            const int result = poll(&descriptor, 1, 100);
            if (result < 0 && errno == EINTR) continue;
            if (result < 0) break;
            if (result == 0) continue;
            int error = 0;
            socklen_t length = sizeof(error);
            connected = getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &length) == 0 && error == 0;
            break;
        }
    }
    if (!connected || !running_) { close(fd); return -1; }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    return fd;
}

bool TcpCameraReceiver::Read(int fd, void *data, size_t size) {
    auto *bytes = static_cast<uint8_t *>(data);
    // Absolute deadline: even a peer sending one byte at a time cannot stall shutdown/reconnect.
    const auto deadline = Clock::now() + std::chrono::seconds(1);
    while (size && running_ && Clock::now() < deadline) {
        const auto count = recv(fd, bytes, size, 0);
        if (count > 0) { bytes += count; size -= count; continue; }
        if (count == 0) return false;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;
        pollfd descriptor{fd, POLLIN, 0};
        if (poll(&descriptor, 1, 100) < 0 && errno != EINTR) return false;
    }
    return size == 0 && running_;
}

void TcpCameraReceiver::Run() {
    while (running_) {
        const int fd = Connect();
        if (fd >= 0) {
            const auto connection = ++connections_;
            Calibration calibration{}; // Never reuse calibration after reconnecting.
            std::vector<uint8_t> wire_buffer;
            bool packed_stereo = false;
            bool calibrated = false;
            try {
                while (running_) {
                    uint32_t magic = 0;
                    if (!Read(fd, &magic, sizeof(magic))) break;
                    if (magic == kCalibMagic) {
                        uint32_t length = 0;
                        if (!Read(fd, &length, sizeof(length))) break;
                        packed_stereo = length == sizeof(PackedStereoCalibration);
                        if (packed_stereo) {
                            PackedStereoCalibration p{};
                            if (!Read(fd, &p, sizeof(p)) || p.left_distortion_count != 0 ||
                                p.packed_width != p.eye_width || p.packed_height != 2u * p.eye_height) break;
                            calibration = {p.eye_width, p.eye_height,
                                p.p_left[0], p.p_left[5], p.p_left[2], p.p_left[6]};
                        } else if (length == sizeof(CalibPayload)) {
                            CalibPayload p{};
                            if (!Read(fd, &p, sizeof(p))) break;
                            calibration = {p.capture_width, p.capture_height,
                                p.rect_fx, p.rect_fy, p.rect_cx, p.rect_cy};
                        } else break;
                        if (rotate_180_) {
                            // Intrinsics must refer to the same pixels as detection and forwarded CameraInfo.
                            calibration.cx = calibration.width - 1 - calibration.cx;
                            calibration.cy = calibration.height - 1 - calibration.cy;
                        }
                        const auto &c = calibration;
                        calibrated = c.width > 0 && c.height > 0 && !(c.width % 2) && !(c.height % 2) &&
                            std::isfinite(c.fx) && std::isfinite(c.fy) && std::isfinite(c.cx) &&
                            std::isfinite(c.cy) && c.fx > 0 && c.fy > 0;
                        if (packed_stereo && !calibrated) break;
                        if (calibrated) on_calibration_(c);
                    } else if (magic == kFrameMagic) {
                        FrameBody body{};
                        if (!Read(fd, &body, sizeof(body))) break;
                        const uint64_t expected = uint64_t(body.width) * body.height * 3 / 2;
                        if (!body.width || !body.height || body.width % 2 || body.height % 2 || body.channel > 1 ||
                            (calibrated && (body.width != calibration.width ||
                                body.height != (packed_stereo ? 2u : 1u) * calibration.height)) ||
                            body.length != expected ||
                            body.length > kMaxPayload || body.timestamp_ns == 0) break;
                        if (body.channel == 1) {
                            wire_buffer.resize(body.length);
                            if (!Read(fd, wire_buffer.data(), wire_buffer.size())) break;
                            continue;
                        }
                        Frame frame;
                        frame.id = body.id;
                        frame.timestamp_ns = body.timestamp_ns;
                        frame.connection = connection;
                        frame.calibration = calibrated ? calibration : Calibration{body.width, body.height};
                        if (packed_stereo) {
                            wire_buffer.resize(body.length);
                            if (!Read(fd, wire_buffer.data(), wire_buffer.size())) break;
                            // Wire planes: left Y, right Y, left UV, right UV.
                            const size_t pixels = size_t(calibration.width) * calibration.height;
                            frame.nv12.resize(pixels + pixels / 2);
                            std::memcpy(frame.nv12.data(), wire_buffer.data(), pixels);
                            std::memcpy(frame.nv12.data() + pixels, wire_buffer.data() + 2 * pixels, pixels / 2);
                        } else {
                            frame.nv12.resize(body.length);
                            if (!Read(fd, frame.nv12.data(), frame.nv12.size())) break;
                        }
                        if (rotate_180_) RotateNV12(frame);
                        ++frames_;
                        callback_(std::move(frame));
                    } else {
                        break;
                    }
                }
            } catch (const std::exception &error) {
                std::fprintf(stderr, "[TCP Camera] callback failed: %s\n", error.what());
            }
            close(fd);
        }
        if (running_) {
            ++errors_;
            // Rate-limit retries; diagnostics are emitted by vision's 5 s timer.
            for (int i = 0; i < 5 && running_; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
}
} // namespace booster_vision
