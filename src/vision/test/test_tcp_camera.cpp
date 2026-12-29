#include "booster_vision/tcp_camera.hpp"

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace std::chrono_literals;
using booster_vision::TcpCameraReceiver;
static void Check(bool value) { if (!value) throw std::runtime_error("TCP camera test failed"); }
template<class T> void Put(std::vector<uint8_t> &data, size_t offset, T value) {
    std::memcpy(data.data() + offset, &value, sizeof(value));
}
static void Send(int fd, const std::vector<uint8_t> &bytes, bool fragmented = false) {
    for (size_t offset = 0; offset < bytes.size();) {
        const size_t length = fragmented ? std::min(size_t(7), bytes.size() - offset) : bytes.size() - offset;
        const auto sent = send(fd, bytes.data() + offset, length, MSG_NOSIGNAL);
        Check(sent > 0);
        offset += static_cast<size_t>(sent);
    }
}
static std::vector<uint8_t> Calibration(double fx = 213.0) {
    std::vector<uint8_t> data(498, 0);
    Put(data, 0, uint32_t(0xCA11B42E)); Put(data, 4, uint32_t(490));
    Put(data, 8 + 318, uint16_t(4)); Put(data, 8 + 320, uint16_t(2));
    Put(data, 8 + 322, fx); Put(data, 8 + 330, 214.0);
    Put(data, 8 + 338, 2.0); Put(data, 8 + 346, 1.0);
    return data;
}
static std::vector<uint8_t> Frame(uint8_t channel = 0, uint32_t length = 12) {
    std::vector<uint8_t> data(25 + 12, 123);
    Put(data, 0, uint32_t(0xC0FFEE42)); Put(data, 4, channel);
    Put(data, 5, uint32_t(42)); Put(data, 9, uint64_t(1794400000123456789));
    Put(data, 17, uint16_t(4)); Put(data, 19, uint16_t(2)); Put(data, 21, length);
    return data;
}
static std::vector<uint8_t> StereoCalibration() {
    std::vector<uint8_t> data(8 + 858, 0);
    Put(data, 0, uint32_t(0xCA11B42E)); Put(data, 4, uint32_t(858));
    Put(data, 8, uint16_t(4)); Put(data, 10, uint16_t(2));
    Put(data, 8 + 462, uint16_t(4)); Put(data, 8 + 464, uint16_t(4));
    Put(data, 8 + 530, 213.); Put(data, 8 + 530 + 5*8, 214.);
    Put(data, 8 + 530 + 2*8, 2.); Put(data, 8 + 530 + 6*8, 1.);
    return data;
}
template<class Predicate> void Wait(Predicate predicate) {
    for (int i = 0; i < 300; ++i) {
        if (predicate()) return;
        std::this_thread::sleep_for(10ms);
    }
    Check(false);
}

int main() {
    const int server = socket(AF_INET, SOCK_STREAM, 0);
    Check(server >= 0);
    sockaddr_in address{};
    address.sin_family = AF_INET; address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    Check(bind(server, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0);
    socklen_t size = sizeof(address);
    Check(getsockname(server, reinterpret_cast<sockaddr *>(&address), &size) == 0);
    Check(listen(server, 4) == 0);
    auto accept_client = [&]() {
        pollfd descriptor{server, POLLIN, 0};
        Check(poll(&descriptor, 1, 3000) > 0);
        const int fd = accept(server, nullptr, nullptr);
        Check(fd >= 0); return fd;
    };
    std::atomic<unsigned> count{0}, headers{0}, uncalibrated{0};
    std::atomic<bool> valid{true};
    TcpCameraReceiver receiver("127.0.0.1", ntohs(address.sin_port), [&](TcpCameraReceiver::Frame &&f) {
        if (f.calibration.fx == 0.) {
            if (f.calibration.width != 4 || f.calibration.height != 2) valid = false;
            ++uncalibrated;
            return;
        }
        const std::vector<uint8_t> expected = f.id == 43 ?
            std::vector<uint8_t>{0,1,2,3,4,5,6,7,16,17,18,19} : std::vector<uint8_t>(12, 123);
        if ((f.id != 42 && f.id != 43) || f.timestamp_ns != 1794400000123456789ULL ||
            f.nv12 != expected || f.calibration.fx != 213. ||
            f.calibration.width != 4 || f.calibration.height != 2) valid = false;
        ++count;
    }, [&](const TcpCameraReceiver::Calibration &c) {
        if (c.fx != 213. || c.fy != 214. || c.cx != 2. || c.cy != 1.) valid = false;
        ++headers;
    });
    receiver.Start();
    int fd = accept_client();
    Send(fd, Calibration(), true);
    Wait([&] { return headers == 1; }); // calibration is available before the first image
    Send(fd, Frame(1), true); Send(fd, Frame(), true);
    Wait([&] { return count == 1; });
    // Oversized/wrong NV12 length must disconnect before allocating or delivering.
    Send(fd, Frame(0, 0xffffffff)); close(fd);
    fd = accept_client();
    Send(fd, Frame()); close(fd); // Valid image; don't reuse a previous connection's calibration.
    fd = accept_client();
    Send(fd, Calibration(-1.)); Send(fd, Frame()); close(fd); // Invalid K permits YAML fallback only.
    fd = accept_client();
    Send(fd, Calibration()); Send(fd, Frame());
    Wait([&] { return count == 2; });
    // Stalled peer must reconnect; old calibration cannot be used across sessions.
    const int next = accept_client(); close(fd); fd = next;
    Send(fd, Calibration(), true); Send(fd, Frame(), true);
    Wait([&] { return count == 3; });
    close(fd); fd = accept_client();
    Send(fd, StereoCalibration(), true);
    auto stereo = Frame(0, 24);
    Put(stereo, 5, uint32_t(43)); Put(stereo, 19, uint16_t(4));
    stereo.resize(25 + 24);
    for (unsigned i = 0; i < 24; ++i) stereo[25 + i] = i;
    Send(fd, stereo, true);
    Wait([&] { return count == 4; });
    Send(fd, Frame()); // Single-eye dimensions are invalid on a packed connection.
    close(fd); fd = accept_client();
    Send(fd, Calibration()); Send(fd, Frame());
    Wait([&] { return count == 5; }); // Packing resets with the connection.
    const auto stop_start = std::chrono::steady_clock::now();
    receiver.Stop();
    Check(std::chrono::steady_clock::now() - stop_start < 300ms);
    Check(valid && count == 5 && headers == 5 && uncalibrated == 2 && receiver.GetStats().connections == 7);
    close(fd); close(server);
    std::cout << "TCP camera: fragmented packets, NV12 validation, calibration reset, right-channel skip, reconnect, stalled-peer and shutdown checks passed\n";
}
