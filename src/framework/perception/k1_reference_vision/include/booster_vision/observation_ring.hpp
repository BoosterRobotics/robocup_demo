#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include "vision_interface/msg/detections.hpp"

namespace booster_vision {

// Linux K1, one producer and one consumer in a private match directory.
// Eight slots retain recent exposures for the temporal filters, not a FIFO
// that must be drained before the consumer can see the newest measurement.
class ObservationRing {
public:
    static std::unique_ptr<ObservationRing> open(const char* path, bool initialize);
    ~ObservationRing();
    ObservationRing(const ObservationRing&) = delete;
    ObservationRing& operator=(const ObservationRing&) = delete;

    void publish(const vision_interface::msg::Detections& message, int64_t publish_ns);
    int read(void* output, size_t capacity, uint64_t& skipped);

private:
    struct Storage;
    explicit ObservationRing(Storage* storage) : storage_(storage) {}
    Storage* storage_;
    uint64_t consumed_ = 0;
};

} // namespace booster_vision
