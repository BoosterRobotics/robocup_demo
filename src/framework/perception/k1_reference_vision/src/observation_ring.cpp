#include "booster_vision/observation_ring.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace booster_vision {
namespace {
constexpr uint64_t version = 0x4b315649534e0001ULL;
// Match TensorRT kMaxNumOutputBbox: the selected ball is appended last.
constexpr size_t slots = 8, maxObjects = 1000;

// Matched by observation_ring.py. No pointers, vectors or ROS objects cross
// the process boundary. Native little-endian on both x86_64 and aarch64.
struct Object {
    char label[32], color[16];
    double x, y, confidence, radius, covariance[4], stand[4];
    int64_t xmin, ymin, xmax, ymax;
};
struct Frame {
    int64_t captureNs, publishNs;
    uint64_t count;
    Object objects[maxObjects];
};
static_assert(sizeof(Object) == 176 && offsetof(Frame, objects) == 24);
static_assert(std::atomic<uint64_t>::is_always_lock_free);

struct alignas(64) Slot {
    // Sequence 0 is empty. Either side claims the slot for a bounded copy.
    // Neither side spins or waits for a descheduled peer.
    std::atomic<uint64_t> sequence{0};
    Frame frame;
};
constexpr uint64_t busy = UINT64_MAX;
}

struct ObservationRing::Storage {
    uint64_t format = version;
    std::atomic<uint64_t> latest{0};
    Slot ring[slots];
};

std::unique_ptr<ObservationRing> ObservationRing::open(const char* path, bool initialize) {
    const size_t size = sizeof(Storage);
    const int fd = ::open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW | (initialize ? O_CREAT | O_EXCL : 0), 0600);
    if (fd < 0) return {};
    struct stat st{};
    const bool valid = initialize ? posix_fallocate(fd, 0, size) == 0 :
        fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == static_cast<off_t>(size);
    void* mapping = valid ? mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    ::close(fd);
    if (mapping == MAP_FAILED) return {};
    auto* storage = initialize ? new(mapping) Storage{} : static_cast<Storage*>(mapping);
    if (storage->format != version) {
        munmap(mapping, size);
        return {};
    }
    return std::unique_ptr<ObservationRing>(new ObservationRing(storage));
}

ObservationRing::~ObservationRing() { munmap(storage_, sizeof(Storage)); }

void ObservationRing::publish(const vision_interface::msg::Detections& msg, int64_t publishNs) {
    const uint64_t id = storage_->latest.load(std::memory_order_relaxed) + 1;
    auto& slot = storage_->ring[id % slots];
    uint64_t old = slot.sequence.load(std::memory_order_relaxed);
    if (old == busy || !slot.sequence.compare_exchange_strong(old, busy, std::memory_order_acquire)) {
        storage_->latest.store(id, std::memory_order_release);
        return;
    }
    auto& frame = slot.frame;
    frame.captureNs = int64_t(msg.header.stamp.sec) * 1000000000 + msg.header.stamp.nanosec;
    frame.publishNs = publishNs;
    frame.count = 0;
    for (const auto& o : msg.detected_objects) {
        if (frame.count == maxObjects) break;
        if (o.position_projection.size() < 2 || o.label.size() >= sizeof(Object::label) ||
            o.color.size() >= sizeof(Object::color)) continue;
        // We own this slot until the release store. Write numeric fields
        // in place; clear only the fixed strings when reusing a slot.
        auto& out = frame.objects[frame.count];
        std::memset(out.label, 0, sizeof(out.label));
        std::memset(out.color, 0, sizeof(out.color));
        o.label.copy(out.label, o.label.size());
        o.color.copy(out.color, o.color.size());
        out.x = o.position_projection[0];
        out.y = o.position_projection[1];
        out.confidence = o.confidence;
        out.radius = o.target_uv.size() > 2 ? o.target_uv[2] : 0.;
        std::copy_n(o.position_covariance.begin(), 4, out.covariance);
        std::copy_n(o.position_covariance_stand.begin(), 4, out.stand);
        out.xmin = o.xmin;
        out.ymin = o.ymin;
        out.xmax = o.xmax;
        out.ymax = o.ymax;
        const auto finite = [](double x) { return std::isfinite(x); };
        if (finite(out.x) && finite(out.y) && finite(out.confidence) && finite(out.radius) &&
            std::all_of(out.covariance, out.covariance + 4, finite) &&
            std::all_of(out.stand, out.stand + 4, finite))
            ++frame.count;
    }
    slot.sequence.store(id, std::memory_order_release);
    storage_->latest.store(id, std::memory_order_release);
}

int ObservationRing::read(void* output, size_t capacity, uint64_t& skipped) {
    const auto latest = storage_->latest.load(std::memory_order_acquire);
    if (latest == consumed_) return 0;
    if (capacity < sizeof(Frame)*slots) return -1;
    auto* dest = static_cast<char*>(output);
    size_t bytes = 0;
    if (latest - consumed_ > slots) {
        skipped += latest - consumed_ - slots;
        consumed_ = latest - slots;
    }
    while (consumed_ < latest) {
        const auto id = ++consumed_;
        auto& slot = storage_->ring[id % slots];
        auto expected = id;
        if (!slot.sequence.compare_exchange_strong(expected, busy, std::memory_order_acquire)) {
            ++skipped;
            continue;
        }
        const auto size = offsetof(Frame, objects) + std::min<uint64_t>(maxObjects, slot.frame.count)*sizeof(Object);
        std::memcpy(dest + bytes, &slot.frame, size);
        bytes += size;
        slot.sequence.store(id, std::memory_order_release);
    }
    return static_cast<int>(bytes);
}
} // namespace booster_vision

extern "C" {
using booster_vision::ObservationRing;
ObservationRing* k1_frames_open(const char* path, bool initialize) {
    return ObservationRing::open(path, initialize).release();
}
void k1_frames_close(ObservationRing* reader) { delete reader; }
int k1_frames_read(ObservationRing* reader, void* output, size_t capacity, uint64_t* skipped) {
    return reader->read(output, capacity, *skipped);
}
}
