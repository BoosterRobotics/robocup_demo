#include "booster_vision/base/latest_frame_queue.hpp"

#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

using Queue = booster_vision::LatestFrameQueue<int>;
using namespace std::chrono_literals;
void Check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

int main() {
    Queue queue;
    Queue::Frame frame{};
    queue.Push(1);
    Check(queue.Wait(frame), "first frame missing");
    auto deadline = Queue::Clock::now() + 50ms;
    // Arrivals during the pacing wait must replace the held frame, without
    // waking the consumer early or changing the frame's capture/arrival time.
    const auto newest_received = Queue::Clock::now();
    auto producer = std::async(std::launch::async, [&] {
        std::this_thread::sleep_for(5ms);
        queue.Push(2);
        queue.Push(3, newest_received);
    });
    Check(queue.WaitLatestUntil(frame, deadline), "wait stopped unexpectedly");
    producer.get();
    Check(Queue::Clock::now() >= deadline, "published earlier than limit");
    Check(frame.value == 3 && frame.received == newest_received, "must select latest after waiting");
    const auto counts = queue.TakeCounts();
    Check(counts.received == 3 && counts.superseded == 2, "skipped-frame accounting incorrect");

    // A delayed publisher may immediately take the latest frame once, with
    // no backlog of historical frames to replay in a burst.
    queue.Push(4); queue.Push(5);
    Check(queue.Wait(frame), "late frame missing");
    Check(queue.WaitLatestUntil(frame, Queue::Clock::now() - 1s) && frame.value == 5,
          "past deadline failed");
    auto empty_wait = std::async(std::launch::async, [&] { return queue.Wait(frame); });
    Check(empty_wait.wait_for(20ms) == std::future_status::timeout, "duplicated an already consumed frame");
    queue.Stop();
    Check(!empty_wait.get(), "Stop failed to wake empty queue");

    // Shutdown must interrupt pacing, even with a very low configured rate.
    Queue stopping;
    stopping.Push(1);
    Check(stopping.Wait(frame), "shutdown frame missing");
    auto pacing_wait = std::async(std::launch::async, [&] {
        return stopping.WaitLatestUntil(frame, Queue::Clock::now() + 10s);
    });
    std::this_thread::sleep_for(10ms);
    stopping.Stop();
    Check(pacing_wait.wait_for(1s) == std::future_status::ready && !pacing_wait.get(),
          "Stop failed to interrupt pacing");
    std::cout << "PASS: publication deadline, newest frame, preserved timestamp, skip counts, no replay, interruptible shutdown\n";
}
