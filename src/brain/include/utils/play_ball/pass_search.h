#pragma once

#include "utils/play_ball/pass.h"
#include <atomic>
#include <cerrno>
#include <optional>
#include <semaphore.h>
#include <system_error>
#include <thread>

namespace bhuman_play_ball {

// One producer (the strategy tick), one helper, at most one outstanding search.
// The helper owns a copy of the small input vectors: if it is descheduled the
// tick finishes locally and can immediately release its world-state lock.
class PassSearchWorker {
public:
    void start() {
        if (thread_.joinable()) return;
        if (sem_init(&wake_,0,0)!=0) throw std::system_error(errno,std::generic_category());
        try {
            thread_=std::thread([this] { run(); });
        } catch (...) {
            sem_destroy(&wake_);
            throw;
        }
    }

    ~PassSearchWorker() {
        if (!thread_.joinable()) return;
        stop_.store(true,std::memory_order_release);
        sem_post(&wake_);
        thread_.join();
        sem_destroy(&wake_);
    }

    PassDelivery search(Point ball, Mate mate, Field field, const std::vector<Mate>& mates,
                        const std::vector<Point>& rivals, const std::vector<Obstacle>& obstacles,
                        double decay, bool quick, bool fromOwnBox, const Point* old, double oldSpeed,
                        bool restart, const std::vector<PassRisk>& risks) {
        const DeliverySearch search{ball,mate,field,rivals,obstacles,decay,quick,fromOwnBox,restart,risks};
        // Cheap or short searches do not pay for copying a snapshot or waking a thread.
        if (!thread_.joinable() || rivals.size()<3 || distance(ball,mate.position)<2.1 ||
            !idle_.load(std::memory_order_acquire))
            return search.serial(mates,old,oldSpeed);

        const auto targets=search.targets(mates,old);
        rivals_=rivals;
        obstacles_=obstacles;
        risks_=risks;
        targets_=targets;
        search_.emplace(DeliverySearch{ball,mate,field,rivals_,obstacles_,decay,quick,fromOwnBox,restart,risks_});
        front_.store(0,std::memory_order_relaxed);
        ready_.store(targets.count,std::memory_order_relaxed);
        idle_.store(false,std::memory_order_relaxed);
        sem_post(&wake_);

        // Reduce in the original order, including rejection diagnostics and ties.
        // Both threads may reach the same ray. Local results never write the
        // shared array, so even that race requires no wait or shared mutation.
        auto best=search.incumbent(old,oldSpeed);
        for (unsigned i=0;i<targets.count;++i) {
            if (i>=ready_.load(std::memory_order_acquire)) {
                for (;i<targets.count;++i) best.consider(scores_[i]);
                break;
            }
            front_.store(i+1,std::memory_order_relaxed);
            best.consider(search.score(targets.points[i]));
        }
        return best.pass;
    }

private:
    void run() {
        for (;;) {
            while (sem_wait(&wake_)!=0) {
                if (errno!=EINTR) return;
            }
            if (stop_.load(std::memory_order_acquire)) return;
            // sem_post/wait hands off the complete snapshot. Publish only a
            // finished suffix. The caller can reuse the slot after idle=true.
            unsigned i=targets_.count;
            while (i>front_.load(std::memory_order_relaxed)) {
                --i;
                scores_[i]=search_->score(targets_.points[i]);
                ready_.store(i,std::memory_order_release);
            }
            idle_.store(true,std::memory_order_release);
        }
    }

    static_assert(std::atomic<unsigned>::is_always_lock_free && std::atomic<bool>::is_always_lock_free);
    std::atomic<bool> idle_{true}, stop_{false};
    std::atomic<unsigned> ready_{0}, front_{0};
    sem_t wake_;
    std::thread thread_;
    std::vector<Point> rivals_;
    std::vector<Obstacle> obstacles_;
    std::vector<PassRisk> risks_;
    std::optional<DeliverySearch> search_;
    DeliverySearch::Targets targets_;
    std::array<DeliverySearch::Score,DeliverySearch::maxTargets> scores_;
};
}  // namespace bhuman_play_ball
