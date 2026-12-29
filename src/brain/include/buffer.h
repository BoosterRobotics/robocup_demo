#ifndef BUFFER_H
#define BUFFER_H

#include <vector>
#include <mutex>
#include <rclcpp/rclcpp.hpp>

template<typename T>
class Buffer {
public:
    // Bound the number of stored samples.
    Buffer(size_t max_size) : max_size_(max_size) {}

    // Append a sample with the current time.
    void add(const T& data) {
        add(data, rclcpp::Clock().now());
    }

    // Append a sample with an explicit timestamp.
    void add(const T& data, const rclcpp::Time& timestamp) {
        std::lock_guard<std::mutex> lock(mutex_);
        // Evict the oldest sample when full.
        if(data_.size() >= max_size_) {
            data_.erase(data_.begin());
            timestamps_.erase(timestamps_.begin());
        }
        
        data_.push_back(data);
        timestamps_.push_back(timestamp);
    }

    // Read a sample by index.
    T get(size_t index) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if(index >= data_.size()) {
            throw std::out_of_range("Sample index out of range");
        }
        return data_[index];
    }
    
    // Return the closest sample and its timestamp.
    bool get_nearest(const rclcpp::Time& target_time, T& data_out, rclcpp::Time& time_out) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if(data_.empty()) {
            return false;
        }

        size_t nearest_idx = 0;
        auto min_diff = std::abs((timestamps_[0] - target_time).nanoseconds());

        // Search all timestamps for the nearest match.
        for(size_t i = 1; i < timestamps_.size(); ++i) {
            auto diff = std::abs((timestamps_[i] - target_time).nanoseconds());
            if(diff < min_diff) {
                min_diff = diff;
                nearest_idx = i;
            }
        }

        data_out = data_[nearest_idx];
        time_out = timestamps_[nearest_idx];
        return true;
    }

    // Read the timestamp at a given index.
    rclcpp::Time get_timestamp(size_t index) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if(index >= timestamps_.size()) {
            throw std::out_of_range("Timestamp index out of range");
        }
        return timestamps_[index];
    }

    // Return the current sample count.
    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return data_.size();
    }

    // Discard all samples and timestamps.
    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        data_.clear();
        timestamps_.clear();
    }

private:
    std::vector<T> data_;                    // Stored samples.
    std::vector<rclcpp::Time> timestamps_;   // One timestamp per sample.
    const size_t max_size_;                  // Capacity in samples.
    mutable std::mutex mutex_;               // Protect both vectors together.
};

#endif // BUFFER_H
