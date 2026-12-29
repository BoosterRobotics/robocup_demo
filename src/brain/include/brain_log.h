#pragma once

#include <string>
#include <string_view>
#include <type_traits>
#include <rerun.hpp>
#include "types.h"
#include "utils/log_rate_limiter.h"


class Brain; // Forward declaration.

using namespace std;

/**
 * @brief Manage Rerun recordings and streams.
 * Keep reusable logging helpers here.
 */
class BrainLog
{
public:
    /**
     * Logging stays disabled until initialization.
     */
    BrainLog(Brain *argBrain);

    // Initialize Rerun outputs.
    void prepare();

    // Record static geometry such as the field lines.
    void logStatics();

    // Use the current time.
    void setTimeNow();

    // Set an explicit timeline position.
    void setTimeSeconds(double seconds);

    bool enabled() const { return enable_log_tcp || enable_log_file; }

    // Non-consuming check before image encoding / geometry construction.
    bool visualDue(std::string_view path) const;
    bool debugDue(std::string_view path) const {
        return enabled() && rate_limiter_.due(normalizePath(path), debug_hz_, "sample");
    }
    bool imageDue() const;
    bool depthDue() const;

    // Critical events are not sampled. Also used for an already accepted batch.
    template <typename... Ts>
    inline void logEvent(string_view entity_path, const Ts &...archetypes_or_collections) const
    {
        if (enable_log_tcp) {
            log_tcp.log(entity_path, archetypes_or_collections...);
        }

        if (enable_log_file) {
            log_file.log(entity_path, archetypes_or_collections...);
        }
    }

    // Continuous data is rate-limited centrally, per entity path. This covers
    // existing callers and new callers without changing control-loop scheduling.
    template <typename... Ts>
    inline void log(string_view entity_path, const Ts &...values) const
    {
        if (!enabled()) return;
        entity_path = normalizePath(entity_path);
        if (isEventPath(entity_path) || (isImportant(values) || ...)) {
            logEvent(entity_path, values...);
            return;
        }
        constexpr bool text = (std::is_same_v<std::decay_t<Ts>, rerun::TextLog> || ...);
        constexpr bool scalar = (std::is_same_v<std::decay_t<Ts>, rerun::Scalar> || ...);
        constexpr bool image = (std::is_same_v<std::decay_t<Ts>, rerun::EncodedImage> || ...);
        constexpr bool clear = (std::is_same_v<std::decay_t<Ts>, rerun::Clear> || ...);
        const double hz = image ? image_hz_ : entity_path.substr(0, 6) == "depth/" ? depth_hz_ :
                          text ? debug_hz_ : scalar ? timeseries_hz_ : visual_hz_;
        if (rate_limiter_.accept(entity_path, hz, clear ? "clear" : "sample"))
            logEvent(entity_path, values...);
    }

    // Record categorical changes immediately, with periodic samples while stable.
    template <typename... Ts>
    void logState(string_view entity_path, string_view state, const Ts &...values) const
    {
        if (!enabled()) return;
        entity_path = normalizePath(entity_path);
        if (state_limiter_.accept(entity_path, debug_hz_, state))
            logEvent(entity_path, values...);
    }

    // Rare pass phases are never lost to the general debug text sampling.
    // Build the detailed row only when it will actually be written.
    template <typename MakeText>
    void passSample(string_view path, string_view state, double hz, MakeText makeText) {
        if (!enabled() || !state_limiter_.accept(path, hz, state)) return;
        setTimeNow();
        logEvent(path, rerun::TextLog(makeText()));
    }

    // Draw a colored border at the requested padding and add a caption below the image.
    void logToScreen(string logPath, string text, u_int32_t color, double padding = 0.0);

    void logRobot(string logPath, Pose2D pose, u_int32_t color, string label = "", bool draw2mCircle = false);

    void logBall(string logPath, Point pos, u_int32_t color, bool detected, bool known);

    rerun::LineStrip2D circle (float x, float y, float r, int nSeg = 36);

    // Start a new file to keep recordings small enough to open.
    void updateLogFilePath();

private:
    Brain *brain;
    bool enable_log_tcp = false;
    bool enable_log_file = false;
    rerun::RecordingStream log_tcp;
    rerun::RecordingStream log_file;
    double visual_hz_ = 5.0;
    double timeseries_hz_ = 5.0;
    double debug_hz_ = 2.0;
    double image_hz_ = 2.0;
    double depth_hz_ = 1.0;
    mutable LogRateLimiter rate_limiter_;
    mutable LogRateLimiter state_limiter_;

    static string_view normalizePath(string_view path) {
        while (!path.empty() && path.front() == '/') path.remove_prefix(1);
        return path;
    }
    static bool isEventPath(string_view path) {
        return path == "error" || path.substr(0, 6) == "error/" ||
               path == "debug/RLVisionKick" ||
               (path.size() >= 8 && path.substr(path.size() - 8) == "/success");
    }
    template <typename T> static bool isImportant(const T &) { return false; }
    static bool isImportant(const rerun::TextLog &value) {
        if (!value.level) return false;
        const string_view level(value.level->c_str());
        return level == "WARN" || level == "ERROR" || level == "CRITICAL";
    }
};
