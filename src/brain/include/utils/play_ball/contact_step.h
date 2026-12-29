#pragma once

#include "utils/play_ball/types.h"
#include <cstdint>
#include <string_view>

namespace bhuman_play_ball {

struct ShotStability {
    bool enabled = true;
    double lockDistance = .35;
    double redirectThresholdDeg = 8.;
    double holdTime = .24;
    bool lockShotMode = true;

    bool valid() const {
        return lockDistance > 0. && lockDistance <= .50 &&
               redirectThresholdDeg >= 0. && redirectThresholdDeg <= 180. &&
               std::isfinite(holdTime) && holdTime > 0.;
    }
};

// Keep one playable near-ball request stable across transport and the next
// support step. The ball and odometry estimates still update on every frame.
struct ContactStep {
    static constexpr double acknowledgementTime = .14;
    static constexpr double stepTime = .34;
    static constexpr double maximumTime = .44;
    static constexpr double resetDistance = .26;

    int64_t requestedAfter = 0;
    double began = -1., adoptBy = -1., until = -1., direction = 0.;
    bool used = false, adopted = false, retried = false, lateRedirect = false;
    bool usedLateRedirect = false, requestedShot = false;
    team_play::Point origin;

    // The published field ray can differ from the bearing to the target as the ball moves.
    Kick publishedShot;
    double publishedHeading = 0.;
    int64_t firstShotRequest = 0;
    bool stabilizingShot = false;

    static bool isShot(std::string_view action) { return action == "shoot" || action == "duel_shot"; }

    void rememberShot(int64_t stamp, Point ball, const Kick& kick, double heading) {
        if (!isShot(kick.action)) {
            firstShotRequest = 0;
            return;
        }
        if (!firstShotRequest || stamp < firstShotRequest) firstShotRequest = stamp;
        // Before a contact step starts, reject a sudden jump since the last shot request.
        // Once started, keep the original anchor to detect cumulative displacement.
        if (!used) origin = ball;
        publishedShot = kick;
        publishedHeading = heading;
    }

    bool ballChanged(Point ball, double range) const {
        return (used || firstShotRequest) &&
               (range > .90 || team_play::distance(ball, origin) >= resetDistance);
    }

    static bool playable(double age, double range, double speed, double outwardSpeed, bool entering) {
        return age >= 0. && age < (entering ? .22 : .27) &&
            range >= 0. && range < (entering ? .78 : .84) &&
            speed >= 0. && speed < (entering ? 1.15 : 1.35) && outwardSpeed < (entering ? .45 : .60);
    }
    // Start the shot/clearance hold only when the ball is at the feet.
    // At approach distances continue rating shot versus pass even if the
    // learned walking kick is already being used to approach the ball.
    static bool canPrepare(double range) { return range < .50; }

    // An executing shot can already have selected its swing foot. A large
    // last-moment redirect is allowed as soon as that shot is blocked or
    // its short remaining step ends; normal pass search is unaffected.
    static bool keepShotBeforePass(double range, double turn, bool kickingShot, bool shotLaneClear) {
        return range < .35 && kickingShot && shotLaneClear &&
            std::abs(team_play::angle(turn)) > .44;
    }

    // A shot already adopted at the feet may get a short clearance/dribble
    // proposal when entering a duel. Allow one last contact window, but
    // only for a shot still pointing through an unobstructed goal mouth.
    bool keepShotBeforeFallback(double now, std::string_view next, double ballX, double range,
                                double turn, double speedDrop, int64_t executionRequest,
                                bool shotLaneClear) const {
        return (next=="duel_clear" || next=="duel_dribble" || next=="advance") &&
            ballX>0. && canPrepare(range) && adopted && requestedShot && !usedLateRedirect &&
            now>=began && now-began<=maximumTime+stepTime && requestedAfter>0 &&
            executionRequest>=requestedAfter && shotLaneClear &&
            (speedDrop>.35 || std::abs(team_play::angle(turn))>.44);
    }

    bool start(double now, int64_t request, team_play::Point ball, double heading,
               bool waitingMotionHasStarted = false, bool shot = false) {
        // A real interception or detour can run longer than the first ACK
        // window. Allow one retry once motion switches to kicking the same
        // ball. An adopted step must never extend itself by starting over.
        if (active() || request <= 0 || (used && (adopted || retried || !waitingMotionHasStarted))) return false;
        retried = used;
        requestedShot = shot;
        requestedAfter = request;
        began = now;
        adoptBy = now + acknowledgementTime;
        origin = ball;
        direction = heading;
        used = true;
        return true;
    }

    bool active() const { return adoptBy >= 0. || until >= 0.; }

    // The approach must be clear for motion to acknowledge this request.
    // Check the real path to the ball during that wait as well as after it.
    bool finishing(double now) const {
        return active() && now>=began && now<std::max(adoptBy,until);
    }

    bool acknowledge(double now, int64_t request) {
        if (adoptBy < 0. || adoptBy < now || now < began || request < requestedAfter) return false;
        adopted = true;
        adoptBy = -1.;
        until = std::min(now + stepTime, began + maximumTime);
        return true;
    }

    bool finishAdoptedShot(double now, int64_t request, team_play::Point ball, double heading,
                           double duration = .24) {
        if (usedLateRedirect || active() || request <= 0) return false;
        // Retrying a missing acknowledgement and finishing an acknowledged
        // shot are distinct events. Neither may repeat for the same ball.
        used = adopted = usedLateRedirect = true;
        lateRedirect = true;
        requestedAfter = request;
        began = now;
        until = now + duration;
        origin = ball;
        direction = heading;
        return true;
    }

    // Share the single late window with pass and clearance proposals. A timed-out ACK
    // can still be followed by a live motion report for the same stream of shots.
    bool holdShotChange(const ShotStability& config, double now, int64_t executionRequest,
                        Point ball, double range, const Kick& next, double heading, bool laneOpen) {
        if (!config.enabled || !isShot(next.action) || !firstShotRequest ||
            executionRequest < std::max(firstShotRequest, requestedAfter) || !laneOpen ||
            !(range >= 0. && range <= config.lockDistance) || usedLateRedirect || active())
            return false;
        const bool modeChange = std::string_view(next.action) != publishedShot.action ||
                                next.justHit != publishedShot.justHit || next.strong != publishedShot.strong ||
                                next.length != publishedShot.length;
        const double turn = std::abs(team_play::angle(heading - publishedHeading));
        if (!(config.lockShotMode && modeChange) && turn <= config.redirectThresholdDeg * degree)
            return false;
        if (!finishAdoptedShot(now, executionRequest, ball, publishedHeading, config.holdTime))
            return false;
        stabilizingShot = true;
        return true;
    }

    // A direction-only hold leaves precision and power under the planner's control.
    void applyShotHold(Kick& next, bool lockMode) {
        if (!stabilizingShot) return;
        if (!isShot(next.action)) close();
        else if (lockMode) next = publishedShot;
        else next.target = publishedShot.target;
    }

    bool executionValid(int64_t shotRequest, bool checkShot) const {
        if (lateRedirect || (checkShot && requestedShot && adopted))
            return shotRequest >= requestedAfter && requestedAfter > 0;
        return true;
    }

    bool retained(double now, team_play::Point ball, bool playableBall, bool laneOpen) const {
        return finishing(now) &&
            playableBall && laneOpen && team_play::distance(ball, origin) < resetDistance;
    }

    void close() { adoptBy = until = -1.; lateRedirect = stabilizingShot = false; }
};

} // namespace bhuman_play_ball
