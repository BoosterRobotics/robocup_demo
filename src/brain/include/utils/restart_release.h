#pragma once

#include "utils/set_play.h"
#include "utils/opening_pass.h"
#include <cstdint>
#include <deque>

namespace restart_release {
using team_play::Point;
using set_play::Kind;

// The referee placement may be several observations older than the kick.
// Measure displacement in one stable frame (odometry on the robot), and
// keep the corresponding field point separately for the receiver.
struct TakerDeparture {
    enum class State { waiting, suspected, confirmed };
    State state = State::waiting;
    Point origin{}, fieldOrigin{}, first{}, direction{};
    double last = -1., adopted = -1., nearAt = -1., since = -1.;

    // A motion ACK means the kick policy is running, not that a foot hit the
    // ball. Older approaches and other tokens cannot arm even a tokenless kick.
    static double motionStart(bool simulation, int token, int64_t requestedAfter, int actualToken,
                              int64_t request, int64_t startNs, int64_t startSimUs) {
        if (requestedAfter <= 0 || request < requestedAfter || actualToken != token) return -1.;
        if (simulation) return startSimUs >= 0 ? startSimUs * 1e-6 : -1.;
        return startNs > 0 ? startNs * 1e-9 : -1.;
    }

    // Each input is one accepted camera capture, never a predicted tick.
    // Keep the latest pre-adoption point even if the ACK arrives between frames.
    void observe(double now, double start, double stamp, Point p, Point field, Point v, double range) {
        if (state == State::confirmed) return;
        if (start >= 0. && adopted < 0.) adopted = start;
        if (!(stamp >= 0. && stamp > last && now >= stamp && now - stamp <= .24 &&
              std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(field.x) &&
              std::isfinite(field.y) && std::isfinite(v.x) && std::isfinite(v.y) &&
              std::isfinite(range) && range >= 0.))
            return;
        const double gap = stamp - last;
        const bool seed = last < 0. || adopted < 0. || stamp <= adopted;
        last = stamp;
        if (seed) {
            origin = p;
            fieldOrigin = field;
            return;
        }
        if (start >= 0. && range <= .70) nearAt = stamp;

        // A kick can leave in the wrong direction. Check consistency with
        // the measured velocity here; pass direction is checked separately.
        const Point travel{p.x - origin.x, p.y - origin.y};
        const double moved = team_play::distance(p, origin), speed = std::hypot(v.x, v.y);
        if (gap > .23 || stamp - since > .40) state = State::waiting;
        if (moved < .09 || speed < .30 || team_play::dot(travel, v) < .65 * moved * speed) {
            state = State::waiting;
            return;
        }
        if (state == State::waiting) {
            // Fast shots can switch motion back to walking before the first
            // moving capture arrives. Only an adopted close step gets grace.
            if (nearAt < 0. || stamp - nearAt > .23) return;
            first = p;
            direction = {v.x / speed, v.y / speed};
            since = stamp;
            state = State::suspected;
            return;
        }
        const Point delta{p.x - first.x, p.y - first.y};
        const double progress = team_play::dot(delta, direction);
        const double dt = stamp - since;
        if (progress < -.015 || team_play::dot(v, direction) < .70 * speed ||
            team_play::dot(delta, v) < .60 * team_play::distance(first, p) * speed ||
            progress > speed * dt * 2. + .08) {
            state = State::waiting;
            return;
        }
        if (dt >= .045 && progress >= .035 && moved >= .20)
            state = State::confirmed;
    }
};

// Keep the raw referee phase separate from the locally anticipated PLAY.
// Each normal centre SET, including after a goal, gets one listening window.
struct OpeningWhistle {
    bool firstHalf=true, listening=false, anticipated=false, own=false;
    unsigned epoch=0;

    using State=opening_pass::Opening::State;
    bool referee(State state, bool first, bool normal, bool allowed, bool kicking) {
        const bool eligible=normal && allowed && state==State::set;
        if (!eligible || firstHalf!=first || own!=kicking) listening=anticipated=false;
        firstHalf=first;
        own=kicking;
        if (eligible && !anticipated && !listening) {
            ++epoch;
            listening=true;
        }
        return anticipated;
    }
    bool hear() {
        if (!listening) return false;
        listening=false;
        anticipated=true;
        return true;
    }
};

// GameStateProvider::checkBallHasMoved (B-Human, LICENSE.bhuman). Only
// independent local observations in a stable frame, never extrapolated ticks.
struct Movement {
    struct Sample { Point p; double range, stamp; };
    std::deque<Sample> history;
    int outside=0, rolling=0;
    double last=-1.;
    Point previous{}, previousDelta{};

    bool observe(double now, double stamp, Point p, Point velocity, double range,
                 bool kickoff, double centreDistance, double radius) {
        if (!(stamp>=0. && stamp>last && now>=stamp && now-stamp<=.5 &&
              std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(range) && range>=0.))
            return false;
        if (last>=0. && stamp-last>.5) *this={};
        const double dt=stamp-last;
        const Point delta{p.x-previous.x,p.y-previous.y};
        const double step=std::hypot(delta.x,delta.y), speed=std::hypot(velocity.x,velocity.y);
        // Fast path for a pass already in flight: two coherent increments,
        // not a single localization jump or a velocity prediction alone.
        const bool moving=last>=0. && dt<=.25 && speed>.45 && step>.25*dt &&
            step<5.*dt+.06 && team_play::dot(delta,velocity)>.7*speed*step;
        rolling=moving ? (team_play::dot(previousDelta,delta)>0. ? rolling+1 : 1) : 0;
        previousDelta=delta;
        last=stamp;
        previous=p;
        if (kickoff && range>0. && range<radius-.30) return true;
        if (history.empty() || stamp-history.back().stamp>=.1-1e-6) {
            if (kickoff) {
                outside=std::max(0,outside+(centreDistance>=radius+.32 ? 1 : -1));
                if (outside>=5) return true;
            }
            history.push_back({p,range,stamp});
            if (history.size()>30) history.pop_front();
        }
        if (rolling>=2 && team_play::distance(history.front().p,p)>
                std::clamp(.045*range,.14,.32)) return true;
        if (history.size()<6) return false;
        const auto median=[&](size_t i) {
            std::array<Sample,3> a{history[i],history[i+1],history[i+2]};
            std::sort(a.begin(),a.end(),[](const Sample& x,const Sample& y){return x.range<y.range;});
            return a[1];
        };
        const auto start=median(0), end=median(history.size()-3);
        return team_play::distance(start.p,end.p)>.20*std::max(1.,std::min(start.range,end.range));
    }
};

struct Opponent {
    Kind kind=Kind::none; // none while defending the centre kick
    bool active=false, live=false, moved=false;
    double since=-1.;
    Movement movement;

    void enter(Kind next,bool playable,double now) {
        if (active && next==kind && playable==live && now>=since) return;
        *this={};
        kind=next;
        active=true;
        live=playable;
        since=now;
    }
    // Only centre kicks can be released by vision. For a set play even a
    // convincing displacement may be depth error, never permission to kick.
    bool setPlay() const { return active && set_play::isFreeKick(kind); }
    bool waiting() const { return active && (!moved || setPlay()); }
    bool interceptOnly() const { return setPlay() && live && moved; }
    // Movement arms the lateral intercept predictor. Only a current crossing
    // owns the walk in coordinated defence. A depth jump must not hold all
    // four positions until BALL_FREE. Keep the legacy controller's hold.
    bool blockThisFrame(bool coordinated, bool crossing, bool keeper, bool goalThreat) const {
        return interceptOnly() && (!coordinated || (crossing && (!keeper || goalThreat)));
    }
    void ballMoved() { if (active && live) moved=true; }
    void ballFree() { *this={}; }

    // v20 can clear the set-play field before clearing the assigned team.
    // Legacy packets have no BALL_FREE team marker; use the end of FREE_KICK.
    bool awaitingFreeTeam(bool modern,int kickingTeam) const {
        return setPlay() && modern && kickingTeam!=255;
    }
};
} // namespace restart_release
