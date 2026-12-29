#pragma once

#include "utils/set_play.h"

namespace restart_touch {
// Relative closest approach over the next walking step, in robot axes.
// A distant formation target can lie upfield without causing a second touch.
inline constexpr double horizon=.5, clearance=.55, contestClearance=1.50;
inline bool safeSupport(team_play::Point command, team_play::Point ball, team_play::Point future,
                        double margin=clearance) {
    const team_play::Point path{future.x-ball.x-horizon*command.x,future.y-ball.y-horizon*command.y};
    const double length2=team_play::dot(path,path);
    const double range=std::hypot(ball.x,ball.y);
    if (!std::isfinite(length2) || !std::isfinite(range) || range<1e-6) return false;
    // Immediately after contact the ball may still be inside the margin.
    // Permit a sidestep or retreat only when separation cannot decrease.
    if (range<=margin)
        return team_play::dot(command,ball)<=0. && team_play::dot(ball,path)>=0.;
    const double u=length2>1e-8 ? std::clamp(-team_play::dot(ball,path)/length2,0.,1.) : 0.;
    return std::hypot(ball.x+u*path.x,ball.y+u*path.y)>margin;
}

// Only the restricted taker clears the whole duel, not every open-play
// passer. Leave room for the walking tolerance before resuming support.
inline team_play::Point takerSupport(team_play::Point from, team_play::Point desired,
                                     team_play::Point ball, const set_play::Pitch& pitch) {
    using team_play::Point;
    constexpr double route=contestClearance+.10, exit=route+.20;
    const double range=team_play::distance(from,ball);
    if (range>=route) {
        const auto support=set_play::legalSupport(desired,ball,pitch,exit);
        return set_play::keepClearOnRoute(from,support,ball,pitch,route);
    }
    if (range<1e-6) return from;
    const Point away{from.x-ball.x,from.y-ball.y};
    const auto nonClosing=[&](Point p) {
        return team_play::dot(away,{p.x-from.x,p.y-from.y})>=0.;
    };
    const auto retreat=set_play::legalSupport(from,ball,pitch,exit);
    if (nonClosing(retreat)) return retreat;

    // The nearest infield point can cut through a ball on the line.
    // Sidestep on a tangent instead. Only a taker already outside may
    // use the carpet margin, in short steps to get around the corner.
    const bool outside=std::abs(from.x)>pitch.x || std::abs(from.y)>pitch.y;
    const double step=outside?.40:exit;
    Point best=from;
    double cost=std::numeric_limits<double>::infinity();
    for (double side:{-step,step}) {
        Point p{from.x+(.02*away.x-side*away.y)/range,from.y+(.02*away.y+side*away.x)/range};
        p=outside ? set_play::clipToCarpet(p,pitch) :
            Point{std::clamp(p.x,-pitch.x,pitch.x),std::clamp(p.y,-pitch.y,pitch.y)};
        if (team_play::distance(from,p)<.20 || !nonClosing(p)) continue;
        const double d=team_play::distance(p,desired);
        if (d<cost) {best=p; cost=d;}
    }
    return best;
}
// BALL_FREE is permission for the other players to play the ball. It
// does not prove that the taker's original kick has been touched again.
// Match a new velocity impulse at a different robot with subsequent ball
// travel. A smooth roll, a stopped ball, a timeout or packet silence
// cannot by themselves establish that other touch.
struct Guard {
    using Point=team_play::Point;
    struct Frame {double stamp=-1.; Point ball{}, velocity{};};
    bool waiting=false;
    Frame previous{}, impulse{};
    static bool finite(Point p) {return std::isfinite(p.x) && std::isfinite(p.y);}
    void begin() {*this={}; waiting=true;}
    void forgetVision() {previous={}; impulse={};}
    bool observe(Frame f, Point self, double otherRange) {
        if (!waiting) return false;
        if (!std::isfinite(f.stamp) || f.stamp<0. || !finite(f.ball) || !finite(f.velocity) || !finite(self)) {
            forgetVision(); return false;
        }
        if (f.stamp==previous.stamp) return false;
        const double dt=f.stamp-previous.stamp;
        if (previous.stamp<0. || dt<0. || dt>.22) {
            forgetVision(); previous=f; return false;
        }
        const auto norm=[](Point p){return std::hypot(p.x,p.y);};
        const double speed=norm(f.velocity), oldSpeed=norm(previous.velocity);
        const bool away=team_play::distance(self,previous.ball)>.70 && team_play::distance(self,f.ball)>.70;
        // A single stopped/rolling model switch is not a touch. The
        // subsequent capture must actually move along the new trajectory.
        if (impulse.stamp>=0. && away) {
            const Point travel{f.ball.x-impulse.ball.x,f.ball.y-impulse.ball.y};
            const double age=f.stamp-impulse.stamp;
            if (age<=.30 && age>=.035 && team_play::dot(travel,impulse.velocity)>.065*norm(impulse.velocity) &&
                speed>.4 && team_play::dot(f.velocity,impulse.velocity)>.7*speed*norm(impulse.velocity)) {
                *this={}; return true;
            }
            if (age>.30) impulse={};
        } else impulse={};
        const bool turn=oldSpeed>.45 && team_play::dot(previous.velocity,f.velocity)<.45*oldSpeed*speed;
        const bool contact=otherRange>=0. && otherRange<.65;
        if (impulse.stamp<0. && away && contact && speed>.65 && (speed-oldSpeed>.65 || turn) &&
            team_play::distance(previous.ball,f.ball)<.10+dt*std::max(oldSpeed,speed))
            impulse=f;
        previous=f;
        return false;
    }
};
}
