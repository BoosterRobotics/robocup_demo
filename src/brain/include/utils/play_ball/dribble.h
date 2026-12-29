#pragma once

// Advance the ball along the field potential within a free sector.
#include "utils/play_ball/geometry.h"
#include <limits>

namespace bhuman_play_ball {
inline Point dribbleTarget(Point ball, Field f, const std::vector<Point>& obstacles) {
    // DribbleTargetProvider follows the field potential then keeps its ray
    // inside a free sector. Use the local obstacle model and the same 1 m
    // look-ahead rather than using the intended pass length as a proxy.
    const auto direction=[](Point from,Point to) {
        const double n=std::max(.001,distance(from,to));
        return Point{(to.x-from.x)/n,(to.y-from.y)/n};
    };
    Point p=clip(ball,f,.001);
    for (int i=0;i<10;++i) {
        auto force=direction(p,{f.x+.2,0.});
        for (auto obstacle:obstacles) if (distance(p,obstacle)<1.2) {
            const auto away=direction(obstacle,p);
            const double weight=1.-scale(distance(p,obstacle),.20,1.2);
            force.x+=away.x*weight; force.y+=away.y*weight;
        }
        const auto step=direction({},force);
        p=clip({p.x+.10*step.x,p.y+.10*step.y},f,.001);
    }
    const double nominal=bearing(ball,p);
    std::vector<Interval> blocked;
    for (auto obstacle:obstacles)
        if (distance(ball,obstacle)<1.5) addSector(blocked,ball,obstacle,.44,nominal);
    double best=std::numeric_limits<double>::infinity();
    Point target=p;
    for (auto [a,b]:freeSectors(std::move(blocked),-180.*degree,180.*degree)) {
        const double margin=std::min(3.*degree,(b-a)*.5);
        for (double shift:{std::clamp(0.,a+margin,std::max(a+margin,b-margin)),a+margin,b-margin}) {
            const auto candidate=polar(ball,1.,nominal+shift);
            if (inside(candidate,f) && std::abs(shift)<best) {
                target=candidate; best=std::abs(shift);
            }
        }
    }
    return target;
}
}  // namespace bhuman_play_ball
