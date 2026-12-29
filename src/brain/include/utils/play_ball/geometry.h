#pragma once

// Shared field geometry and obstacle sectors for ball decisions.
#include "utils/play_ball/types.h"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace bhuman_play_ball {
using Interval=std::pair<double,double>;

inline double scale(double x,double a,double b) {
    return std::clamp((x-a)/(b-a),0.,1.);
}
inline double bearing(Point from,Point to) {return std::atan2(to.y-from.y,to.x-from.x);}
inline Point polar(Point from,double range,double angle) {
    return {from.x+range*std::cos(angle),from.y+range*std::sin(angle)};
}
inline Point clip(Point p, Field f, double margin=0.) {
    return {std::clamp(p.x,-f.x+margin,f.x-margin),std::clamp(p.y,-f.y+margin,f.y-margin)};
}
inline bool inside(Point p,Field f) {return std::abs(p.x)<=f.x && std::abs(p.y)<=f.y;}
inline double edgeDistance(Point base,Point target,Point p) {
    const Point delta{target.x-base.x,target.y-base.y};
    const Point rel{p.x-base.x,p.y-base.y};
    const double t=std::clamp(team_play::dot(rel,delta)/std::max(.000001,team_play::dot(delta,delta)),0.,1.);
    return distance(p,{base.x+t*delta.x,base.y+t*delta.y});
}
inline void addSector(std::vector<Interval>& blocked, Point base, Point p, double width, double reference,
                      bool includeOverlap=false) {
    const double d=distance(base,p);
    const double half=width*.5;
    const double offset=std::sqrt(std::max(0.,d*d-half*half));
    if (!includeOverlap && offset<.095) return;
    const double angle=team_play::angle(bearing(base,p)-reference);
    const double radius=std::atan2(half,offset);
    for (double wrap : {-2.*180.*degree,0.,2.*180.*degree})
        blocked.emplace_back(angle+wrap-radius,angle+wrap+radius);
}
inline std::vector<Interval> freeSectors(std::vector<Interval> blocked,double low,double high) {
    std::sort(blocked.begin(),blocked.end());
    std::vector<Interval> result;
    double start=low;
    for (auto [a,b]:blocked) {
        if (a>=high) break;
        if (b<=start) continue;
        if (a>start) result.emplace_back(start,a);
        start=b;
    }
    if (start<high) result.emplace_back(start,high);
    return result;
}
}  // namespace bhuman_play_ball
