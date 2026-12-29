#pragma once

// Goal openings, expected goal scoring and shot target selection.
#include "utils/kick_distance.h"
#include "utils/play_ball/geometry.h"

namespace bhuman_play_ball {
inline Interval goalAngles(Point ball, Field f) {
    const Point right{f.x,-f.goalWidth*.5}, left{f.x,f.goalWidth*.5};
    const double margin=.095+f.postRadius;
    return {bearing(ball,right)+std::asin(std::min(1.,margin/std::max(.001,distance(ball,right)))),
            bearing(ball,left)-std::asin(std::min(1.,margin/std::max(.001,distance(ball,left))))};
}
inline double opening(Point ball,Field f,const std::vector<Point>& opponents) {
    const auto [low,high]=goalAngles(ball,f);
    if (high<low) return 0.;
    if (ball.x>=f.x-.095-f.postRadius)
        return std::abs(ball.y)<f.goalWidth*.5+.095+f.postRadius ? 180.*degree:0.;
    std::vector<Interval> blocked;
    for (auto p:opponents)
        if (p.x<=f.x+.5*f.goalDepth) addSector(blocked,ball,p,.44,0.);
    double widest=0.;
    for (const auto& [a,b]:freeSectors(std::move(blocked),low,high)) widest=std::max(widest,b-a);
    return widest;
}
inline double xg(double metres,Field f) {
    if (metres<f.goalWidth*.5-.05) return 1.;
    const auto [low,high]=goalAngles({f.x-metres,0.},f);
    const double angle=std::max(0.,high-low);
    const double a=std::tanh(-.0182828+.0995936*metres-2.10128*angle);
    const double b=std::tanh(-.137664+.903687*metres-2.10898*angle);
    return 1./(1.+std::exp(-(.153333-2.7232*a-1.07426*b)));
}
inline double goalRating(Point ball,Field f,const std::vector<Point>& opponents,bool useDistance,bool small=false) {
    return std::max(.01,scale(opening(ball,f,opponents),0.,(small?5.:20.)*degree)*
        (useDistance?xg(.5*distance(ball,{f.x,0.}),f):1.));
}
inline double opponentRating(Point ball,Field f) {
    return 1.-scale(opening({-ball.x,-ball.y},f,{}),10.*degree,40.*degree);
}

// KickAtGoalEvaluationProvider: obstacle sectors are projected from the
// ball. Keep the centre for an open goal. With a defender on the edge
// of the opening, allow for lateral movement during the support step.
inline Kick shot(Point ball, Field f, const std::vector<Obstacle>& obstacles, bool wasStrong,
                 const Point* oldTarget=nullptr,bool restart=false,bool duel=false) {
    struct Blocker { Interval angles; double x, positionX; };
    const double center=bearing(ball,{f.x,0.});
    const double old=oldTarget?team_play::angle(bearing(ball,*oldTarget)-center):0.;
    const double ballRadius=.095;
    const double postClearance=f.postRadius+ballRadius;
    const double goalLine=f.x+f.lineWidth*.5+ballRadius;
    if (ball.x>=goalLine) return {};
    const Point left{f.x,f.goalWidth*.5}, right{f.x,-f.goalWidth*.5};
    const auto trim=[&](Point p) {
        return std::asin(std::min(1.,postClearance/std::max(.001,distance(ball,p))));
    };
    const bool inMouth=ball.x>f.x-postClearance-(oldTarget?.30:0.) &&
        std::abs(ball.y)<f.goalWidth*.5-postClearance-(oldTarget?0.:.30);
    if (inMouth && !duel)
        return {{goalLine,std::clamp(ball.y,-f.goalWidth*.5+postClearance,f.goalWidth*.5-postClearance)},
                kick_distance::maximum,90.*degree,true,"shoot"};
    const auto low=std::max(-90.*degree,team_play::angle(bearing(ball,right)-center)+trim(right)+(duel?2.*degree:0.));
    const auto high=std::min(90.*degree,team_play::angle(bearing(ball,left)-center)-trim(left)-(duel?2.*degree:0.));
    if (high<=low) return {};
    std::vector<Blocker> blockers;
    for (const auto& obstacle:obstacles) {
        const auto p=obstacle.position;
        if (p.x>f.x+.5*f.goalDepth) continue;
        const double width=(obstacle.width+(duel?2.:2.5)*ballRadius)*(1.-scale(obstacle.age,1.,5.));
        const double d=distance(ball,p);
        if (width<=0.) continue;
        const double effective=std::sqrt(std::max(0.,d*d-width*width*.25));
        if (!duel && effective<ballRadius) continue;
        // A contest can put the measured ball inside a robot's footprint.
        // The physical ray test rejects every direction toward that body,
        // but a kick away from it can still reach the other side of goal.
        // Include this sector before choosing the aim instead of rejecting
        // the centre afterwards and losing every other opening with it.
        if (duel && d<1e-6) return {};
        const double b=team_play::angle(bearing(ball,p)-center);
        const double a=std::atan2(width*.5,effective);
        const Interval angles{b-a,b+a};
        blockers.push_back({angles,p.x+(oldTarget && old>angles.first && old<angles.second?.30:0.),p.x});
    }
    std::stable_sort(blockers.begin(),blockers.end(),[](const auto& a,const auto& b){return a.x<b.x;});
    const double penaltySpot=f.x-f.penaltyMark;
    const double cullX=penaltySpot+(f.x-penaltySpot)*scale(ball.x,0.,std::max(.1,penaltySpot));
    const double minOpening=(duel?1.:4.)*degree;
    for (;;) {
        std::vector<Interval> sectors;
        sectors.reserve(3*blockers.size());
        for (const auto& b:blockers) for (double wrap:{-360.*degree,0.,360.*degree})
            sectors.emplace_back(b.angles.first+wrap,b.angles.second+wrap);
        Interval best{};
        double merit=-1.;
        for (auto [a,b]:freeSectors(std::move(sectors),low,high)) {
            const bool incumbent=oldTarget && old>a && old<b;
            if (b-a<minOpening*(incumbent && !duel?.25:1.)) continue;
            const auto value=b-a+(incumbent?10.*degree:0.);
            if (value>merit) {merit=value; best={a,b};}
        }
        if (merit>=0.) {
            const bool screened=!restart && (best.first>low || best.second<high);
            const double shift=(screened?.40:.20)*(best.second-best.first);
            double offset=std::clamp(0.,best.first+shift,best.second-shift);
            if (screened && oldTarget && old>=best.first+shift && old<=best.second-shift &&
                std::abs(old-offset)<4.*degree) offset=old;
            if (restart) offset=.5*(offset+.5*(best.first+best.second));
            const double direction=center+offset;
            const bool forward=std::cos(direction)>.001;
            if (!forward) return {};
            double clearance=180.*degree;
            for (const auto& b:blockers) {
                const auto nearest=std::min(std::abs(team_play::angle(b.angles.first-offset)),
                                            std::abs(team_play::angle(b.angles.second-offset)));
                const auto extra=10.*degree*scale(b.positionX,-f.x+.5*(f.goalAreaLength+f.penaltyLength),
                                                   -f.x+f.penaltyLength+1.);
                clearance=std::min(clearance,nearest+extra);
            }
            return {{goalLine,ball.y+(goalLine-ball.x)*std::tan(direction)},
                    duel?10.:kick_distance::maximum,best.second-best.first,
                    duel || clearance>=(wasStrong?5.:10.)*degree,duel?"duel_shot":"shoot",duel};
        }
        if (duel || blockers.empty() || blockers.back().x<=cullX) return {};
        blockers.pop_back();
    }
}
}  // namespace bhuman_play_ball
