#pragma once

// Pass rating, flight and opponent arrival checks, and target search.
#include "utils/kick_distance.h"
#include "utils/pass_plan.h"
#include "utils/play_ball/shot.h"
#include <array>
#include <limits>

namespace bhuman_play_ball {
struct Pass {
    Point target;
    double rating=0.;
    bool free=false, retained=false;
    double combinedRating=0.; // PassToTeammate's final check, distinct from PlayBall's receiver score.
};

inline double passRating(Point ball,Point target,Field f,const std::vector<Point>& opponents) {
    if (!inside(target,f)) return 0.;
    const double u=scale(ball.x,-f.x+f.goalAreaLength,-f.x+f.goalAreaLength+3.);
    double targetFree=1., lineFree=1.;
    for (auto p:opponents) {
        const double d=distance(ball,p);
        const double factor=scale(d,.75,3.);
        const auto shifted=polar(ball,d+std::min(.20,d),bearing(ball,p));
        targetFree=std::min(targetFree,scale(distance(shifted,target),0.,.05+.95*factor));
        lineFree=std::min(lineFree,scale(edgeDistance(ball,target,shifted),.10,1.-.5*u+.5*factor));
    }
    const double edge=std::min(f.x-std::abs(target.x),f.y-std::abs(target.y));
    const double far=std::max(0.,distance(ball,target)-20.);
    const double x=scale(std::max(ball.x,target.x),-f.x+f.penaltyLength,-f.circleRadius);
    const double y=1.-scale(std::abs(ball.y),.5,1.);
    double cross=1.;
    if (x<1. && y<1.) {
        const double a=bearing(ball,{-f.circleRadius,0.});
        const double off=std::sin(a)*(target.x-ball.x)-std::cos(a)*(target.y-ball.y);
        if (ball.y*off>=0.) cross=1.-scale(std::abs(off),0.,.5)*(1.-std::max(x,y));
    }
    return std::max(.01,targetFree*lineFree*scale(edge,0.,.8)*std::exp(-.5*far*far)*cross);
}

enum class PassReject {
    none, receiver, range, field, receiverLate, ownGoal,
    departureBlocked, departureRace, laneBlocked, intercepted, targetLost
};
inline const char* passRejectName(PassReject why) {
    switch (why) {
    case PassReject::none: return "ok";
    case PassReject::receiver: return "receiver_unavailable";
    case PassReject::range: return "range";
    case PassReject::field: return "field";
    case PassReject::receiverLate: return "receiver_late";
    case PassReject::ownGoal: return "own_goal_route";
    case PassReject::departureBlocked: return "departure_blocked";
    case PassReject::departureRace: return "departure_race";
    case PassReject::laneBlocked: return "lane_blocked";
    case PassReject::intercepted: return "intercept_race";
    case PassReject::targetLost: return "target_race";
    }
    return "unknown";
}

struct PassDelivery {
    Point target;
    double length=0., speed=0., race=0.;
    PassReject reject=PassReject::range;
    double range=0., mateTime=0., ballTime=0.;
    // At the most limiting sample in the opening metre: opponent ETA minus ball ETA.
    double exitMargin=9.;
    Point blocker{};
    const char* blockerKind="none";
    double rivalTime=-1.;
    bool valid() const { return reject==PassReject::none; }
};

inline double passDeliveryMaxTravel(double deceleration,bool quick=false,bool fromOwnBox=false) {
    const double transfer=quick?.88:.94;
    const double arrival=fromOwnBox?.85:1.;
    return (std::pow(transfer*kick_distance::maxSpeed,2)-arrival*arrival)/
        (2.*std::max(.05,deceleration));
}

// Use a nominal rollout to aim for the receiver and a lower physical release
// speed for the exit corridor. In the previous match a 3.40 request produced
// 2.02 m/s under pressure; using the request as the real speed here is unsafe.
inline PassDelivery passDelivery(Point ball,Point requested,Point receiver,Field f,
        const std::vector<Point>& opponents,double friction,bool quick=false,bool fromOwnBox=false,
        bool fixed=false,const std::vector<Obstacle>& obstacles={},int receiverId=0,double fixedSpeed=0.) {
    PassDelivery d;
    const auto fail=[&](PassReject reason) { d.reject=reason; return d; };
    const double decay=std::max(.05,friction);
    const double transfer=quick?.88:.94;
    const double arrival=fromOwnBox?.85:1.;
    const double maxTravel=passDeliveryMaxTravel(decay,quick,fromOwnBox);
    const double heading=bearing(ball,requested);
    const double wanted=distance(ball,requested);
    const double range=d.range=fixed?wanted:std::min(wanted,maxTravel);
    d.target=fixed?requested:polar(ball,range,heading);
    if (range<(fromOwnBox?1.15:.85) || (fixed && range>maxTravel+.18)) return fail(PassReject::range);
    if (!inside(d.target,f)) return fail(PassReject::field);
    const bool danger=fromOwnBox || ball.x<-f.x+f.penaltyLength+.70;
    if (danger && (d.target.x<ball.x-.20 ||
        (fromOwnBox && d.target.x<ball.x+.45 && std::abs(d.target.y)<std::abs(ball.y)+.55)))
        return fail(PassReject::ownGoal);

    const Point ray{std::cos(heading),std::sin(heading)};
    const auto considerSpace=[&](Point p,double width) {
        const auto along=team_play::dot({p.x-ball.x,p.y-ball.y},ray);
        if (along<=.035 || along>=range+.07) return PassReject::none;
        const bool exit=along<=1.05;
        const double margin=.5*width+(exit?.11+.12*std::max(0.,along):.10);
        if (edgeDistance(ball,d.target,p)<margin) {
            d.blocker=p;
            return exit?PassReject::departureBlocked:PassReject::laneBlocked;
        }
        return PassReject::none;
    };
    for (const auto& o:obstacles) {
        if (receiverId>0 && o.teammate==receiverId) continue;
        if (const auto hit=considerSpace(o.position,o.width); hit!=PassReject::none) {
            d.blockerKind=o.teammate ? "teammate" : "unassigned_body";
            return fail(hit);
        }
    }
    for (const auto& o:opponents)
        if (const auto hit=considerSpace(o,.36); hit!=PassReject::none) {
            d.blockerKind="rival";
            return fail(hit);
        }

    const double input=d.speed=fixedSpeed>0.?fixedSpeed:
        std::clamp(std::sqrt(2.*decay*range+arrival*arrival)/transfer,
                   fromOwnBox?1.8:1.65,kick_distance::maxSpeed);
    d.length=input*input/(2.*kick_distance::nativeBallDeceleration);
    const double launch=input*transfer;
    const double flight=d.ballTime=pass_plan::flightTime(range,launch,decay);
    if (!std::isfinite(flight)) return fail(PassReject::range);
    const double mateDistance=distance(receiver,d.target);
    const double mateArrival=d.mateTime=.15+std::max(0.,mateDistance-.20)/.90;
    if (mateDistance>std::min(fromOwnBox?1.35:1.65,.42+.88*flight)) return fail(PassReject::receiverLate);
    // The first metre uses a slower release speed. Every rival checks the
    // same ball positions and arrival times, in the same order.
    constexpr std::array exitDistances{.14,.28,.44,.63,.83,1.02};
    struct Sample { Point position; double time; };
    std::array<Sample,exitDistances.size()> samples;
    unsigned count=0;
    if (!opponents.empty()) {
        const double exitSpeed=(quick?.60:.73)*input;
        for (double x:exitDistances) {
            if (x>range) break;
            const double t=pass_plan::flightTime(x,exitSpeed,decay);
            if (!std::isfinite(t)) break;
            samples[count++]={{ball.x+x*ray.x,ball.y+x*ray.y},t};
        }
    }
    double race=1.;
    for (auto o:opponents) {
        const double along=team_play::dot({o.x-ball.x,o.y-ball.y},ray);
        if (along<=-.12) continue;
        const double near=distance(ball,o);
        if (along<.04 && near>.50) continue;
        const auto lost=[&](PassReject why, double eta) {
            d.blocker=o; d.blockerKind="rival"; d.rivalTime=eta;
            return fail(why);
        };
        const auto rivalArrival=[&](Point p,bool exit) {
            return (exit && near<1.35?.07:.18)+std::max(0.,distance(o,p)-.26)/1.10;
        };
        for (unsigned i=0;i<count;++i) {
            const auto& [p,t]=samples[i];
            const double rival=rivalArrival(p,true);
            d.exitMargin=std::min(d.exitMargin,rival-t);
            if (rival+.03<t && rival+.08<.15+std::max(0.,distance(receiver,p)-.20)/.90)
                return lost(PassReject::departureRace, rival);
            if (rival<t+.12) race=std::min(race,.74);
        }
        const double atTarget=rivalArrival(d.target,false);
        if (atTarget+.14<mateArrival) return lost(PassReject::targetLost, atTarget);
        // From our own box, allow time to control the pass, not just arrive
        // first. A receiver already waiting there can still lose the rebound.
        if (fromOwnBox && atTarget<flight+.45) return lost(PassReject::targetLost, atTarget);
        if (atTarget<flight+.14) race=std::min(race,danger?.62:.76);
        for (double x=1.10;x<range-.22;x+=.42) {
            const Point p{ball.x+x*ray.x,ball.y+x*ray.y};
            const double t=pass_plan::flightTime(x,launch,decay);
            const double rival=rivalArrival(p,false);
            if (rival+.12<t && rival+.15<.15+std::max(0.,distance(receiver,p)-.20)/.90) {
                if (danger || quick) return lost(PassReject::intercepted, rival);
                race=std::min(race,.55);
            }
        }
    }
    d.race=race;
    d.reject=PassReject::none;
    return d;
}

inline std::vector<Interval> passSectors(Point ball,double base,int receiver,Field f,const std::vector<Mate>& mates,
                                         const std::vector<Point>& opponents,bool restart) {
    std::vector<Interval> blocked;
    const double ballWidth=restart?.19:.38;
    for (auto p:opponents) if (p.x<=f.x+.5*f.goalDepth) addSector(blocked,ball,p,.25+ballWidth+.25,base);
    for (auto m:mates) if (m.id!=receiver && m.position.x<=f.x+.5*f.goalDepth)
        addSector(blocked,ball,m.position,.20+ballWidth+.25,base);
    return freeSectors(std::move(blocked),-180.*degree,180.*degree);
}

inline Pass evaluate(Point ball,Point target,int receiver,Field f,const std::vector<Mate>& mates,
                     const std::vector<Point>& opponents,bool restart=false,const Point* announced=nullptr) {
    const double length=distance(ball,target);
    if (length<.1) return {};
    const double base=bearing(ball,target);
    const auto free=passSectors(ball,base,receiver,f,mates,opponents,restart);
    const double goalSide=team_play::angle(base-bearing(ball,{f.x,0.}))>0.?-1.:1.;
    Pass next{target};
    for (int margin=5; margin>=0; --margin) {
        bool found=false, idealSide=false;
        double combined=-1., angle=base;
        for (double sign:{goalSide,-goalSide}) {
            const bool ideal=sign==goalSide;
            const double maxOffset=(ideal?25.:10.)*degree;
            double nearest=std::numeric_limits<double>::infinity();
            for (auto [lo,hi]:free) {
                if (hi-lo<10.*degree) continue;
                const double limit=std::min(margin*degree,(hi-lo)*.5);
                // findNextFreeAngle corrects only the edge in the direction
                // of the search. The opposite edge stays a valid candidate.
                if (sign>0. && hi>=0.) nearest=std::min(nearest,std::max(0.,lo+limit));
                if (sign<0. && lo<=0.) nearest=std::min(nearest,std::max(0.,-hi+limit));
            }
            if (nearest>maxOffset) continue;
            const auto p=polar(ball,length,base+sign*nearest);
            const double rating=passRating(ball,p,f,opponents);
            const double merit=rating*goalRating(p,f,opponents,true)*(ideal?1.:.6)*(1.-nearest/maxOffset);
            if (merit>combined || (!ideal && merit==0. && combined==0.)) {
                angle=base+sign*nearest; combined=merit; found=true; idealSide=ideal;
            }
        }
        if (found) {
            const auto shifted=polar(ball,length,angle);
            // PlayBall rates the raw PassTargetEvaluator landing point.
            // PassToTeammate later clips the executed endpoint to the field.
            next={clip(shifted,f,.8),passRating(ball,shifted,f,opponents),true};
            // PassTargetEvaluator rates the chosen angle against itself.
            // The deviation penalty selects a side but is not applied twice.
            if (restart)
                next.combinedRating=(idealSide?1.:.6)*next.rating*goalRating(shifted,f,opponents,true);
            break;
        }
    }
    // Like PassTargetEvaluator, keep an announced point while its angle
    // and rating still agree with the current free sector.
    if (announced && inside(*announced,f) && distance(*announced,next.target)<1.) {
        const double previousHeading=bearing(ball,*announced);
        const double offset=team_play::angle(previousHeading-base);
        const bool angleFree=std::any_of(free.begin(),free.end(),[&](const Interval& interval) {
            return interval.second-interval.first>=10.*degree && offset>interval.first && offset<interval.second;
        });
        if (std::abs(team_play::angle(previousHeading-bearing(ball,next.target)))<6.*degree &&
            angleFree) {
            const double value=passRating(ball,*announced,f,opponents);
            if (value>.01 && value>=.85*next.rating)
                return {*announced,value,true,true};
        }
    }
    return next;
}

// Uncertain positions affect ranking only. Keep them out of passDelivery's
// collision and arrival checks, including when rechecking an agreed target.
struct PassRisk {
    Point position;
    double penalty;
};

inline double passConfidence(Point ball, Point target, const std::vector<PassRisk>& risks) {
    double penalty = 0.;
    for (const auto& risk : risks) {
        const double gap = edgeDistance(ball, target, risk.position);
        // Overlapping sightings and a hidden wall can refer to the same player.
        penalty = std::max(penalty, risk.penalty * (1. - scale(gap, .30, 1.50)));
    }
    return 1. - penalty;
}

// A search reads only the current frame. Each ray can be scored independently,
// but the winner and first rejection are always selected in candidate order.
struct DeliverySearch {
    Point ball;
    Mate mate;
    Field field;
    const std::vector<Point>& rivals;
    const std::vector<Obstacle>& obstacles;
    double decay;
    bool quick, fromOwnBox, restart;
    const std::vector<PassRisk>& risks;

    static constexpr std::array shortenings{0.,.45,.90};
    static constexpr std::array angles{0.,7.,-7.,14.,-14.,21.,-21.};
    // Allow space for the receiver and optional nominal target before the grid.
    static constexpr unsigned maxTargets=2+shortenings.size()*angles.size();
    struct Targets {
        std::array<Point,maxTargets> points;
        unsigned count=0;
        void add(Point p) { points[count++]=p; }
    };
    struct Score {
        PassDelivery pass;
        double value=-1.;
        void consider(const Score& next) {
            if (next.pass.valid()) {
                if (next.value>value) *this=next;
            } else if (!pass.valid() && pass.range==0.) pass=next.pass;
        }
    };

    Targets targets(const std::vector<Mate>& mates,const Point* old) const {
        const auto nominal=evaluate(ball,mate.position,mate.id,field,mates,rivals,fromOwnBox || restart,old);
        Targets out;
        out.add(mate.position);
        if (nominal.free && distance(mate.position,nominal.target)>.08) out.add(nominal.target);
        const double range=distance(ball,mate.position);
        const double forward=bearing(ball,mate.position);
        for (double shortBy:shortenings) {
            if (range-shortBy<(fromOwnBox?1.15:.85)) continue;
            for (double a:angles) {
                if (a==0. && shortBy==0.) continue;
                out.add(polar(ball,range-shortBy,forward+a*degree));
            }
        }
        return out;
    }
    double merit(const PassDelivery& p) const {
        return p.race * passConfidence(ball, p.target, risks) *
                   (.58 + .42 * passRating(ball, p.target, field, rivals)) -
               .13 * distance(mate.position, p.target);
    }
    Score incumbent(const Point* old,double oldSpeed) const {
        if (!old) return {};
        const auto p=passDelivery(ball,*old,mate.position,field,rivals,decay,quick,fromOwnBox,true,
                                  obstacles,mate.id,oldSpeed);
        // A small rating gain is not worth moving a teammate who already
        // saw this point. The old ray still has to pass the same safety checks.
        return {p,p.valid()?merit(p)+.15:-1.};
    }
    Score score(Point target) const {
        if (restart) target=clip(target,field,.80);
        auto p=passDelivery(ball,target,mate.position,field,rivals,decay,quick,fromOwnBox,false,obstacles,mate.id);
        if (p.valid()) {
            const Point canonical{team_play::coordinate(p.target.x)/8.,team_play::coordinate(p.target.y)/8.};
            p=passDelivery(ball,canonical,mate.position,field,rivals,decay,quick,fromOwnBox,true,obstacles,mate.id);
        }
        return {p,p.valid()?merit(p):-1.};
    }
    PassDelivery serial(const std::vector<Mate>& mates,const Point* old,double oldSpeed) const {
        const auto options=targets(mates,old);
        auto best=incumbent(old,oldSpeed);
        for (unsigned i=0;i<options.count;++i) best.consider(score(options.points[i]));
        return best.pass;
    }
};

// Evaluate both sides of the preferred B-Human pass angle, with shorter
// targets when needed. Check the actual segment sent to the receiver after
// limiting the range and quantizing to the common radio field coordinates.
inline PassDelivery searchDelivery(Point ball, Mate mate, Field field, const std::vector<Mate>& mates,
                                   const std::vector<Point>& rivals, const std::vector<Obstacle>& obstacles,
                                   double decay, bool quick, bool fromOwnBox = false,
                                   const Point* old = nullptr, double oldSpeed = 0., bool restart = false,
                                   const std::vector<PassRisk>& risks = {}) {
    return DeliverySearch{ball,mate,field,rivals,obstacles,decay,quick,fromOwnBox,restart,risks}
        .serial(mates,old,oldSpeed);
}
}  // namespace bhuman_play_ball
