#pragma once
#include "utils/play_ball/pass.h"
#include <random>

namespace formation {
using team_play::Point;
using team_play::distance;
enum class Role { defender, midfielder, forward };
struct Slot { Point home; Role role; int priority; };
struct Assignment {
    std::vector<Slot> slots;
    std::vector<int> indices;
    std::vector<double> costs;
    bool mirrored = false;
};

// Behavior::assignPositions: enumerate the subsets allowed by the tactic's
// priority groups, including both mirror variants. Compare sorted trip
// lengths, starting with the longest. Signed costs reward the last claim.
inline Assignment assign(const std::vector<team_play::Player>& players,
                         const std::vector<Slot>& slots, int requiredMirror = -1) {
    Assignment best;
    const int n=static_cast<int>(players.size()), m=static_cast<int>(slots.size());
    if (n==0 || n>m || m>4) return best;
    std::vector<int> order;
    order.reserve(m);
    std::vector<double> cost(n);
    for (bool mirror : {false,true}) {
        if (requiredMirror >= 0 && mirror != (requiredMirror != 0)) continue;
        auto layout=slots;
        if (mirror) for (auto& s:layout) s.home.y=-s.home.y;
        // All permutations share these trips. On conflicting radio reports
        // only the first claimant of a slot receives the retention bonus.
        double trips[4][4];
        for (int j=0;j<m;++j) {
            const auto claim=std::find_if(players.begin(),players.end(),[&](const auto& p) {
                return p.previous==j;
            });
            for (int i=0;i<n;++i)
                trips[i][j]=distance(players[i].pose,layout[j].home)-
                    (claim!=players.end() && claim->id==players[i].id ? 1. : 0.);
        }
        for (unsigned mask=1;mask<(1u<<m);++mask) {
            order.clear();
            int maxPriority=0;
            for (int i=0;i<m;++i) if (mask&(1u<<i)) {
                order.push_back(i);
                maxPriority=std::max(maxPriority,slots[i].priority);
            }
            if (static_cast<int>(order.size())!=n) continue;
            bool subset=true;
            for (int i=0;i<m;++i)
                if (slots[i].priority<maxPriority && !(mask&(1u<<i))) subset=false;
            if (!subset) continue;
            do {
                for (int i=0;i<n;++i) cost[i]=trips[i][order[i]];
                std::sort(cost.begin(),cost.end(),std::greater<double>{});
                if (best.costs.empty() || cost<best.costs) {
                    best.slots=layout;
                    best.indices=order;
                    best.costs=cost;
                    best.mirrored=mirror;
                }
            } while (std::next_permutation(order.begin(),order.end()));
        }
    }
    return best;
}

inline double gaussian(double d,double sigma) { return std::exp(-.5*d*d/(sigma*sigma)); }
inline double lineDistance(Point p,Point from,Point to) {
    const double x=to.x-from.x,y=to.y-from.y;
    return std::abs(x*(p.y-from.y)-y*(p.x-from.x))/std::max(.01,std::hypot(x,y));
}
inline double lineSide(Point p,Point from,Point to) {
    return (to.x-from.x)*(p.y-from.y)-(to.y-from.y)*(p.x-from.x);
}

using Region=std::vector<Point>;
inline Region voronoi(const Assignment& layout,int own,Point field) {
    Region region{{-field.x,-field.y},{field.x,-field.y},{field.x,field.y},{-field.x,field.y}};
    const auto home=layout.slots[own].home;
    // Player permutation can change without changing the occupied slots.
    // Use slot order so equivalent cells have the same vertex order.
    for (size_t i=0;i<layout.slots.size();++i) {
        if (int(i)==own || std::find(layout.indices.begin(),layout.indices.end(),int(i))==layout.indices.end())
            continue;
        const auto other=layout.slots[i].home;
        const Point toward{other.x-home.x,other.y-home.y};
        if (std::hypot(toward.x,toward.y)<1e-6) continue;
        const Point mid{(other.x+home.x)*.5,(other.y+home.y)*.5};
        const auto signedSide=[&](Point p) { return team_play::dot(toward,{p.x-mid.x,p.y-mid.y}); };
        Region clipped;
        auto previous=region.back();
        double prevSide=signedSide(previous);
        for (const auto current:region) {
            const double curSide=signedSide(current);
            if ((prevSide>0.)!=(curSide>0.)) {
                const double t=prevSide/(prevSide-curSide);
                clipped.push_back({previous.x+t*(current.x-previous.x),previous.y+t*(current.y-previous.y)});
            }
            if (curSide<=0.) clipped.push_back(current);
            previous=current;
            prevSide=curSide;
        }
        region=std::move(clipped);
        if (region.empty()) break;
    }
    return region;
}
inline bool contains(const Region& region,Point p) {
    if (region.size()<3) return false;
    for (size_t i=0;i<region.size();++i)
        if (lineSide(p,region[i],region[(i+1)%region.size()]) < -1e-8) return false;
    return true;
}
inline Point clipTo(const Region& region,Point p) {
    if (region.empty() || contains(region,p)) return p;
    Point best=region.front();
    double dist=distance(best,p);
    for (size_t i=0;i<region.size();++i) {
        const auto a=region[i], b=region[(i+1)%region.size()];
        const Point ap{p.x-a.x,p.y-a.y}, ab{b.x-a.x,b.y-a.y};
        const double t=std::clamp(team_play::dot(ap,ab)/std::max(1e-12,team_play::dot(ab,ab)),0.,1.);
        const Point candidate{a.x+t*ab.x,a.y+t*ab.y};
        if (const double d=distance(candidate,p);d<dist) {dist=d;best=candidate;}
    }
    return best;
}
inline double edgeAlongRay(const Region& region,Point base,Point p) {
    if (distance(base,p)<1e-8) return std::numeric_limits<double>::infinity();
    double exit=std::numeric_limits<double>::infinity(), border=exit;
    for (size_t i=0;i<region.size();++i) {
        const auto a=region[i], b=region[(i+1)%region.size()];
        if (distance(a,b)<1e-8) continue;
        const double from=lineSide(base,a,b), to=lineSide(p,a,b);
        if (to>=from) continue;
        if (const double fraction=from/(from-to);fraction<exit) {
            exit=fraction;
            border=lineDistance(p,a,b);
        }
    }
    return border;
}
inline double nearestTeammate(Point p,const std::vector<Point>& teammates) {
    double dist=std::numeric_limits<double>::infinity();
    for (auto t:teammates) dist=std::min(dist,distance(p,t));
    return dist;
}

// RatingRole.{h,cpp}, roleRatingRole.cfg and per-role overrides.
// Keep one target history and one random stream per robot. The role latch
// substitutes for MotionInfo's executed stand/walk state on the velocity API.
struct SupportState {
    static constexpr size_t sampleCount=20;
    std::mt19937 random;
    bool seeded=false, engaged=false, walking=false;
    Role role=Role::defender;
    Region region;
    Point position, target, total;
    std::array<Point,sampleCount> samples{};
    size_t count=0, next=0;
    double searchAt=0.;

    void reset() { engaged=walking=false; count=next=0; total={}; }
    Point add(Point p) {
        if (count==sampleCount) {
            total.x-=samples[next].x;
            total.y-=samples[next].y;
        } else ++count;
        samples[next]=p;
        next=(next+1)%sampleCount;
        total.x+=p.x;
        total.y+=p.y;
        return count==sampleCount ? Point{total.x/count,total.y/count} : p;
    }
};
inline bool shouldWalk(Role role,bool wasWalking,bool inside,Point offset,double yawError,
                       double targetRating,double selfRating,double nearest) {
    if (targetRating<=0.) return wasWalking || !inside;
    const double start=role==Role::defender?.30:role==Role::midfielder?.70:.75;
    const double stop=role==Role::defender?.10:role==Role::midfielder?.30:.60;
    const double gain=(targetRating-selfRating)/targetRating;
    const double turn=std::abs(team_play::angle(yawError));
    if (!wasWalking)
        return !inside || turn>35.*bhuman_play_ball::degree ||
            (gain>start && (std::abs(offset.x)>.25 || std::abs(offset.y)>.25));
    const bool done=inside && turn<20.*bhuman_play_ball::degree &&
        ((nearest>=1.5 && gain<stop) || (std::abs(offset.x)<.15 && std::abs(offset.y)<.15));
    return !done;
}
template<class Rating>
Point ascend(Point p,Point home,const Region& region,const Rating& rating) {
    const auto original=clipTo(region,p);
    constexpr int iterations=10;
    for (int i=0;i<iterations;++i) {
        p=clipTo(region,p);
        const double ratio=1.-static_cast<double>(i)/iterations;
        const double delta=.10*ratio;
        const double xdir=p.x<home.x?1.:-1., ydir=p.y<home.y?1.:-1.;
        const double value=rating(p);
        const double dx=xdir*(rating({p.x+xdir*delta,p.y})-value);
        const double dy=ydir*(rating({p.x,p.y+ydir*delta})-value);
        if (const double n=std::hypot(dx,dy);n>0.) {
            p.x+=.10*ratio*dx/n;
            p.y+=.10*ratio*dy/n;
        }
    }
    return contains(region,p)?p:original;
}
struct Support {
    Point position;
    double yaw=0., targetRating=0., selfRating=0.;
    bool walk=false;
};
// The wall handles the ball. The central midfielder covers the incoming
// pass, not a lane for our own taker. Without an identified receiver keep
// the assigned central home; do not follow the ball out to the touchline.
inline Point throwInScreen(Point home,const Region& cell,Point ball,bhuman_play_ball::Field field,
                           const std::vector<Point>& receivers,const std::vector<Point>& teammates) {
    Point best=home;
    double bestCost=std::numeric_limits<double>::infinity();
    for (const auto receiver:receivers) {
        if (!std::isfinite(receiver.x) || !std::isfinite(receiver.y) ||
            std::abs(receiver.x)>field.x || std::abs(receiver.y)>field.y ||
            receiver.x>field.circleRadius || std::abs(receiver.y)>=std::abs(ball.y)-.6) continue;
        const double range=distance(ball,receiver);
        if (range<field.circleRadius+.65 || nearestTeammate(receiver,teammates)<.65) continue;
        const Point mark{receiver.x+.60*(ball.x-receiver.x)/range,
                         receiver.y+.60*(ball.y-receiver.y)/range};
        const auto target=clipTo(cell,mark);
        if (distance(target,mark)>.55) continue; // another cell owns this lane
        const double cost=distance(receiver,{-field.x,0.})+.5*distance(home,target);
        if (cost<bestCost) {bestCost=cost;best=target;}
    }
    return best;
}
inline Support support(SupportState& state,const Assignment& layout,int own,Point robot,double yaw,
                       Point ball,bool ballKnown,bhuman_play_ball::Field field,
                       const std::vector<Point>& teammates,const std::vector<Point>& opponents,
                       double now,unsigned robotSeed,Point advertised,bool ownRestart=false,
                       double goalKickHalfWidth=0.,const std::vector<Point>* throwInReceivers=nullptr,
                       double rolloutDeceleration=.30) {
    const auto& slot=layout.slots[own];
    const auto home=slot.home;
    auto region=voronoi(layout,own,{field.x,field.y});
    if (region.size()<3) {state.reset();return {home,yaw,0.,0.,true};}
    const bool changed=!state.engaged || slot.role!=state.role || state.region.size()!=region.size() ||
        !std::equal(state.region.begin(),state.region.end(),region.begin(),
                   [](Point a,Point b){return distance(a,b)<1e-6;});
    if (changed || now<state.searchAt) {
        state.reset();
        state.engaged=true;
        state.role=slot.role;
        state.position=robot;
        state.target=clipTo(region,robot);
        state.region=std::move(region);
    }
    if (!state.seeded) {
        state.random.seed(0x52415445u+robotSeed);
        state.seeded=true;
    }
    const auto& cell=state.region;
    const Point ourGoal{-field.x,0.}, theirGoal{field.x,0.};
    const auto center=clipTo(cell,home);
    const bool defend=slot.role==Role::defender, middle=slot.role==Role::midfielder;
    const bool screenThrow=middle && ballKnown && !ownRestart && throwInReceivers;
    auto base=screenThrow ? throwInScreen(center,cell,ball,field,*throwInReceivers,teammates) :
        middle && ballKnown && !ownRestart && ball.x>0. ?
        clipTo(cell,{home.x+.5*ball.x,home.y+(ball.y-home.y)*std::min(.5,ball.x)}) : center;
    // Project a distant midfield home into the current pass envelope. Keep
    // this a scoring preference, never a gate on a longer actual delivery.
    const bool outlet=middle && ownRestart && ballKnown && goalKickHalfWidth>0.;
    double preferred=5.;
    if (outlet) {
        const bool deep=ball.x<=-field.x+field.penaltyLength && std::abs(ball.y)<=field.penaltyHalfWidth;
        preferred=std::clamp(bhuman_play_ball::passDeliveryMaxTravel(rolloutDeceleration,false,deep)-.40,3.3,5.);
        if (distance(ball,base)>preferred) {
            base=clipTo(cell,bhuman_play_ball::polar(ball,preferred,bhuman_play_ball::bearing(ball,base)));
            // A diagonal projection may put the only outlet inside the
            // clearance lane. In that case favour the ball's own wing.
            if (std::abs(base.y)<goalKickHalfWidth) {
                const double y=std::copysign(goalKickHalfWidth+.35,ball.y);
                const double dy=y-ball.y;
                base=clipTo(cell,{ball.x+std::sqrt(std::max(0.,preferred*preferred-dy*dy)),y});
            }
        }
    }
    double farthest=0.;
    if (middle && ballKnown)
        for (auto p:cell) farthest=std::max(farthest,distance(ball,p));
    const double ballMin=std::min(.5*farthest,3.);
    const bool left=lineSide(robot,ball,theirGoal)>0.;
    // The opponent's threat and marking point stay fixed throughout the
    // gradient search. Only the distance to a trial position changes.
    struct Mark { Point position; double weight; };
    std::vector<Mark> marks;
    if (defend && ballKnown) {
        marks.reserve(opponents.size());
        for (auto o:opponents) {
            const double r=distance(o,ourGoal);
            if (r<.01) continue;
            marks.push_back({{o.x+(ourGoal.x-o.x)*.75/r,o.y-o.y*.75/r},
                             .8*(1.-bhuman_play_ball::opponentRating(o,field))});
        }
    }
    const auto rating=[&](Point p) {
        if (!contains(cell,p)) return 0.;
        const double border=std::max(0.,std::min(field.x-std::abs(p.x),field.y-std::abs(p.y)));
        const double spacing=1.-gaussian(nearestTeammate(p,teammates),1.);
        const double homeRating=gaussian(distance(p,base),2.);
        const double continuity=.50+.50*gaussian(distance(p,advertised),1.);
        const double borderRating=1.-gaussian(border,.6);
        if (!ballKnown) return homeRating*spacing*borderRating;
        if (screenThrow)
            return gaussian(distance(p,base),.70)*spacing*borderRating;
        if (!outlet && p.x>=ball.x && (lineSide(p,ball,theirGoal)>0.)!=left) return 0.;
        const double range=distance(ball,p);
        if (defend) {
            double marking=.20;
            for (const auto& mark:marks)
                marking+=mark.weight*gaussian(distance(mark.position,p),.5);
            const double screen=p.x<ball.x ? .20+.80*gaussian(lineDistance(p,ball,ourGoal),.75) : .2;
            const double restartSpacing=ownRestart ? .25+.75*gaussian(range-4.,1.) : 1.;
            return homeRating*spacing*borderRating*screen*std::min(1.,marking)*continuity*restartSpacing;
        }
        // PassEvaluationProvider::isClearLineFree: keep attacking support
        // out of the goal-kick clearance corridor. Not a pass-distance gate.
        const bool inClearLane=goalKickHalfWidth>0. && std::abs(p.y)<goalKickHalfWidth &&
            p.x>=std::max(ball.x,-field.x+field.goalAreaLength) && p.x<=field.circleRadius;
        const double pass=inClearLane ? .01 : bhuman_play_ball::passRating(ball,p,field,opponents);
        const double ballRatio=ballMin>1e-3 ? .1+.9*bhuman_play_ball::scale(range,ballMin*.5,ballMin) : 1.;
        const double ballRating=middle ? (.5+.5*gaussian(range-preferred,1.))*ballRatio : 1.-gaussian(range,1.);
        const double cellRating=1.-gaussian(edgeAlongRay(cell,center,p),.05);
        if (middle) {
            if (ownRestart) return ballRating*cellRating*homeRating*pass*
                (.5+.5*bhuman_play_ball::goalRating(p,field,opponents,true));
            return ballRating*spacing*homeRating*borderRating*cellRating*continuity*pass;
        }
        const double goal=bhuman_play_ball::goalRating(p,field,opponents,true);
        const double value=homeRating*spacing*borderRating*cellRating*pass*ballRating*continuity;
        return .99999*value*goal+
            .00001/8.*(homeRating+goal+pass+ballRating+borderRating+cellRating+continuity+spacing);
    };
    const double selfRating=rating(robot);
    // Use one sample per available cognition frame. ROS may tick several
    // times between adjacent simulator snapshots; never smooth duplicates.
    if (state.count==0 || now-state.searchAt>=.016) {
        std::normal_distribution<double> normal(0.,1.);
        const auto sample=clipTo(cell,{home.x+normal(state.random),home.y+normal(state.random)});
        const auto old=state.position;
        const double previousScore=1.2*rating(old), sampleScore=rating(sample);
        auto seed=previousScore>selfRating && previousScore>sampleScore ? old :
            selfRating>sampleScore ? robot : sample;
        if ((screenThrow || outlet) && rating(base)>std::max({previousScore,selfRating,sampleScore})) seed=base;
        state.position=ascend(seed,outlet?base:center,cell,rating);
        if (outlet && rating(state.position)<rating(seed)) state.position=seed;
        state.target=state.add(state.position);
        state.searchAt=now;
    }
    const auto target=state.target;
    const double targetYaw=ballKnown && distance(ball,robot)>1e-3 ?
        std::atan2(ball.y-robot.y,ball.x-robot.x):yaw;
    const double targetRating=rating(target);
    state.walking=shouldWalk(slot.role,state.walking,contains(cell,robot),
        {target.x-robot.x,target.y-robot.y},targetYaw-yaw,targetRating,selfRating,nearestTeammate(robot,teammates));
    return {target,targetYaw,targetRating,selfRating,state.walking};
}

// Keep the RatingRole target inside its own cell when a temporary path
// adjustment yields to a pass. Otherwise two roles can inherit the same
// safe point outside their cells. If there's no place in our cell on that
// side of the pass, stand until the lane clears rather than crossing it.
struct LaneTarget { Point position; bool walk; };
inline LaneTarget restrictPassYield(const Region& region, Point robot, Point adjusted,
                                   Point origin, Point target) {
    const auto clipped = clipTo(region, adjusted);
    const Point segment{target.x-origin.x, target.y-origin.y};
    const double length = std::hypot(segment.x, segment.y);
    if (length < 1.) return {clipped, distance(robot, clipped) > .025};
    const Point ray{segment.x/length, segment.y/length};
    const Point relative{clipped.x-origin.x, clipped.y-origin.y};
    const double along = team_play::dot(ray, relative);
    const double across = ray.x*relative.y-ray.y*relative.x;
    const double width = .49+.10*std::clamp(along,.40,5.);
    if (along >= .40 && along <= length && std::abs(across) < width)
        return {robot, false};
    return {clipped, distance(robot, clipped) > .025};
}
}
