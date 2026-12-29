#pragma once
#include "utils/active_player.h"
#include "utils/formation.h"
#include "utils/kick_distance.h"
#include "utils/pass_plan.h"
#include "utils/play_ball/pass_identity.h"
#include <array>

namespace set_play {
using team_play::Point;
enum class Kind { none, direct, indirect, penalty, throwIn, goalKick, corner };
inline Kind decode(int modern, int legacy, bool v20) {
    if (v20) switch (modern) {
        case 1: return Kind::direct; case 2: return Kind::indirect; case 3: return Kind::penalty;
        case 4: return Kind::throwIn; case 5: return Kind::goalKick; case 6: return Kind::corner;
        default: return Kind::none;
    }
    switch (legacy) {
        case 4: return Kind::direct; case 5: return Kind::indirect; case 6: return Kind::penalty;
        case 7: return Kind::corner; case 8: return Kind::goalKick; case 9: return Kind::throwIn;
        default: return Kind::none;
    }
}
inline const char* name(Kind k) {
    switch (k) {
        case Kind::throwIn: return "throw_in"; case Kind::goalKick: return "goal_kick";
        case Kind::corner: return "corner"; case Kind::direct: return "direct_free_kick";
        case Kind::indirect: return "indirect_free_kick"; default: return "none";
    }
}
struct Pitch { double x,y,penX,penY,boxX,boxY,mark,post,circle; };
// GameState::isFreeKick. Kick-offs and penalties have separate skills.
inline bool isFreeKick(Kind kind) {
    return kind==Kind::direct || kind==Kind::indirect || kind==Kind::throwIn ||
           kind==Kind::goalKick || kind==Kind::corner;
}
inline bool placedRestart(Kind kind) {
    return kind==Kind::throwIn || kind==Kind::goalKick || kind==Kind::corner;
}
inline int restartContext(Kind kind, bool own) {
    return static_cast<int>(kind) + (own ? 8 : 0);
}
inline bool ownFreeKickContext(int context) {
    return isFreeKick(static_cast<Kind>(context - restartContext(Kind::none, true)));
}
inline bool firstTakerVote(int context, int taker, int previousTaker) {
    return taker && !previousTaker && ownFreeKickContext(context);
}
// Allow for hand placement and field-pose error on our restarts. Keep the
// tighter defensive regions and the direction of the restart unchanged.
constexpr double lineInside=1.50, lineOutside=.60;
inline bool cornerObservation(Point b,const Pitch& p,bool own) {
    const double x=own?b.x:-b.x;
    const double inside=own?lineInside:1.12, outside=own?lineOutside:.24;
    return x>=p.x-inside && x<=p.x+outside &&
        std::abs(b.y)>=p.y-inside && std::abs(b.y)<=p.y+outside;
}
inline bool inPlacementRegion(Kind kind, Point b, const Pitch& p, bool own) {
    if (!std::isfinite(b.x) || !std::isfinite(b.y)) return false;
    const double x=own?-b.x:b.x;
    const double y=std::abs(b.y);
    switch (kind) {
        case Kind::goalKick: {
            const double margin=own?.80:.45;
            return x>=p.penX-margin && x<=p.x+(own?.50:.15) && y<=p.penY+margin;
        }
        case Kind::corner: return cornerObservation(b,p,own);
        case Kind::throwIn: return std::abs(b.x)<=p.x+.24 &&
            y>=p.y-(own?lineInside:.92) && y<=p.y+(own?lineOutside:.22);
        case Kind::direct:
        case Kind::indirect: return std::abs(b.x)<=p.x+.25 && y<=p.y+.25;
        default: return false;
    }
}
inline Point ownGoalKickSpot(const Pitch& p,double side) {
    return {-p.boxX,std::copysign(p.boxY,side)};
}

// STOP may still show the ball that went out, even on the same sideline.
inline bool placedBall(Kind kind, Point b, const Pitch& p, bool own,
                       double seenAt, double resumedAt) {
    if (!std::isfinite(seenAt) || !std::isfinite(resumedAt) || resumedAt<=0. ||
        seenAt<resumedAt || !inPlacementRegion(kind,b,p,own)) return false;
    // As in FieldBallProvider, test the two goal-area corners, not the
    // entire penalty area. Allow for K1 pose error (1.11 m on Dec 28).
    return !own || kind!=Kind::goalKick || team_play::distance(b,ownGoalKickSpot(p,b.y))<=1.20;
}

// Only feed fresh, slow observations from the current restart. Replaying
// the same camera timestamp across strategy ticks is not confirmation.
struct PlacementConfirmation {
    Point first{};
    double since=-1.;

    bool observe(Point p,double stamp) {
        if (since<0. || stamp<since || stamp-since>.45 || team_play::distance(first,p)>.45) {
            first=p;
            since=stamp;
            return false;
        }
        return stamp-since>=.05;
    }
};

// Two robots can agree on who should take a restart despite disagreeing
// about the field coordinates. Never use this wider match for a pass ACK.
inline bool sameTakerPlacement(Kind kind, Point a, Point b, const Pitch& p) {
    const double separation=team_play::distance(a,b);
    if (separation<1.25) return true;
    return placedRestart(kind) && separation<=3. && a.y*b.y>0. &&
        inPlacementRegion(kind,a,p,true) && inPlacementRegion(kind,b,p,true);
}

struct TakerAgreement {
    static constexpr double proposalHold = .4, ackTimeout = 1.2;
    int peer = 0; // -1 once more than one teammate has participated
    int lastOtherVoteId = -1;
    double ownerSince = -1., lastOtherVote = -1., since = -1.;

    void observePeer(int id) {
        if (!peer) peer = id;
        else if (peer != id) peer = -1;
    }
    void ownerChanged(double now) {
        ownerSince = now;
        since = -1.;
    }
    // Hold only the local cost ranking before the first broadcast. Votes,
    // unavailability and releases always take precedence.
    bool holdProposal(double now) const {
        return ownerSince >= 0. && now >= ownerSince && now - ownerSince < proposalHold;
    }
    void votedForOther(int sendId, double now) {
        // The radio snapshot is reused for many strategy frames.
        if (lastOtherVoteId == sendId) return;
        lastOtherVoteId = sendId;
        lastOtherVote = now;
        since = -1.;
    }

    // A lost second reply may be tolerated only after a trusted nomination.
    // After crossed votes, require a newer nomination than our last vote
    // for someone else, allowing for the radio clock's 150 ms uncertainty.
    bool timeout(double now, double nominationTime, bool committedSent, bool conflict) {
        if (peer <= 0 || conflict || now < since) {
            since = -1.;
            return false;
        }
        if (since < 0. && nominationTime >= 0. && nominationTime > lastOtherVote + .15)
            since = now;
        return committedSent && since >= 0. && now - since >= ackTimeout;
    }
};
struct Layout {
    std::vector<formation::Slot> slots;
    int tactic;
    int intended = -1;
};
// Default s5v5: all own free kicks share these four position templates.
// Select by recent ball geometry, independently of the referee's shooting
// permission. Keep the chosen shape through the wider invariant region.
enum class Shape { regular, goal, corner, backLine, frontLine };
inline bool keeperCanCompete(Kind kind, Shape shape, bool hasFieldTaker) {
    return !hasFieldTaker || (kind==Kind::goalKick && shape!=Shape::backLine);
}
inline bool matches(Shape shape, Point ball, const Pitch& p, bool keep) {
    const double y = std::abs(ball.y), margin = keep ? 1. : 0.;
    switch (shape) {
        case Shape::goal: return ball.x <= -p.penX + margin && y <= p.penY + margin;
        case Shape::corner:
            return ball.x >= p.x - 1. - margin &&
                std::atan2(y,p.x-ball.x) >= (keep ? 50. : 70.) * bhuman_play_ball::degree;
        case Shape::backLine: return ball.x <= margin && y >= p.penY - margin;
        case Shape::frontLine:
            return ball.x >= -margin && ball.x <= p.x - (keep ? .5 : 1.) && y >= p.penY - margin;
        default: return false;
    }
}
inline Shape ownShape(Point ball, const Pitch& p, Shape previous = Shape::regular) {
    if (matches(previous,ball,p,true)) return previous;
    for (auto shape : {Shape::goal, Shape::corner, Shape::backLine, Shape::frontLine})
        if (matches(shape,ball,p,false)) return shape;
    return Shape::regular;
}
// Config/Behavior/FreeKicks and Tactics from B-Human (LICENSE.bhuman).
// Mirror the whole subset, not just the intended striker.
inline Layout layout(Kind kind,bool own,Point ball,const Pitch& p,Shape selected=Shape::regular) {
    using formation::Role;
    constexpr auto defender=Role::defender, midfielder=Role::midfielder, forward=Role::forward;
    const bool ourHalf=ball.x<=0.;
    if (own) switch (ownShape(ball,p,selected)) {
        case Shape::goal:
            return {{{{0.,-p.y+.7},midfielder,0},{{-p.penX,-p.penY},defender,1},
                {{p.x*.5,p.circle},forward,2},{{0.,1.},midfielder,3}},2};
        case Shape::corner:
            return {{{{p.circle,p.circle},midfielder,0},{{p.penX,p.penY},forward,1},
                {{-p.penX,.35},defender,2},{{p.penX,0.},midfielder,3}},2};
        case Shape::backLine:
            return {{{{-p.circle,p.penY},midfielder,0},{{p.circle,-p.penY},midfielder,1},
                    {{-p.penX,p.boxY},defender,2},{{p.penX,p.y-.2},forward,3}},2,0};
        case Shape::frontLine:
            return {{{{p.circle,p.penY},midfielder,0},{{0.,0.},midfielder,1},
                    {{-.5*p.penX,0.},defender,2},{{p.penX,0.},forward,3}},2,0};
        case Shape::regular: break;
    } else switch (kind) {
        case Kind::goalKick:
            if (ball.x<p.boxX-1. || std::abs(ball.y)>p.boxY+1.) break;
            return {{{{0.,0.},midfielder,0},{{-p.x*.5,p.penY},defender,1},
                {{p.penX-.6,p.boxY},forward,2},{{-p.penX,-p.boxY},defender,3}},1};
        case Kind::corner:
            // Three defending jobs, separate from the elected wall: cut
            // back to the front of the box, short outlet, far post. Homes
            // use field markings and mirror together when the side changes.
            return {{{{-p.penX,.45*p.post},defender,0},{{-p.penX,p.penY},defender,1},
                {{-p.mark,-p.post},defender,2},{{-p.boxX,p.penY},defender,3}},1};
        case Kind::throwIn:
            if (std::abs(ball.y)<p.penY) break;
            if (ourHalf && ball.x>=-p.boxX)
                return {{{{-p.x*.5,0.},midfielder,0},{{-p.mark,p.boxY},defender,1},
                    {{p.circle,0.},forward,2},{{-p.penX,-p.boxY},defender,3}},1};
            if (!ourHalf && ball.x<=p.mark)
                return {{{{0.,0.},midfielder,0},{{-p.x*.5,p.y*.6},defender,1},
                    {{p.x*.5,-p.post},forward,2},{{-p.penX,-p.boxY},defender,3}},1};
            break;
        case Kind::direct:
        case Kind::indirect:
            if (ourHalf && ball.x>=-p.penX && std::abs(ball.y)<=p.penY+1.)
                return {{{{-p.x*.5,p.boxY-.2},midfielder,0},{{-p.x*.7,p.post},defender,1},
                    {{0.,p.circle},forward,2},{{-p.x*.7,-p.post},defender,3}},1};
            if (!ourHalf && ball.x<=p.penX && std::abs(ball.y)<=p.penY)
                return {{{{p.x*.1,p.boxY},midfielder,0},{{-p.x*.4,p.boxY},defender,1},
                    {{p.x*.2,-p.post},forward,2},{{-p.x*.6,-p.boxY},defender,3}},1};
            break;
        default: break;
    }
    if (ball.x>1.)
        return {{{{-p.penX+p.circle,.35},defender,1},{{p.x*.5,0.},forward,2},
            {{0.,1.},midfielder,3},{{-p.circle,-1.},midfielder,3}},2};
    return {{{{-p.penX+p.circle,-p.post},defender,1},{{p.x*.5,0.},forward,2},
        {{-p.penX,p.post},defender,3},{{-p.circle,0.},midfielder,4}},1};
}

inline Point wallTarget(Kind kind,Point ball,const Pitch& pitch) {
    // FreeKickWall is an active role, not a slot removed from the shape.
    const Point towardMark{-pitch.mark-ball.x,-ball.y};
    const double range=std::max(pitch.circle+.55,kind==Kind::goalKick?3.2:1.3);
    const double dist=std::hypot(towardMark.x,towardMark.y);
    if (dist<.01) return {ball.x-range,ball.y};
    return {ball.x+range*towardMark.x/dist,ball.y+range*towardMark.y/dist};
}

// The wall already has a job; reserve the other shirts for the three
// cover slots. assign() picks the highest-priority subset if shorthanded.
inline void reserveCornerWall(std::vector<team_play::Player>& fieldPlayers,int wall) {
    fieldPlayers.erase(std::remove_if(fieldPlayers.begin(),fieldPlayers.end(),
        [wall](const auto& p){return p.id==wall;}),fieldPlayers.end());
}

// Only one slot owns a receiver, even when other defenders do not see
// that shirt. An unobserved lane keeps its zonal home. Prefer the incoming
// side of a visible receiver, but do not follow it out of the home zone.
inline Point cornerCover(const formation::Assignment& roles,int slot,Point anchor,const Pitch& p,
                         const std::vector<Point>& opponents) {
    const Point home=roles.slots[slot].home;
    Point best=home;
    double bestCost=std::numeric_limits<double>::infinity();
    for (Point o:opponents) {
        if (!active_player::finite(o) || o.x>-.20*p.x || o.x<-p.x || std::abs(o.y)>p.y ||
            team_play::distance(o,anchor)<p.circle+.35) continue;
        int owner=-1;
        double closest=std::numeric_limits<double>::infinity();
        for (int i:roles.indices) {
            const double d=team_play::distance(roles.slots[i].home,o);
            if (d<closest || (d==closest && i<owner)) {closest=d;owner=i;}
        }
        if (owner!=slot || closest>2.2) continue;
        const double range=team_play::distance(o,anchor);
        const Point mark{o.x+.55*(anchor.x-o.x)/range,o.y+.55*(anchor.y-o.y)/range};
        const double cost=.6*closest+team_play::distance(o,{-p.x,0.});
        if (cost>=bestCost) continue;
        bestCost=cost;
        const double limit=slot==2?.60:.90;
        const double gain=std::min(1.,limit/std::max(.001,team_play::distance(mark,home)));
        best={home.x+gain*(mark.x-home.x),home.y+gain*(mark.y-home.y)};
    }
    return best;
}

// STOP/SET never uses rolling data to place a defender. Once the placed
// ball actually moves the camera can follow it before the next referee
// packet, but this is a look target only, not permission to play the ball.
inline bool cornerBallLeaving(Point anchor,Point ball,Point v,double age,const Pitch& p) {
    if (!(age>=0. && age<=.23) || !active_player::finite(ball) || !active_player::finite(v) ||
        std::abs(ball.x)>p.x+.15 || std::abs(ball.y)>p.y+.15) return false;
    const Point delta{ball.x-anchor.x,ball.y-anchor.y};
    const double speed=std::hypot(v.x,v.y),range=std::hypot(delta.x,delta.y);
    return range>=.30 && speed>=.55 && team_play::dot(delta,v)>.78*range*speed &&
        std::abs(delta.x*v.y-delta.y*v.x)<.65*speed;
}

// BALL_FREE releases the wall and the new active player immediately. The
// two receivers' markers still have a job while that same delivery is in
// the box: don't send them to an attacking support slot mid-pass.
struct CornerSecondBall {
    int slot=-1;
    Point mark{};
    double lastMoving=-1., releasedAt=-1.;
    void observe(int coverSlot,Point target,double now) {
        if ((coverSlot==0 || coverSlot==1) && active_player::finite(target) && std::isfinite(now))
            *this={coverSlot,target,now,-1.};
    }
    void release(double now) {
        if (slot<0 || !std::isfinite(now) || now<lastMoving || now-lastMoving>.60) *this={};
        else releasedAt=now;
    }
    bool pending(double now,bool freshBall,Point ball,double boxFront,double halfWidth) {
        if (slot<0) return false;
        if (releasedAt<0. || !std::isfinite(now) || now<releasedAt || now-releasedAt>3.5 ||
            (freshBall && (!active_player::finite(ball) || ball.x>boxFront+.75 || std::abs(ball.y)>halfWidth))) {
            *this={};
            return false;
        }
        return freshBall;
    }
};
inline Point opponentWall(Kind kind,Point ball,const Pitch& pitch) {
    // Mirrored FreeKickWall is only a place to check for occlusion.
    const auto wall=wallTarget(kind,{-ball.x,-ball.y},pitch);
    return {-wall.x,-wall.y};
}

struct RestartObstacles {
    static constexpr double freshMs = 550.;
    std::vector<Point> opponents;
    std::vector<bhuman_play_ball::Obstacle> bodies;
    std::vector<bhuman_play_ball::PassRisk> risks;
    bool wallOccluded = false;

    bool opponentNear(Point position) const {
        return std::any_of(opponents.begin(), opponents.end(),
                           [&](Point p) { return team_play::distance(p, position) < .48; });
    }

    void observeRobot(Point position, double halfWidth, bool fallen, bhuman_play_ball::Shirt shirt,
                      const pass_identity::Decision& identity, Point observer = {}, const Point* predictedWall = nullptr,
                      bool uncertainDepth = false) {
        if (!active_player::finite(position))
            return;
        const double radius = halfWidth > 0. ? std::clamp(halfWidth, fallen ? .22 : .11, fallen ? .46 : .27)
                              : fallen       ? .34
                                             : .19;
        const bool weak = uncertainDepth && shirt == bhuman_play_ball::Shirt::unknown && !identity.teammate;
        if (!weak && identity.rival(shirt)) {
            opponents.push_back(position);
        } else {
            bodies.push_back({position, 2. * radius, 0., identity.teammate});
            if (weak || identity.suspected)
                risks.push_back({position, weak ? .30 : pass_identity::riskPenalty});
        }
        if (!predictedWall) return;
        const auto wall = *predictedWall;
        // Only a visible upright body in front of the predicted spot can hide it.
        const Point ray{wall.x - observer.x, wall.y - observer.y};
        const Point offset{position.x - observer.x, position.y - observer.y};
        const double depth = team_play::dot(offset, ray);
        if (!fallen && !wallOccluded && depth > 0. &&
            team_play::distance(observer, position) + .35 < team_play::distance(observer, wall) &&
            bhuman_play_ball::edgeDistance(observer, wall, position) <= radius)
            wallOccluded = true;
    }

    void rememberOpponent(Point position, double ageMs, unsigned sightings) {
        const double expiryMs = sightings >= 3 ? 2200. : 850.;
        if (!active_player::finite(position) || !(ageMs >= 0. && ageMs < expiryMs) || opponentNear(position))
            return;
        // Bridge dropped frames for the same 550 ms as a fresh visual observation.
        // Older tracks decay to zero at the visual tracker's expiry time.
        if (ageMs <= freshMs)
            opponents.push_back(position);
        else
            risks.push_back({position, .35 * (expiryMs - ageMs) / (expiryMs - freshMs)});
    }

    // The camera deliberately leaves the lane during a sweep. Rebuild the
    // scene from tracks, never from successive copies of the same image.
    void rememberScanned(Point p, double ageMs, unsigned sightings, double radius, bool fallen,
                         bhuman_play_ball::Shirt shirt, const pass_identity::Decision& id, bool weakDepth) {
        const bool rival = shirt == bhuman_play_ball::Shirt::opponent;
        const double lifetime = rival ? pass_identity::opponentLifetime : pass_identity::scanGap;
        if (sightings < 3 || !(ageMs >= 0. && ageMs < 1000. * lifetime)) {
            if (rival) rememberOpponent(p, ageMs, sightings);
            return;
        }
        if (!opponentNear(p)) observeRobot(p, radius, fallen, shirt, id, {}, nullptr, weakDepth);
    }

    void addOccludedWallRisk(Point wall) {
        if (wallOccluded && !opponentNear(wall))
            risks.push_back({wall, .12});
    }
};

struct WallCandidate {
    int id;
    Point pose;
    double yaw;
    bool seesPlacement;
};
// Behavior::determineActiveAgent bids for the pose 1.1 m toward the own
// mark. This is separate from the game-legal FreeKickWall destination.
inline int wallProposal(const std::vector<WallCandidate>& players,int incumbent,Point ball,const Pitch& pitch) {
    const double heading=std::atan2(ball.y,ball.x+pitch.mark);
    const Point reference{ball.x-1.10*std::cos(heading),ball.y-1.10*std::sin(heading)};
    int best=0;
    double time=std::numeric_limits<double>::infinity();
    for (const auto& p:players) {
        const double bid=active_player::reachPose(p.pose,p.yaw,reference,heading,active_player::kElectionWalkRate)+
            (p.seesPlacement?0.:3.)-(p.id==incumbent?active_player::stability:0.);
        if (bid<time || (bid==time && p.id<best)) {best=p.id;time=bid;}
    }
    return best;
}
// All fresh reports, including the keeper's, may vote on the wall player.
// Hold an available wall while reports disagree; all other players keep
// covering their assigned cells. This uses the existing restart owner byte.
inline int agreedWall(const std::vector<WallCandidate>& players,int incumbent,
                      const std::vector<int>& proposals,int electorate) {
    const auto eligible=[&](int id) {
        return std::any_of(players.begin(),players.end(),[&](const auto& p){return p.id==id;});
    };
    for (const auto& player:players)
        if (std::count(proposals.begin(),proposals.end(),player.id)>electorate/2)
            return player.id;
    return eligible(incumbent)?incumbent:0;
}
struct FreeKickWall {
    Point point;
    bool valid=false;
    Point update(Kind kind,Point ball,const Pitch& pitch) {
        const auto target=wallTarget(kind,ball,pitch);
        const Point change{target.x-point.x,target.y-point.y};
        const double dir=std::atan2(-ball.y,-pitch.mark-ball.x);
        const Point along{std::cos(dir),std::sin(dir)};
        if (!valid || std::abs(team_play::dot(change,along))>.50 ||
            std::abs(team_play::dot(change,{-along.y,along.x}))>.30) {
            point=target;
            valid=true;
        }
        return point;
    }
};
inline bool directAllowed(Kind kind,bool allowGoalKickShot=false) {
    return (kind==Kind::goalKick && allowGoalKickShot) || kind==Kind::corner || kind==Kind::direct;
}
inline double waitRating(double elapsed,int secondsRemaining) {
    // PassToTeammate tapers the 0.7 target quality to zero by state end.
    const double total=elapsed+std::max(0,secondsRemaining);
    return std::max(.01,.70*(total>0. ? 1.-std::clamp(elapsed/total,0.,1.) : 1.));
}
// Tactical safety distance includes a margin for pose/ball uncertainty.
inline Point legalSupport(Point desired, Point ball, const Pitch& f, double radius) {
    auto clip = [&](Point p) { return Point{std::clamp(p.x,-f.x+.28,f.x-.28),std::clamp(p.y,-f.y+.28,f.y-.28)}; };
    desired = clip(desired);
    if (team_play::distance(desired,ball)>=radius) return desired;
    Point best = desired;
    double cost = 1e6;
    for (int i=0;i<32;++i) {
        const double a=i*6.283185307179586/32.;
        const auto p=clip({ball.x+(radius+.08)*std::cos(a),ball.y+(radius+.08)*std::sin(a)});
        if (team_play::distance(p,ball)<radius) continue;
        const double d=team_play::distance(p,desired);
        if (d<cost) {cost=d; best=p;}
    }
    return best;
}
inline Point keepClearOnRoute(Point from,Point to,Point ball,const Pitch& pitch,double radius) {
    const auto seg=Point{to.x-from.x,to.y-from.y};
    const double len2=team_play::dot(seg,seg);
    const double start=team_play::distance(from,ball);
    if (start<radius) return legalSupport(from,ball,pitch,radius+.06);
    if (len2<.02) return to;
    const double t=std::clamp(team_play::dot({ball.x-from.x,ball.y-from.y},seg)/len2,0.,1.);
    if (team_play::distance({from.x+t*seg.x,from.y+t*seg.y},ball)>radius-.04) return to;
    const double a=std::atan2(from.y-ball.y,from.x-ball.x);
    Point best=from;
    double cost=1e9;
    for (double turn:{-.50,.50,-.85,.85}) {
        auto p=legalSupport({ball.x+(radius+.24)*std::cos(a+turn),
                             ball.y+(radius+.24)*std::sin(a+turn)},ball,pitch,radius+.09);
        const auto step=Point{p.x-from.x,p.y-from.y};
        const double step2=team_play::dot(step,step);
        if(step2<.02) continue;
        const double q=std::clamp(team_play::dot({ball.x-from.x,ball.y-from.y},step)/step2,0.,1.);
        if(team_play::distance({from.x+q*step.x,from.y+q*step.y},ball)<radius-.04) continue;
        const double d=team_play::distance(to,p)+.18*team_play::distance(from,p);
        if(d<cost){best=p;cost=d;}
    }
    return best;
}
inline Point placementCorner(Kind kind,const Pitch& p,double side) {
    return kind==Kind::goalKick ? Point{p.boxX,side*p.boxY} : Point{-p.x,side*p.y};
}

// HSL Rules 13.3, 15.4 and 16.2, corresponding to B-Human's IllegalAreas.
// Keep a margin around the center of the robot for pose and walking error.
struct DefenseArea {
    Pitch pitch;
    std::array<Point,3> exclusions{};
    int count=0;
    double radius;
    double front, side, touchline;
    bool box;

    DefenseArea(Kind kind,Point placement,const Pitch& p,bool known=true):
        pitch(p),radius(std::max(1.20,p.circle+.15)),
        front(p.penX-.16),side(p.penY+.16),
        touchline(!known && kind==Kind::throwIn ? std::max(.08,p.y-radius) : std::numeric_limits<double>::infinity()),
        box(kind==Kind::goalKick) {
        if (known) avoidObservation(placement);
        // Keep both possible spots clear while searching. On goal kicks
        // the exclusion circles also extend beyond the sides of the box.
        if (kind==Kind::goalKick || (!known && kind==Kind::corner))
            for (double sign:{-1.,1.}) exclusions[count++]=placementCorner(kind,p,sign);
    }

    void avoidObservation(Point p) {
        if (count<static_cast<int>(exclusions.size())) exclusions[count++]=p;
        if (p.x>=pitch.penX && std::abs(p.y)<=pitch.penY) box=true;
    }

    bool inBox(Point p) const { return box && p.x>front && std::abs(p.y)<side; }
    bool legal(Point p) const {
        if (!active_player::finite(p) || inBox(p) || std::abs(p.y)>touchline) return false;
        for (int i=0;i<count;++i)
            if (team_play::distance(p,exclusions[i])<radius) return false;
        return true;
    }
    bool segment(Point a,Point b) const {
        if (!active_player::finite(a) || !active_player::finite(b) ||
            std::abs(b.y)>std::max(touchline,std::abs(a.y))) return false;
        const Point delta{b.x-a.x,b.y-a.y};
        const auto norm=team_play::dot(delta,delta);
        for (int i=0;i<count;++i) {
            const auto ball=exclusions[i];
            const double t=norm>1e-9?std::clamp(team_play::dot({ball.x-a.x,ball.y-a.y},delta)/norm,0.,1.):0.;
            if (team_play::distance({a.x+t*delta.x,a.y+t*delta.y},ball)+1e-6<
                std::min(radius,team_play::distance(a,ball))) return false;
        }
        if (!box || inBox(a)) return true; // when inside, a straight segment exits the convex area once
        double first=0.,last=1.;
        const auto cut=[&](double start,double direction,double limit) {
            if (std::abs(direction)<1e-9) return start>limit;
            const double cross=(limit-start)/direction;
            if (direction>0.) first=std::max(first,cross);
            else last=std::min(last,cross);
            return first<last;
        };
        return !(cut(a.x,delta.x,front) && cut(a.y,delta.y,-side) && cut(-a.y,-delta.y,-side));
    }
    Point route(Point from,Point desired) const {
        const double yLimit=std::min(pitch.y-.28,touchline-.08);
        const auto clip=[&](Point p) {
            return Point{std::clamp(p.x,-pitch.x+.28,pitch.x-.28),
                         std::clamp(p.y,-yLimit,yLimit)};
        };
        desired=clip(desired);
        if (legal(desired) && segment(from,desired)) return desired;
        std::vector<Point> nodes;
        const auto add=[&](Point p) {
            p=clip(p);
            if (legal(p)) nodes.push_back(p);
        };
        add(desired);
        constexpr double margin=.08;
        if (box) {
            for (double y:{std::clamp(desired.y,-side,side),std::clamp(from.y,-side,side),side+margin,-side-margin})
                add({front-margin,y});
            for (double edge:{side+margin,-side-margin}) {
                add({from.x,edge});
                add({desired.x,edge});
            }
        }
        for (int j=0;j<count;++j) for (int i=0;i<24;++i) {
            const auto ball=exclusions[j];
            const double a=i*6.283185307179586/24.;
            add({ball.x+(radius+.12)*std::cos(a),ball.y+(radius+.12)*std::sin(a)});
        }
        if (nodes.empty()) return from;
        const auto target=std::min_element(nodes.begin(),nodes.end(),[&](Point a,Point b) {
            return team_play::distance(a,desired)<team_play::distance(b,desired);
        });
        if (segment(from,*target)) return *target;
        std::vector<double> distanceTo(nodes.size(),std::numeric_limits<double>::infinity());
        std::vector<bool> visited(nodes.size(),false);
        distanceTo[target-nodes.begin()]=0.;
        double best=std::numeric_limits<double>::infinity();
        Point waypoint=from;
        for (size_t step=0;step<nodes.size();++step) {
            size_t next=nodes.size();
            for (size_t i=0;i<nodes.size();++i)
                if (!visited[i] && (next==nodes.size() || distanceTo[i]<distanceTo[next])) next=i;
            if (next==nodes.size() || !std::isfinite(distanceTo[next])) break;
            visited[next]=true;
            const double cost=distanceTo[next]+team_play::distance(from,nodes[next]);
            if (cost<best && segment(from,nodes[next])) {best=cost;waypoint=nodes[next];}
            for (size_t i=0;i<nodes.size();++i)
                if (!visited[i] && segment(nodes[next],nodes[i]))
                    distanceTo[i]=std::min(distanceTo[i],distanceTo[next]+team_play::distance(nodes[next],nodes[i]));
        }
        // A player trapped goal-side of a possible placement cannot reach
        // any legal node in one straight step. First sidestep away from the
        // spot, keeping depth, then leave the box on the next clear segment.
        if (inBox(from) && !std::isfinite(best)) {
            for (double y:{0.,pitch.y-.28,-pitch.y+.28}) {
                const Point via{from.x,y};
                if (!segment(from,via)) continue;
                for (size_t i=0;i<nodes.size();++i) {
                    const double cost=team_play::distance(from,via)+team_play::distance(via,nodes[i])+distanceTo[i];
                    if (cost<best && segment(via,nodes[i])) {best=cost;waypoint=via;}
                }
            }
        }
        return waypoint;
    }
};
inline Point yieldPassLane(Point from,Point to,Point ball,Point target,const Pitch& pitch) {
    const double length=team_play::distance(ball,target);
    if (length<1.) return to;
    const Point ray{(target.x-ball.x)/length,(target.y-ball.y)/length};
    const Point normal{-ray.y,ray.x};
    const auto coordinates=[&](Point p) {
        p={p.x-ball.x,p.y-ball.y};
        return Point{team_play::dot(p,ray),team_play::dot(p,normal)};
    };
    const auto start=coordinates(from), end=coordinates(to);
    if (std::max(start.x,end.x)<.40 || std::min(start.x,end.x)>length) return to;
    // Keep the current side when moving toward a support slot that would
    // cross the announced ray. Widen the corridor with distance to allow
    // for heading error and pose uncertainty on K1.
    const double side=std::copysign(1.,std::abs(start.y)>.08?start.y:end.y);
    const double width=.49+.10*std::clamp(std::max(start.x,end.x),.40,5.);
    if (start.y*side>=width && end.y*side>=width) return to;
    const bool inside=start.x>=.40 && start.x<=length && std::abs(start.y)<width;
    const double along=inside?start.x:std::clamp(end.x,.40,length);
    const Point center{ball.x+along*ray.x,ball.y+along*ray.y};
    return legalSupport({center.x+side*(width+.10)*normal.x,center.y+side*(width+.10)*normal.y},
                        ball,pitch,1.05);
}
constexpr double stagingClearance=.46;
constexpr double stagingOffset=.50;
inline Point clipToCarpet(Point p,const Pitch& pitch) {
    return {std::clamp(p.x,-pitch.x-.70,pitch.x+.70),std::clamp(p.y,-pitch.y-.70,pitch.y+.70)};
}
inline bool outsideCornerPocket(Point p,Point ball,const Pitch& pitch) {
    // If the exclusion circle meets both outer edges, the small area past
    // both edges of the ball cannot be reached from the field side.
    const double room=stagingClearance+.03;
    return pitch.x+.70-std::abs(ball.x)<room && pitch.y+.70-std::abs(ball.y)<room &&
        (p.x-ball.x)*ball.x>0. && (p.y-ball.y)*ball.y>0.;
}
inline Point waitingPose(Point ball,double heading,const Pitch& pitch) {
    // GoToBallWaitAndKick places the robot behind the ball, facing the goal.
    const auto pose=[&](double a) {
        return clipToCarpet({ball.x-stagingOffset*std::cos(a),ball.y-stagingOffset*std::sin(a)},pitch);
    };
    Point best=pose(heading);
    const auto valid=[&](Point p) {
        return team_play::distance(p,ball)>=stagingClearance+.04-1e-6 && !outsideCornerPocket(p,ball,pitch);
    };
    // At a corner a small field-pose error can put part of the ideal waiting
    // pose beyond the carpet. Shift sideways just enough to keep clear.
    if (valid(best)) return best;
    for (double a:{.2,.4,.6,.8,1.05,1.3,1.57}) {
        for (int side:{1,-1}) {
            const auto alternate=pose(heading+side*a);
            if (valid(alternate)) return alternate;
            if (!outsideCornerPocket(alternate,ball,pitch) &&
                (outsideCornerPocket(best,ball,pitch) ||
                 team_play::distance(alternate,ball)>team_play::distance(best,ball))) best=alternate;
        }
    }
    return best;
}
inline double stagingSegmentClearance(Point from,Point to,Point ball) {
    const Point route{to.x-from.x,to.y-from.y};
    const double len2=team_play::dot(route,route);
    const double t=len2>1e-9?
        std::clamp(team_play::dot({ball.x-from.x,ball.y-from.y},route)/len2,0.,1.):0.;
    return team_play::distance({from.x+t*route.x,from.y+t*route.y},ball);
}
inline bool waitingPoseReached(Point from,Point target,Point ball,double error,bool alreadyWaiting,
                               Kind kind=Kind::none) {
    // GoToBallWaitAndKick stays in wait once staged. A few centimetres of
    // sway across the path-clearance boundary must not restart the scan.
    // A new placement, owner or referee phase explicitly clears the latch.
    if (alreadyWaiting && isFreeKick(kind)) return true;
    return team_play::distance(from,ball)>=stagingClearance &&
        team_play::distance(from,target)<(alreadyWaiting?.23:.16) &&
        std::abs(error)<(alreadyWaiting?30.:20.)*.0174532925199433;
}
inline bool isStagingWaypoint(Point next,Point destination) {
    return team_play::distance(next,destination)>.02;
}
inline double stagingHeading(Point from,Point waypoint,Point target,Point ball,double finalHeading) {
    // WalkToPoseEngine keeps the target of interest within ±40 degrees of
    // the travel heading, then interpolates to the final pose over 300–500 mm.
    const double range=team_play::distance(from,target);
    if (range<=.30 || team_play::distance(from,ball)<.02) return finalHeading;
    const double focus=std::atan2(ball.y-from.y,ball.x-from.x);
    const double travel=team_play::distance(from,waypoint)<.025 ? focus :
        std::atan2(waypoint.y-from.y,waypoint.x-from.x);
    constexpr double focusCone=.6981317007977318;
    const double heading=focus+std::clamp(team_play::angle(travel-focus),-focusCone,focusCone);
    return team_play::angle(finalHeading+std::clamp((range-.30)/.20,0.,1.)*
        team_play::angle(heading-finalHeading));
}
inline Point approachWaitingPose(Point from,Point target,Point ball,const Pitch& pitch,int& side,
                                 const std::vector<Point>& obstacles={}) {
    const auto obstacleCost=[&](Point a,Point b) {
        double cost=0.;
        for (const auto o:obstacles) {
            if (team_play::distance(o,ball)>3.5) continue;
            const double clearance=stagingSegmentClearance(a,b,o);
            // Soft cost: a player next to us must not prevent retreating.
            cost+=3.2*std::clamp((.80-clearance)/.56,0.,1.);
        }
        return cost;
    };
    const bool directClear=stagingSegmentClearance(from,target,ball)>=stagingClearance;
    if (directClear && obstacleCost(from,target)<.20) {
        side=0;
        return target;
    }
    const double range=team_play::distance(from,ball);
    const bool inside=range<stagingClearance;
    const double start=range>.001?std::atan2(from.y-ball.y,from.x-ball.x):
                                 std::atan2(target.y-ball.y,target.x-ball.x);
    constexpr double tau=6.283185307179586;
    constexpr int samples=24;
    constexpr int capacity=2*samples+1;
    std::array<Point,capacity> nodes{};
    nodes[0]=target;
    int count=1;
    for (double radius:{.70,1.15}) {
        if (radius>1. && obstacles.empty()) break;
        for (int i=0;i<samples;++i) {
            const double yaw=i*(tau/samples);
            const auto p=clipToCarpet({ball.x+radius*std::cos(yaw),ball.y+radius*std::sin(yaw)},pitch);
            if (outsideCornerPocket(p,ball,pitch) || team_play::distance(p,ball)<stagingClearance+.035) continue;
            nodes[count++]=p;
        }
    }
    if (inside) {
        Point escape=from;
        double cost=std::numeric_limits<double>::infinity();
        for (int i=1;i<count;++i) {
            if (stagingSegmentClearance(from,nodes[i],ball)<range-1e-6) continue;
            const double yaw=std::atan2(nodes[i].y-ball.y,nodes[i].x-ball.x);
            const double score=std::abs(team_play::angle(yaw-start))+.16*team_play::distance(nodes[i],target)+
                obstacleCost(from,nodes[i]);
            if (score<cost) {cost=score;escape=nodes[i];}
        }
        return escape;
    }
    // Search both sides of the exclusion circle all the way to the target.
    // A greedy next point can lead into a dead end after carpet clipping.
    std::array<double,capacity> remain;
    remain.fill(std::numeric_limits<double>::infinity());
    remain[0]=0.;
    std::array<bool,capacity> visited{};
    for (int step=0;step<count;++step) {
        int node=-1;
        for (int i=0;i<count;++i)
            if (!visited[i] && std::isfinite(remain[i]) && (node<0 || remain[i]<remain[node])) node=i;
        if (node<0) break;
        visited[node]=true;
        for (int i=1;i<count;++i) {
            if (visited[i] || stagingSegmentClearance(nodes[node],nodes[i],ball)<stagingClearance) continue;
            remain[i]=std::min(remain[i],remain[node]+team_play::distance(nodes[node],nodes[i])+
                obstacleCost(nodes[i],nodes[node]));
        }
    }
    Point best=directClear?target:from;
    int bestSide=side;
    double cost=directClear?team_play::distance(from,target)+obstacleCost(from,target):
        std::numeric_limits<double>::infinity();
    for (int i=1;i<count;++i) {
        const double advance=team_play::distance(from,nodes[i]);
        if (advance<.04 || stagingSegmentClearance(from,nodes[i],ball)<stagingClearance) continue;
        const double yaw=std::atan2(nodes[i].y-ball.y,nodes[i].x-ball.x);
        const int turn=team_play::angle(yaw-start)<0.?-1:1;
        const double score=advance+remain[i]+obstacleCost(from,nodes[i])+(side && turn!=side?.11:0.);
        if (score<cost) {cost=score;best=nodes[i];bestSide=turn;}
    }
    side=bestSide;
    return best;
}
}
