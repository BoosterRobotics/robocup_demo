#pragma once

#include "utils/team_play.h"
#include <optional>

namespace active_player {
using team_play::Point;
using team_play::distance;
using team_play::dot;

// Behaviour::determineActiveAgent and FieldInterceptBallProvider use
// milliseconds and millimetres. This port uses seconds and metres.
constexpr double seenThreshold = 1., lostThreshold = 4., stability = .5;
constexpr double observePenalty = 2., getUpDuration = 5.;
struct Ball {
    Point position, velocity;
    double age = 8.;
    bool known = false, disappeared = true;
};
struct BallVisibility {
    static constexpr unsigned expectedMisses = 7;
    unsigned missed = 0;
    void observe(bool seen, bool expected) {
        if (seen) missed=0;
        else if (expected && missed<expectedMisses) ++missed;
    }
    bool disappeared() const { return missed>=expectedMisses; }
};
struct Agent {
    int id = 0;
    Point position;
    double yaw = 0.;
    Ball ball;
    bool keeper = false, upright = true, wasActive = false, wasObserver = false;
    bool disagrees = false, lastKicker = false;
    double downFor = 0., disagreementFor = 0., disappearedFor = 0.;
    double ageAtReport = -1., reportLag = 0.;
    std::optional<Point> interceptReference;
    bool finalPassStep = false, reportedActive = false, kicking = false;
    bool receivingPass = false;
};
struct Field {
    double halfLength, halfWidth, penaltyLength, penaltyHalfWidth, goalAreaHalfWidth, penaltyMark;
    double goalHalfWidth=1.30;
    double carpetBorder=1.;
};
struct Selection {
    int player = 0, observer = 0, previous = 0;
    double myTime = 99., selectedTime = 99., rollingWeight = 0.;
    int myRank = 0, myFieldRank = 0;
    int receiverBid = 0;
    Point reference;
    enum Contest { approach, close, rolling } contest = approach;
    std::vector<std::pair<int, double>> bids;
};

struct HandoffConfirmation {
    int owner=0;
    double since=0.;

    // Close to the ball, a small advantage must survive more than one
    // camera/team packet update. A single sample must not cancel the
    // incumbent's command before motion has even adopted it.
    bool retain(Selection& choice, int incumbent, const std::vector<Agent>& agents,
                bool ordinaryPlay, double now) {
        const auto decide=[&] { *this={}; return false; };
        if (!ordinaryPlay || !incumbent || !choice.player || choice.player==incumbent)
            return decide();
        const bool rolling=choice.contest==Selection::rolling || choice.rollingWeight>=.8;
        if (rolling && choice.selectedTime<.65) return decide();
        const auto old=std::find_if(agents.begin(),agents.end(),[&](const Agent& a) {return a.id==incumbent;});
        if (old==agents.end() || !old->upright || old->lastKicker || !old->ball.known ||
            old->disagrees || old->reportLag>.75 || old->ball.age<0. || old->ball.age>.8) return decide();
        const auto range=distance(old->position,old->ball.position);
        const bool close=choice.contest==Selection::close && !rolling;
        // Seven missing frames can elapse within a support step at 60 Hz.
        // Only bridge that penalty for an executing, slow ball, with a
        // matching reference and no teammate already arriving at the ball.
        const bool screened=close && old->ball.disappeared && old->kicking && range<.55 &&
            old->ball.age<.27 && choice.selectedTime>.80 && choice.rollingWeight==0. &&
            distance(old->ball.position,choice.reference)<.35 &&
            std::hypot(old->ball.velocity.x,old->ball.velocity.y)<.65;
        if (old->ball.disappeared && !screened) return decide();
        if (close || rolling) {
            if (distance(old->position,choice.reference)>(rolling?2.:1.25)) return decide();
        } else if (old->ball.age>.30 || old->keeper || range<1.5 ||
                   distance(old->ball.position,choice.reference)>.85 || choice.selectedTime<1.)
            return decide();
        // A delayed teammate pose can move a rolling-ball bid by a few
        // tenths. Confirm only near-ties; give a real interception priority.
        if (rolling && (old->ball.age>.40 || old->reportLag>.35 ||
            distance(old->position,old->ball.position)>2.2)) return decide();
        const auto bid=std::find_if(choice.bids.begin(),choice.bids.end(),
                                     [&](const auto& b) {return b.first==incumbent;});
        if (bid==choice.bids.end() || (!screened && bid->second-choice.selectedTime>(rolling?.22:close?.35:.25)))
            return decide();
        // A marginal challenge to a fresh player at the ball often comes
        // from the same delayed radio packet over many strategy ticks.
        const double confirm=close && !screened && range<.75 && old->ball.age<.22 &&
            choice.rollingWeight==0. && bid->second-choice.selectedTime<=.12 ? .32 : .12;
        if (owner!=incumbent || now<since) {
            owner=incumbent;
            since=now;
        } else if (now-since>=confirm) return decide();
        choice.player=incumbent;
        choice.selectedTime=bid->second;
        return true;
    }
};

// StrategyBehaviorControl imports a teammate's reported role on message
// arrival, then Behavior::assignRoles commits the locally elected roles
// for every agent. Re-importing an old claim at every tick changes who
// receives the incumbent bonus and can make two same-ball bids oscillate.
template<std::size_t MaxPlayers>
struct RoleHistory {
    enum Role { position, playBall, observe };
    struct Report { int64_t stamp=0; Role role=position; };
    std::array<Report,MaxPlayers+1> reports{};
    HandoffConfirmation handoff;
    void accept(int id, int64_t stamp, Role role) {
        auto& report=reports.at(id);
        if (stamp>report.stamp) report={stamp,role};
    }
    Role role(int id) const {return reports.at(id).role;}
    void commit(int active,int observer) {
        for (int id=1;id<static_cast<int>(reports.size());++id)
            reports[id].role=id==active?playBall:id==observer?observe:position;
    }
};

inline bool finite(Point p) { return std::isfinite(p.x) && std::isfinite(p.y); }

inline bool disagrees(Point self, Point peer, double selfRange, double peerRange, bool previously) {
    const double blend=std::clamp((std::max(selfRange,peerRange)-2.5)/12.5,0.,1.);
    return distance(self,peer)>.777+blend*(3.-.777)+(previously?0.:.222);
}

// Like StrategyBehaviorControl::updateAgentByTeamMessage, disagreement
// belongs to the received sample. Movement after that sample must not
// turn a previously agreed ball into another ball.
struct BallAgreement {
    int64_t report = 0;
    double since = 0., error = 0.;
    bool different = false;
    void accept(int64_t stamp, double now, const Ball& local, const Ball& peer,
                double lag, Point selfPose, Point peerPose, double deceleration) {
        if (stamp <= report) return;
        report = stamp;
        const auto peerNow = team_play::advanceBall(peer.position, peer.velocity, lag, deceleration);
        error = distance(local.position, peerNow);
        different = local.known && peer.known && local.age >= 0. && peer.age - lag >= 0. &&
            local.age <= seenThreshold && peer.age - lag <= seenThreshold &&
            disagrees(local.position, peerNow, distance(selfPose, local.position),
                      distance(peerPose, peerNow), different);
        if (!different || since <= 0.) since = now - peer.age;
    }
};

inline Point stopPoint(const Ball& ball, double deceleration) {
    return team_play::advanceBall(ball.position,ball.velocity,
        std::hypot(ball.velocity.x,ball.velocity.y)/std::max(.05,deceleration),deceleration);
}

inline Point clipToCarpet(Point p, const Field& field) {
    const double x=field.halfLength+field.carpetBorder, y=field.halfWidth+field.carpetBorder;
    return {std::clamp(p.x,-x,x),std::clamp(p.y,-y,y)};
}

struct Crossing {
    bool valid=false;
    double seconds=0.;
    Point intercept;
    Point atAxis; // block at current depth when forward steps are forbidden
};

struct FieldIntercept {
    Crossing crossing;
    Point reference;
    bool predicted = false, valid = false;
    Crossing motionCrossing;
};

// FieldInterceptBallProvider: crossing of the robot's lateral axis, then
// project onto the trajectory. Red K1 disables forward-axis intersections.
inline Crossing crossing(const Agent& a, double deceleration, const Field& field, bool continuing=false) {
    const auto& b=a.ball;
    const double range=distance(a.position,b.position);
    const double speed=std::hypot(b.velocity.x,b.velocity.y);
    const Point fwd{std::cos(a.yaw),std::sin(a.yaw)}, side{-fwd.y,fwd.x};
    const Point rel{b.position.x-a.position.x,b.position.y-a.position.y};
    const double vx=dot(fwd,b.velocity), bx=dot(fwd,rel);
    if (!a.upright || !b.known || b.age<0. || b.age>(continuing?.15:.10) || range>5. ||
        bx<=0. || vx>=0. || speed<=.05) return {};
    const double decel=std::max(.05,deceleration);
    if (b.velocity.x>0.) {
        const double goalTime=(field.halfLength-b.position.x)/b.velocity.x;
        if (goalTime>0. && goalTime*speed<speed*speed/(2.*decel) &&
            std::abs(b.position.y+goalTime*b.velocity.y)<field.goalHalfWidth) return {};
    }
    const double travel=-bx*speed/vx;
    const double disc=speed*speed-2.*decel*travel;
    if (disc<=0.) return {};
    const double time=2.*travel/(speed+std::sqrt(disc));
    const Point atAxis{b.position.x+travel*b.velocity.x/speed,b.position.y+travel*b.velocity.y/speed};
    const double width=std::abs(dot(side,{atAxis.x-a.position.x,atAxis.y-a.position.y}));
    // Existing interceptions may finish the current block even after entering
    // the final 100 ms. Only a new interception needs the full lead time.
    if (time<(continuing?.02:.10) || time>(continuing?4.:3.) || width>(continuing?2.2:2.)) return {};
    const double projected=std::clamp(-dot(rel,b.velocity)/(speed*speed),0.,speed/(2.*decel));
    const Point nearest{b.position.x+projected*b.velocity.x,b.position.y+projected*b.velocity.y};
    // Check the ball at the predicted crossing and the point we would bid or
    // step towards. Clamping an impossible block to the line invents a meeting.
    const auto playable=[&](Point p) {
        constexpr double lineAllowance=.095+.025; // ball radius + half a painted line (m)
        return std::abs(p.x)<=field.halfLength+lineAllowance && std::abs(p.y)<=field.halfWidth+lineAllowance;
    };
    if (!playable(atAxis) || !playable(nearest)) return {};
    return {true,time,nearest,atAxis};
}

inline FieldIntercept fieldIntercept(const Agent& a, double deceleration, const Field& field,
                                    const FieldIntercept& previous = {}) {
    const auto& b=a.ball;
    const double range=distance(a.position,b.position);
    const auto end=stopPoint(b,deceleration);
    const double blend=std::clamp(range-.5,0.,1.);
    FieldIntercept result;
    result.valid=b.known && finite(b.position);
    result.reference=clipToCarpet({b.position.x+blend*(end.x-b.position.x),
                                   b.position.y+blend*(end.y-b.position.y)},field);
    const Point fwd{std::cos(a.yaw),std::sin(a.yaw)};
    const Point delta{b.position.x-a.position.x,b.position.y-a.position.y};
    const Point motionEnd{std::clamp(end.x,-field.halfLength-.15,field.halfLength+.15),
                          std::clamp(end.y,-field.halfWidth-.15,field.halfWidth+.15)};
    const double x=dot(delta,fwd), endX=dot({motionEnd.x-a.position.x,motionEnd.y-a.position.y},fwd);
    const double angle=std::abs(team_play::angle(std::atan2(delta.y,delta.x)-a.yaw));
    const double minX=.4-.2*std::clamp((angle-.17453)/.87266,0.,1.);
    // B-Human distinguishes a predicted interception reference from an
    // actual walking interception. Use the same latched result for both.
    const bool continuing=previous.crossing.valid || previous.predicted;
    const auto candidate=crossing(a,deceleration,field,continuing);
    if (candidate.valid && (continuing || x > minX)) {
        // InterceptBallInformation sends both an actual and a predicted block to motion.
        if (endX < (previous.crossing.valid ? .30 : .20)) result.crossing=candidate;
        result.predicted=!result.crossing.valid && endX < (previous.predicted ? 1.20 : 1.00);
        if ((result.crossing.valid || result.predicted) && (previous.motionCrossing.valid || range>.70))
            result.motionCrossing=candidate;
    }
    if (a.keeper) result.reference=b.position;
    else if (const auto bid = result.crossing.valid || !continuing ? candidate : crossing(a,deceleration,field);
             bid.valid) {
        // FieldInterceptBallProvider checks a fresh, reachable lateral crossing
        // separately for TTRB. Use the same validated point for that bid.
        result.reference=bid.intercept;
    }
    return result;
}

inline Point localIntercept(const Agent& a, double deceleration, const Field& field) {
    return a.interceptReference ? *a.interceptReference : fieldIntercept(a,deceleration,field).reference;
}

inline bool keeperArea(Point ball, const Field& field, bool incumbent) {
    const double offset=incumbent?0.:-.30;
    return ball.x < -field.halfLength+field.penaltyLength+offset &&
           std::abs(ball.y) < .5*(field.penaltyHalfWidth+field.goalAreaHalfWidth)+.15+offset;
}

struct WalkRate { double forward,lateral,rotation; };
constexpr WalkRate kApplicationWalkRate{2.,1.5,2.0943951023931953};
// Behavior::determineActiveAgent uses WalkingEngineOutput::maxSpeed (the
// Default/K1 fast walk), not the separate maxPossibleSpeed or MOVE ceiling.
constexpr WalkRate kElectionWalkRate{1.,.5,2.0943951023931953};

// KickSelection::calcTTRP, in SI units.
inline double reachPose(Point from, double yaw, Point target, double heading,
                       WalkRate rate=kApplicationWalkRate) {
    const Point delta{target.x-from.x,target.y-from.y};
    const double range=std::hypot(delta.x,delta.y);
    const double bearing=team_play::angle(std::atan2(delta.y,delta.x)-yaw);
    const double rotation=team_play::angle(heading-yaw);
    const double blend=std::clamp((range-.10)/.90,0.,1.);
    const double linear=range>.40 ? range/rate.forward :
        range*(std::abs(std::cos(bearing))/rate.forward+std::abs(std::sin(bearing))/rate.lateral);
    const double turn=(1.-blend)*std::abs(rotation)+blend*(std::abs(bearing)+
        std::abs(team_play::angle(rotation-bearing)));
    return linear+turn/rate.rotation;
}

inline double timeToBall(const Agent& a, Point ball, const Field& field, bool opponentRestart) {
    const Point goal{opponentRestart?-field.halfLength+field.penaltyMark:field.halfLength+.20,0.};
    const double heading=std::atan2(goal.y-ball.y,goal.x-ball.x)+(opponentRestart?3.141592653589793:0.);
    const double offset=opponentRestart?1.10:.17;
    return reachPose(a.position,a.yaw,{ball.x-offset*std::cos(heading),ball.y-offset*std::sin(heading)},heading,
                     kElectionWalkRate);
}

inline Point rollingReference(const Ball& ball, double deceleration, const Field& field) {
    // There is no useful final pose beyond the next touchline or goal line.
    // Out to that boundary, keep the projected point on the trajectory.
    const auto end=team_play::advanceBall(ball.position,ball.velocity,1.5,deceleration);
    const Point delta{end.x-ball.position.x,end.y-ball.position.y};
    double fraction=1.;
    if (delta.x!=0.) fraction=std::min(fraction,((delta.x>0.?field.halfLength:-field.halfLength)-ball.position.x)/delta.x);
    if (delta.y!=0.) fraction=std::min(fraction,((delta.y>0.?field.halfWidth:-field.halfWidth)-ball.position.y)/delta.y);
    fraction=std::clamp(fraction,0.,1.);
    return {ball.position.x+fraction*delta.x,ball.position.y+fraction*delta.y};
}

inline std::optional<double> interceptionTime(const Agent& a, const Ball& ball, double deceleration, const Field& field) {
    // Use B-Human's lateral-axis crossing for every candidate on the same
    // field trajectory. Keep it only if the robot can actually reach it.
    auto receiver=a;
    receiver.ball=ball;
    receiver.ball.age=0.; // freshness checked once for the common trajectory
    const auto hit=crossing(receiver,deceleration,field);
    const auto inField=[&](Point p) {
        return std::abs(p.x)<=field.halfLength && std::abs(p.y)<=field.halfWidth;
    };
    if (!hit.valid) {
        // Starting a *walk* interception needs 100 ms. A player already
        // standing across the trajectory needs no step. Without this bid
        // the election rates the player at the far end of a fast shot.
        if (a.reportLag>.20 || a.ball.age>.30 || !a.ball.known || a.ball.disappeared ||
            distance(a.ball.velocity,ball.velocity)>.65 ||
            distance(team_play::advanceBall(a.ball.position,a.ball.velocity,a.reportLag,deceleration),
                     ball.position)>.85) return {};
        const auto imminent=crossing(receiver,deceleration,field,true);
        if (imminent.valid && imminent.seconds<.10 && inField(imminent.intercept) &&
            distance(a.position,imminent.intercept)<=.18) return imminent.seconds;
        return {};
    }
    if (!inField(hit.intercept)) return {};
    const Point forward{std::cos(a.yaw),std::sin(a.yaw)}, lateral{-forward.y,forward.x};
    const Point delta{hit.intercept.x-a.position.x,hit.intercept.y-a.position.y};
    const double stepTime=std::hypot(dot(delta,forward)/kElectionWalkRate.forward,
                                     dot(delta,lateral)/kElectionWalkRate.lateral);
    return stepTime<=hit.seconds+.18 ? std::optional<double>{hit.seconds} : std::nullopt;
}

inline Selection elect(const std::vector<Agent>& agents, int self, const Ball& teamBall,
                       const Field& field, double deceleration, bool opponentRestart, bool ordinaryPlay=true) {
    Selection result;
    const Agent* me=nullptr;
    for (const auto& a:agents) {
        if (a.id==self) me=&a;
        if (a.wasActive && (!result.previous || a.id<result.previous)) result.previous=a.id;
    }
    const bool teamValid=teamBall.known && finite(teamBall.position) && finite(teamBall.velocity);
    const auto canPlay=[&](const Agent& a, bool incumbent, bool needsBall) {
        if (a.lastKicker || !finite(a.position) || !std::isfinite(a.yaw) || (!a.upright && !incumbent) ||
            (a.disagrees && (!me || !me->keeper))) return false;
        const double age=a.ageAtReport>=0.?a.ageAtReport:a.ball.age;
        if (a.keeper && (opponentRestart || (needsBall && !keeperArea(a.ball.position,field,incumbent)) ||
            (!incumbent && age>seenThreshold &&
            (needsBall || !teamValid)))) return false;
        return !needsBall || (a.ball.known && finite(a.ball.position) && finite(a.ball.velocity) &&
                              age>=0. && age<=lostThreshold && a.ball.age<=lostThreshold);
    };
    const bool selfEligible=me && canPlay(*me,me->id==result.previous,true);
    // FieldInterceptBallProvider prefers the current ball when it is close.
    // Use the same current-ball contest for *all* bids once a fresh candidate
    // is close, instead of letting a nearby robot use its interception point
    // while another rates the same ball at its distant predicted stop.
    const bool selfHasFreshBall=selfEligible && me->ball.age<=.30 && !me->ball.disappeared;
    const bool freshTeam=teamValid && teamBall.age>=0. && teamBall.age<=.35;
    const bool agreedTeam=freshTeam && selfHasFreshBall && distance(teamBall.position,me->ball.position)<.35 &&
        distance(teamBall.velocity,me->ball.velocity)<.65;
    // A similarly timed and moving fused report gives different robot views
    // a common trajectory. A delayed report from before a touch must not
    // overwrite that new touch in our local observation.
    const Ball* contestBall=agreedTeam ? &teamBall : selfHasFreshBall ? &me->ball : freshTeam ? &teamBall : nullptr;
    const auto sameBall=[&](const Agent& a) {
        if (!contestBall || !a.upright || a.lastKicker || a.ball.disappeared || a.reportLag>.75 ||
            a.ball.age>.8 || !canPlay(a,a.id==result.previous,true)) return false;
        const auto seen=team_play::advanceBall(a.ball.position,a.ball.velocity,a.reportLag,deceleration);
        return distance(seen,contestBall->position)<.85;
    };
    const auto closeContact=[&](const Agent& a) {
        return sameBall(a) && distance(a.position,contestBall->position)<1.10;
    };
    // Do not bid the keeper back onto its departing clearance just because
    // the current ball is still in the keeper zone. A field player must
    // see the same trajectory and be able to meet it. If radio or vision
    // is stale, or nobody can intercept, preserve the normal keeper bid.
    int coveringKeeper=0;
    if (ordinaryPlay && !opponentRestart && contestBall && contestBall->velocity.x>1.25 &&
        keeperArea(contestBall->position,field,true)) {
        const auto& b=*contestBall;
        const auto end=rollingReference(b,deceleration,field);
        const auto seesRoll=[&](const Agent& a) {
            return sameBall(a) && !a.disagrees && a.reportLag<=.45 && a.ball.age<=.55 &&
                distance(a.ball.velocity,b.velocity)<.65;
        };
        if (!keeperArea(end,field,true)) {
            const auto keeper=std::find_if(agents.begin(),agents.end(),[&](const Agent& a) {
                return a.keeper && seesRoll(a) && b.position.x>a.position.x+.25 &&
                    distance(a.position,b.position)>.55;
            });
            if (keeper!=agents.end() && std::any_of(agents.begin(),agents.end(),[&](const Agent& a) {
                if (a.keeper || !seesRoll(a)) return false;
                const auto eta=interceptionTime(a,b,deceleration,field);
                return eta && *eta<=1.5 && !keeperArea(team_play::advanceBall(
                    b.position,b.velocity,*eta,deceleration),field,true);
            })) coveringKeeper=keeper->id;
        }
    }
    const bool selfCanPlay=selfEligible && self!=coveringKeeper;
    double rollingWeight=0.;
    if (ordinaryPlay && !opponentRestart && contestBall) {
        constexpr double rollingSpeed=1.25, transitionWidth=.45;
        const double speed=std::hypot(contestBall->velocity.x,contestBall->velocity.y);
        double nearest=1.50;
        for (const auto& a:agents)
            if (sameBall(a)) nearest=std::min(nearest,distance(a.position,contestBall->position));
        const bool canRoll=speed>=rollingSpeed &&
            std::abs(contestBall->position.x)<=field.halfLength &&
            std::abs(contestBall->position.y)<=field.halfWidth &&
            std::any_of(agents.begin(),agents.end(),[&](const Agent& a) {
                return !a.keeper && a.upright && a.reportLag<1.2 && distance(a.position,contestBall->position)<5.;
            });
        // FieldInterceptBallProvider rates the current position inside 0.5 m
        // and blends it toward the predicted end position out to 1.5 m.
        // Apply that distance blend to the shared bids too: a one-frame
        // velocity impulse cannot switch us to a remote intercept at the
        // feet, while a ball that has actually left is rated immediately.
        if (canRoll) {
            double predictionWeight=std::clamp(nearest-.50,0.,1.);
            // Like the native provider's interception override, a reachable
            // incoming crossing is more useful than the interpolation. A
            // distant team's estimated meeting point cannot supersede a ball
            // already under someone's feet.
            if (predictionWeight>0. && predictionWeight<1. && std::any_of(agents.begin(),agents.end(),[&](const Agent& a) {
                return sameBall(a) && interceptionTime(a,*contestBall,deceleration,field).has_value();
            })) {
                // Local and fused positions can agree yet differ by up to
                // .35 m. Crossing the .50 m contact radius by a centimetre
                // must not replace the entire close-ball bid with the
                // distant receiver's interception time. Bring that reachable
                // interception to full weight across the agreement band.
                predictionWeight=std::min(1.,predictionWeight/.35);
            }
            rollingWeight=std::clamp((speed-rollingSpeed)/transitionWidth,0.,1.) * predictionWeight;
        }
        if (rollingWeight==1. || (nearest>=1.50 && rollingWeight>0.)) result.contest=Selection::rolling;
        else if (nearest<1.50) result.contest=Selection::close;
    }
    result.rollingWeight=rollingWeight;
    if (result.contest==Selection::close) {
        // Like the native 'one previously active agent' rule, favor one
        // credible on-ball owner, not every robot's previous local guess.
        // Use known motor adoption before ordinary lead claims; comparable
        // claims use the shirt number on both the sender and receiver.
        const Agent* claim=nullptr;
        for (const auto& a:agents) {
            if (!closeContact(a) || !(a.reportedActive || (a.wasActive && a.kicking))) continue;
            if (!claim || (a.kicking!=claim->kicking ? a.kicking : a.id<claim->id)) claim=&a;
        }
        if (claim) result.previous=claim->id;
    }
    const bool rolling=result.contest==Selection::rolling;
    const bool close=result.contest==Selection::close;
    const bool common=rolling || close;
    const Point rollingTarget=rollingWeight>0. ? rollingReference(*contestBall,deceleration,field) : Point{};
    const auto score=[&](const Agent& a, Point ball, bool incumbent, bool useBall) {
        double t=timeToBall(a,ball,field,opponentRestart);
        if (rollingWeight>0. && useBall) {
            // Reaching the fallback reference pose does not imply arriving
            // before the ball. A credible actual intercept ranks ahead of it.
            double rollingTime=timeToBall(a,rollingTarget,field,opponentRestart)+1.5;
            if (a.reportLag<=.75 && a.ball.age<=.8 && !a.ball.disappeared)
                if (const auto intercept=interceptionTime(a,*contestBall,deceleration,field)) rollingTime=*intercept;
            t+=rollingWeight*(rollingTime-t);
        }
        const double age=a.ageAtReport>=0.?a.ageAtReport:a.ball.age;
        if (useBall && (age>seenThreshold || a.ball.disappeared || a.disagrees))
            t+=3.+(a.disagrees?a.disagreementFor:0.);
        if (incumbent) {
            t-=stability+rollingWeight*(.15-stability);
            if (close && a.kicking && closeContact(a))
                t-=.70*(1.-rollingWeight); // a fresh, actuating close kick can finish its step
            else if (a.finalPassStep && a.upright && !a.ball.disappeared && !a.disagrees)
                t-=.36; // a substantially faster bid still wins
            if (useBall && a.ball.disappeared) t+=2.*std::max(0.,a.disappearedFor-seenThreshold);
        }
        if (common && useBall) {
            // Ball visibility at report time and uncertainty in the old pose
            // are different. Don't treat an old comparable challenger pose as
            // better than a fresh one by a few milliseconds.
            t+=std::min(.6,.45*a.reportLag);
            t+=.8*std::clamp((a.ball.age-.45)/.40,0.,1.);
        }
        if (!a.upright) t+=std::max(getUpDuration*.1,getUpDuration-a.downFor);
        if (a.keeper && !keeperArea(a.ball.position,field,incumbent)) t*=2.;
        return t;
    };
    const bool mayObserve=!selfEligible && me && teamValid && canPlay(*me,me->wasObserver,false);
    // A distant robot can see a very different stopping point after a
    // deflection. Re-price all bids at the current ball only if an eligible
    // receiver still reports the lead and is clearly closer than we are.
    // Do not give the receiver a role by address or suppress real crossings.
    const bool receiving=ordinaryPlay && !opponentRestart && selfHasFreshBall && !me->keeper &&
        !common && result.previous && result.previous!=self &&
        std::hypot(me->ball.velocity.x,me->ball.velocity.y)<1.25 &&
        std::any_of(agents.begin(),agents.end(),[&](const Agent& a) {
            if (!a.receivingPass || a.id!=result.previous || !a.reportedActive || !a.upright ||
                a.keeper || !canPlay(a,true,true) || a.ball.disappeared ||
                a.reportLag<0. || a.reportLag>1.1 || a.ageAtReport<0. || a.ageAtReport>.20)
                return false;
            const auto ball=me->ball.position;
            const double near=distance(a.position,ball);
            return near<1.9 && near+.75<distance(me->position,ball) &&
                   distance(a.ball.position,ball)<.60+a.reportLag;
        });
    if (receiving) result.receiverBid=result.previous;
    const Point local=receiving ? me->ball.position : common ? contestBall->position :
        selfCanPlay ? localIntercept(*me,deceleration,field) : Point{};
    const Point fused=mayObserve?stopPoint(teamBall,deceleration):Point{};
    result.reference=rolling && rollingWeight==1. ? rollingTarget : selfCanPlay || common ? local : fused;
    double best=std::numeric_limits<double>::infinity(), observerTime=best;
    int observer=0;
    // Red initializes both contests with self. Strict comparison retains
    // self on a tie and does not import teammates' reported cost scalars.
    if (selfCanPlay) {
        best=score(*me,local,me->id==result.previous,true);
        result.bids.emplace_back(self,best);
        result.player=self;
        result.myTime=std::max(0.,best);
    } else if (mayObserve) {
        observer=self;
        observerTime=score(*me,fused,me->wasObserver,false);
    }
    for (const auto& a:agents) {
        if (a.id==self) continue;
        if (a.id!=coveringKeeper && canPlay(a,a.id==result.previous,true)) {
            const double t=score(a,selfCanPlay || common ? local : stopPoint(a.ball,deceleration),
                                 a.id==result.previous,true);
            result.bids.emplace_back(a.id,t);
            if (!selfCanPlay || t<result.myTime) {
                ++result.myRank;
                if (!a.keeper) ++result.myFieldRank;
            }
            if (t<best) {best=t; result.player=a.id;}
        } else if (mayObserve && canPlay(a,a.wasObserver,false)) {
            const double t=score(a,fused,a.wasObserver,false);
            if (t<observerTime) {observerTime=t; observer=a.id;}
        }
    }
    if (result.player) {
        result.selectedTime=best;
        if (common || receiving) {
            // Use a narrow tie band only for a common reference. A
            // small pose rounding difference must not elect both players.
            const auto minimum=best;
            for (const auto& [id, t]:result.bids) {
                if (t>minimum+.12 || (result.player==result.previous && id!=result.previous)) continue;
                if (id==result.previous || id<result.player) {
                    result.player=id;
                    result.selectedTime=t;
                }
            }
        }
    }
    if (observer && observerTime+observePenalty<best) result.observer=observer;
    return result;
}
}
